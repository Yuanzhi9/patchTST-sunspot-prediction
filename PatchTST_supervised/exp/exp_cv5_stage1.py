"""Dedicated CV5 trainer for peak/trough event forecasting without a curve loss."""

from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import lr_scheduler

from data_provider.cv5_event_data import build_cv5_event_data
from exp.exp_cv5 import Exp_CV5
from exp.exp_main import _load_checkpoint
from models import PatchTSTEventOnly
from utils.tools import EarlyStopping, adjust_learning_rate


class Exp_CV5_Stage1(Exp_CV5):
    def _build_model(self):
        model = PatchTSTEventOnly.Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = torch.nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        if self._cv_bundle is None:
            self._cv_bundle = build_cv5_event_data(self.args)
        return self._cv_bundle[flag]

    def _event_loss(self, pred, true, mask):
        losses = []
        for column in range(4):
            valid = mask[:, column].bool()
            if valid.any():
                losses.append(
                    F.smooth_l1_loss(
                        pred[valid, column],
                        true[valid, column],
                        beta=0.5,
                    )
                )
        return torch.stack(losses).mean() if losses else pred.sum() * 0.0

    def vali(self, vali_loader):
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch_x, _, _, _, event_y, event_mask in vali_loader:
                batch_x = batch_x.float().to(self.device)
                event_y = event_y.float().to(self.device)
                event_mask = event_mask.float().to(self.device)
                pred = self.model(batch_x)
                losses.append(float(self._event_loss(pred, event_y, event_mask).cpu()))
        self.model.train()
        return float(np.mean(losses))

    def train(self, setting):
        train_data, train_loader = self._get_data("train")
        vali_data, vali_loader = self._get_data("val")
        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        optimizer = self._select_optimizer()
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            steps_per_epoch=len(train_loader),
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self.args.learning_rate,
        )
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        scaler = torch.cuda.amp.GradScaler() if self.args.use_amp else None
        history_path = os.path.join(path, "train_history.csv")
        with open(history_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_event_loss", "val_event_loss", "seconds"])
        print(
            f"start stage1 event training: fold={self.args.cv_fold} "
            f"train_windows={len(train_data)} val_windows={len(vali_data)}"
        )
        for epoch in range(self.args.train_epochs):
            self.model.train()
            started = time.time()
            losses = []
            for batch_x, _, _, _, event_y, event_mask in train_loader:
                optimizer.zero_grad(set_to_none=True)
                batch_x = batch_x.float().to(self.device)
                event_y = event_y.float().to(self.device)
                event_mask = event_mask.float().to(self.device)
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        pred = self.model(batch_x)
                        loss = self._event_loss(pred, event_y, event_mask)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    pred = self.model(batch_x)
                    loss = self._event_loss(pred, event_y, event_mask)
                    loss.backward()
                    optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if self.args.lradj == "TST":
                    adjust_learning_rate(
                        optimizer, scheduler, epoch + 1, self.args, printout=False
                    )
                    scheduler.step()
            train_loss = float(np.mean(losses))
            val_loss = self.vali(vali_loader)
            elapsed = time.time() - started
            early_stopping(
                val_loss,
                self.model,
                optimizer,
                scheduler,
                epoch,
                self.args,
                path,
            )
            with open(history_path, "a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow([epoch + 1, train_loss, val_loss, elapsed])
            print(
                f"Epoch: {epoch + 1}, Steps: {len(train_loader)} | "
                f"Train: {train_loss:.7f} Val: {val_loss:.7f} | {elapsed:.3f}s"
            )
            if early_stopping.early_stop:
                break
            if self.args.lradj != "TST":
                adjust_learning_rate(optimizer, scheduler, epoch + 1, self.args)
        checkpoint = os.path.join(path, "full_checkpoint.pth")
        if not os.path.exists(checkpoint):
            raise RuntimeError("training finished without full_checkpoint.pth")
        return self.model

    def test(self, setting):
        test_data, test_loader = self._get_data("test")
        checkpoint_path = os.path.join(self.args.checkpoints, setting, "full_checkpoint.pth")
        checkpoint = _load_checkpoint(checkpoint_path)
        state = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
        if isinstance(self.model, torch.nn.DataParallel):
            self.model.module.load_state_dict(state)
        else:
            self.model.load_state_dict(state)
        self.model.eval()
        preds, trues, masks = [], [], []
        with torch.no_grad():
            for batch_x, _, _, _, event_y, event_mask in test_loader:
                batch_x = batch_x.float().to(self.device)
                preds.append(self.model(batch_x).cpu().numpy())
                trues.append(event_y.numpy())
                masks.append(event_mask.numpy())
        folder = os.path.join(self.args.results_root, setting)
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, "event_pred.npy"), np.concatenate(preds))
        np.save(os.path.join(folder, "event_true.npy"), np.concatenate(trues))
        np.save(os.path.join(folder, "event_mask.npy"), np.concatenate(masks))
        meta = test_data.metadata()
        meta.update(
            {
                "setting": setting,
                "fold": self.args.cv_fold,
                "event_layout": "stage1",
                "model_id": self.args.model,
            }
        )
        with open(os.path.join(folder, "cv_window_meta.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2, ensure_ascii=False)
        return folder
