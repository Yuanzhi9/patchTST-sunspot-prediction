"""CV5 trainer for PatchTST curve plus cycle-event auxiliary targets."""

from __future__ import annotations

import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.optim import lr_scheduler

from data_provider.cv5_event_data import build_cv5_event_data
from exp.exp_cv5 import Exp_CV5
from exp.exp_main import _load_checkpoint
from models import PatchTSTMultiTask
from utils.tools import EarlyStopping, adjust_learning_rate


MODE_TO_COLUMNS = {
    "none": [],
    "amp": [0],
    "peak_time": [1],
    "trough_time": [2],
    "all": [0, 1, 2],
    "all4": [0, 1, 2, 3],
}


class Exp_CV5_MultiTask(Exp_CV5):
    def _build_model(self):
        model = PatchTSTMultiTask.Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = torch.nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        if self._cv_bundle is None:
            self._cv_bundle = build_cv5_event_data(self.args)
        return self._cv_bundle[flag]

    def _curve_outputs(self, outputs):
        f_dim = -1 if self.args.features == "MS" else 0
        return outputs[:, -self.args.pred_len :, f_dim:]

    def _aux_loss_components(self, aux_pred, aux_true, aux_mask):
        columns = MODE_TO_COLUMNS[self.args.mt_mode]
        if not columns:
            return []
        losses = []
        for column in columns:
            mask = aux_mask[:, column].bool()
            if mask.any():
                losses.append(
                    F.smooth_l1_loss(
                        aux_pred[mask, column],
                        aux_true[mask, column],
                        beta=0.5,
                        reduction="mean",
                    )
                )
        return losses

    def _aux_loss(self, aux_pred, aux_true, aux_mask):
        losses = self._aux_loss_components(aux_pred, aux_true, aux_mask)
        if not losses:
            return aux_pred.sum() * 0.0
        if getattr(self.args, "mt_weighting", "fixed") == "uncertainty":
            model = (
                self.model.module
                if isinstance(self.model, torch.nn.DataParallel)
                else self.model
            )
            log_vars = model.mt_log_vars
            if log_vars is None or len(log_vars) != len(losses):
                raise RuntimeError("uncertainty weighting requires matching mt_log_vars")
            return torch.stack(
                [
                    torch.exp(-log_vars[index]) * loss + log_vars[index]
                    for index, loss in enumerate(losses)
                ]
            ).mean()
        return torch.stack(losses).mean()

    def _consistency_loss(self, curve, aux_pred, aux_true, aux_mask):
        weight = float(getattr(self.args, "mt_consistency_weight", 0.0))
        if weight <= 0 or self.args.mt_mode != "all4":
            return curve.sum() * 0.0
        values = curve[:, :, 0]
        length = values.shape[1]
        positions = torch.arange(length, device=values.device, dtype=values.dtype)
        temperature = 0.5
        losses = []
        for column, sign in ((1, 1.0), (2, -1.0)):
            months = aux_true[:, column] * 12.0
            valid = aux_mask[:, column].bool() & months.ge(1.0) & months.le(float(length))
            if not valid.any():
                continue
            probs = torch.softmax(sign * values[valid] / temperature, dim=1)
            expected_index = torch.sum(probs * positions.unsqueeze(0), dim=1)
            target_index = months[valid] - 1.0
            losses.append(
                F.smooth_l1_loss(
                    expected_index / float(length - 1),
                    target_index / float(length - 1),
                    beta=0.1,
                )
            )
            if column == 1:
                soft_peak = torch.sum(probs * values[valid], dim=1)
                losses.append(
                    F.smooth_l1_loss(
                        soft_peak,
                        aux_true[valid, 0],
                        beta=0.5,
                    )
                )
        return torch.stack(losses).mean() if losses else curve.sum() * 0.0

    def _task_losses(self, curve_loss, aux_pred, aux_true, aux_mask, consistency):
        tasks = [curve_loss]
        for column in MODE_TO_COLUMNS[self.args.mt_mode]:
            mask = aux_mask[:, column].bool()
            if mask.any():
                tasks.append(
                    self.args.mt_aux_weight
                    * F.smooth_l1_loss(
                        aux_pred[mask, column],
                        aux_true[mask, column],
                        beta=0.5,
                    )
                )
        if float(getattr(self.args, "mt_consistency_weight", 0.0)) > 0:
            tasks.append(self.args.mt_consistency_weight * consistency)
        return tasks

    def _pcgrad_step(self, losses):
        params = [p for p in self.model.parameters() if p.requires_grad]
        task_grads = []
        for loss in losses:
            grads = torch.autograd.grad(
                loss,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            task_grads.append(
                [torch.zeros_like(param) if grad is None else grad for grad, param in zip(grads, params)]
            )
        projected = []
        for index, grad in enumerate(task_grads):
            current = [item.clone() for item in grad]
            order = list(range(len(task_grads)))
            random.shuffle(order)
            for other_index in order:
                if other_index == index:
                    continue
                other = task_grads[other_index]
                inner = sum(
                    float(torch.sum(left * right))
                    for left, right in zip(current, other)
                )
                if inner < 0:
                    other_norm = sum(float(torch.sum(item * item)) for item in other)
                    if other_norm > 1e-12:
                        scale = inner / other_norm
                        current = [
                            left - scale * right
                            for left, right in zip(current, other)
                        ]
            projected.append(current)
        for param_index, param in enumerate(params):
            param.grad = sum(
                grad[param_index] for grad in projected
            )

    def _gradnorm_proxy_step(self, losses, initial_losses):
        params = [p for p in self.model.parameters() if p.requires_grad]
        detached = torch.stack([loss.detach() for loss in losses])
        if initial_losses is None:
            initial_losses = detached.clone()
        grad_norms = []
        for loss in losses:
            grads = torch.autograd.grad(
                loss,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            norm = torch.sqrt(
                sum(
                    torch.sum((torch.zeros_like(param) if grad is None else grad) ** 2)
                    for grad, param in zip(grads, params)
                )
                + 1e-12
            )
            grad_norms.append(norm.detach())
        grad_norms_t = torch.stack(grad_norms)
        rate = detached / initial_losses.clamp_min(1e-8)
        target = grad_norms_t.mean() * (rate / rate.mean()).pow(1.5)
        weights = target / grad_norms_t.clamp_min(1e-8)
        weights = weights / weights.sum() * len(losses)
        weighted_loss = sum(weight * loss for weight, loss in zip(weights, losses))
        weighted_loss.backward()
        return initial_losses

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, _, _, _, _ in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                outputs, _ = self.model(batch_x)
                outputs = self._curve_outputs(outputs)
                f_dim = -1 if self.args.features == "MS" else 0
                targets = batch_y[:, -self.args.pred_len :, f_dim:]
                total_loss.append(float(criterion(outputs, targets).detach().cpu()))
        self.model.train()
        return float(np.mean(total_loss))

    def train(self, setting):
        train_data, train_loader = self._get_data("train")
        vali_data, vali_loader = self._get_data("val")
        if len(train_loader) == 0:
            raise ValueError("training loader has zero full batches")

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim,
            steps_per_epoch=len(train_loader),
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self.args.learning_rate,
        )
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        amp_scaler = torch.cuda.amp.GradScaler() if self.args.use_amp else None

        history_path = os.path.join(path, "train_history.csv")
        with open(history_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "epoch",
                    "train_total_loss",
                    "train_curve_loss",
                    "train_aux_loss",
                    "train_consistency_loss",
                    "inner_val_curve_loss",
                    "seconds",
                    "best_val_curve_loss",
                ]
            )

        print(
            f"start multitask training: fold={self.args.cv_fold} "
            f"mode={self.args.mt_mode} train_windows={len(train_data)} "
            f"inner_val_windows={len(vali_data)}"
        )
        initial_task_losses = None
        for epoch in range(self.args.train_epochs):
            self.model.train()
            epoch_time = time.time()
            totals, curves, auxiliaries, consistencies = [], [], [], []
            for batch_x, batch_y, _, _, event_y, event_mask in train_loader:
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                event_y = event_y.float().to(self.device)
                event_mask = event_mask.float().to(self.device)

                if self.args.mt_grad_mode != "none":
                    outputs, aux_pred = self.model(batch_x)
                    outputs = self._curve_outputs(outputs)
                    f_dim = -1 if self.args.features == "MS" else 0
                    targets = batch_y[:, -self.args.pred_len :, f_dim:]
                    curve_loss = criterion(outputs, targets)
                    aux_loss = self._aux_loss(aux_pred, event_y, event_mask)
                    consistency = self._consistency_loss(
                        outputs, aux_pred, event_y, event_mask
                    )
                    task_losses = self._task_losses(
                        curve_loss,
                        aux_pred,
                        event_y,
                        event_mask,
                        consistency,
                    )
                    if self.args.mt_grad_mode == "pcgrad":
                        self._pcgrad_step(task_losses)
                        loss = sum(task_losses)
                    else:
                        initial_task_losses = self._gradnorm_proxy_step(
                            task_losses, initial_task_losses
                        )
                        loss = sum(task_losses)
                    model_optim.step()
                elif self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, aux_pred = self.model(batch_x)
                        outputs = self._curve_outputs(outputs)
                        f_dim = -1 if self.args.features == "MS" else 0
                        targets = batch_y[:, -self.args.pred_len :, f_dim:]
                        curve_loss = criterion(outputs, targets)
                        aux_loss = self._aux_loss(aux_pred, event_y, event_mask)
                        consistency = self._consistency_loss(
                            outputs, aux_pred, event_y, event_mask
                        )
                        loss = (
                            curve_loss
                            + self.args.mt_aux_weight * aux_loss
                            + self.args.mt_consistency_weight * consistency
                        )
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(model_optim)
                    amp_scaler.update()
                else:
                    outputs, aux_pred = self.model(batch_x)
                    outputs = self._curve_outputs(outputs)
                    f_dim = -1 if self.args.features == "MS" else 0
                    targets = batch_y[:, -self.args.pred_len :, f_dim:]
                    curve_loss = criterion(outputs, targets)
                    aux_loss = self._aux_loss(aux_pred, event_y, event_mask)
                    consistency = self._consistency_loss(
                        outputs, aux_pred, event_y, event_mask
                    )
                    loss = (
                        curve_loss
                        + self.args.mt_aux_weight * aux_loss
                        + self.args.mt_consistency_weight * consistency
                    )
                    loss.backward()
                    model_optim.step()

                totals.append(float(loss.item()))
                curves.append(float(curve_loss.item()))
                auxiliaries.append(float(aux_loss.item()))
                consistencies.append(float(consistency.item()))
                if self.args.lradj == "TST":
                    adjust_learning_rate(
                        model_optim, scheduler, epoch + 1, self.args, printout=False
                    )
                    scheduler.step()

            train_total = float(np.mean(totals))
            train_curve = float(np.mean(curves))
            train_aux = float(np.mean(auxiliaries))
            train_consistency = float(np.mean(consistencies))
            vali_curve = self.vali(vali_data, vali_loader, criterion)
            elapsed = time.time() - epoch_time
            early_stopping(
                vali_curve,
                self.model,
                model_optim,
                scheduler,
                epoch,
                self.args,
                path,
            )
            best = float(early_stopping.val_loss_min)
            with open(history_path, "a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(
                    [
                        epoch + 1,
                        train_total,
                        train_curve,
                        train_aux,
                        train_consistency,
                        vali_curve,
                        elapsed,
                        best,
                    ]
                )
            print(
                f"Epoch: {epoch + 1}, Steps: {len(train_loader)} | "
                f"Total: {train_total:.7f} Curve: {train_curve:.7f} "
                f"Aux: {train_aux:.7f} Consistency: {train_consistency:.7f} "
                f"ValCurve: {vali_curve:.7f} "
                f"Best: {best:.7f} | {elapsed:.3f}s"
            )
            if early_stopping.early_stop:
                print("Early stopping")
                break
            if self.args.lradj != "TST":
                adjust_learning_rate(
                    model_optim, scheduler, epoch + 1, self.args
                )

        checkpoint_path = os.path.join(path, "full_checkpoint.pth")
        if not os.path.exists(checkpoint_path):
            raise RuntimeError("training finished without full_checkpoint.pth")
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data("test")
        if test:
            checkpoint_path = os.path.join(
                self.args.checkpoints, setting, "full_checkpoint.pth"
            )
            checkpoint = _load_checkpoint(checkpoint_path)
            state = (
                checkpoint["model_state_dict"]
                if "model_state_dict" in checkpoint
                else checkpoint
            )
            self.model.load_state_dict(state)

        preds, trues, aux_preds, aux_trues, aux_masks = [], [], [], [], []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, _, _, event_y, event_mask in test_loader:
                batch_x = batch_x.float().to(self.device)
                outputs, aux_pred = self.model(batch_x)
                outputs = self._curve_outputs(outputs)
                f_dim = -1 if self.args.features == "MS" else 0
                batch_y = batch_y[:, -self.args.pred_len :, f_dim:].to(self.device)
                preds.append(outputs.detach().cpu().numpy())
                trues.append(batch_y.detach().cpu().numpy())
                aux_preds.append(aux_pred.detach().cpu().numpy())
                aux_trues.append(event_y.numpy())
                aux_masks.append(event_mask.numpy())

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        folder = os.path.join(self.args.results_root, setting)
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, "pred.npy"), preds)
        np.save(os.path.join(folder, "true.npy"), trues)
        np.save(os.path.join(folder, "aux_pred.npy"), np.concatenate(aux_preds))
        np.save(os.path.join(folder, "aux_true.npy"), np.concatenate(aux_trues))
        np.save(os.path.join(folder, "aux_mask.npy"), np.concatenate(aux_masks))

        meta = test_data.metadata()
        train_data, _ = self._get_data("train")
        meta["n_train_windows"] = len(train_data)
        meta["train_window_sampling"] = train_data.metadata()["window_sampling"]
        meta["setting"] = setting
        meta["outer_evaluation_count"] = 1
        meta["mt_mode"] = self.args.mt_mode
        meta["mt_aux_weight"] = self.args.mt_aux_weight
        meta["mt_weighting"] = self.args.mt_weighting
        meta["mt_consistency_weight"] = self.args.mt_consistency_weight
        meta["mt_head_hidden"] = self.args.mt_head_hidden
        meta["mt_grad_mode"] = self.args.mt_grad_mode
        meta["event_target_kind"] = self.args.event_target_kind
        meta["aux_columns"] = [
            "next_peak_amplitude",
            "months_to_next_peak",
            "months_to_next_trough",
            "cycle_length",
        ]
        meta["aux_units"] = [
            "target standard deviations",
            "years",
            "years",
            "years",
        ]
        with open(os.path.join(folder, "cv_window_meta.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2, ensure_ascii=False)
        print(
            f"saved outer fold: pred={preds.shape} true={trues.shape} "
            f"target={folder}"
        )
