"""Train peak/trough amplitude and timing events without a curve loss."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from exp.exp_cv5_stage1 import Exp_CV5_Stage1


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--is_training", type=int, default=1)
    parser.add_argument("--model_id", type=str, default="sunspot")
    parser.add_argument("--model", type=str, default="PatchTSTEventOnly")
    parser.add_argument("--root_path", type=str, default="./PatchTST_supervised/dataset/")
    parser.add_argument("--data_path", type=str, default="sunspot_with_cycle_monthly_2026-10.csv")
    parser.add_argument("--event_labels", type=str, required=True)
    parser.add_argument("--event_target_kind", choices=["raw", "smooth13"], required=True)
    parser.add_argument("--features", type=str, default="MS")
    parser.add_argument("--target", type=str, default="ssn")
    parser.add_argument("--freq", type=str, default="m")
    parser.add_argument("--target_transform", type=str, default="")
    parser.add_argument("--cv_file", type=str, required=True)
    parser.add_argument("--cv_fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--seq_len", type=int, default=132)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=24)
    parser.add_argument("--enc_in", type=int, default=3)
    parser.add_argument("--dec_in", type=int, default=5)
    parser.add_argument("--c_out", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--moving_avg", type=int, default=25)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--distil", action="store_false", default=True)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--fc_dropout", type=float, default=0.2)
    parser.add_argument("--head_dropout", type=float, default=0.0)
    parser.add_argument("--patch_len", type=int, default=36)
    parser.add_argument("--stride", type=int, default=18)
    parser.add_argument("--padding_patch", type=str, default="end")
    parser.add_argument("--revin", type=int, default=1)
    parser.add_argument("--affine", type=int, default=0)
    parser.add_argument("--subtract_last", type=int, default=0)
    parser.add_argument("--decomposition", type=int, default=0)
    parser.add_argument("--kernel_size", type=int, default=25)
    parser.add_argument("--individual", type=int, default=0)
    parser.add_argument("--embed_type", type=int, default=0)
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--activation", type=str, default="gelu")
    parser.add_argument("--output_attention", action="store_true", default=False)
    parser.add_argument("--do_predict", action="store_true", default=False)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--itr", type=int, default=1)
    parser.add_argument("--train_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_window_limit", type=int, default=0)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--loss", type=str, default="mse")
    parser.add_argument("--wmse_alpha", type=float, default=1.0)
    parser.add_argument("--lradj", type=str, default="type3")
    parser.add_argument("--pct_start", type=float, default=0.3)
    parser.add_argument("--use_amp", action="store_true", default=False)
    parser.add_argument("--random_seed", type=int, default=2021)
    parser.add_argument("--des", type=str, required=True)
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--results_root", type=str, default="./results")
    parser.add_argument("--config_root", type=str, default="./configs")
    parser.add_argument("--stage1_head_hidden", type=int, default=64)
    parser.add_argument("--use_gpu", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_multi_gpu", action="store_true", default=False)
    parser.add_argument("--devices", type=str, default="0")
    args = parser.parse_args()
    args.event_layout = "stage1"
    return args


def main() -> None:
    args = parse_args()
    for path in (args.cv_file, args.event_labels):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    if args.use_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)
    args.use_gpu = bool(args.use_gpu and torch.cuda.is_available())
    if args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        args.device_ids = [int(value) for value in args.devices.split(",")]
        args.gpu = args.device_ids[0]

    setting = (
        f"stage1_event_ft{args.features}_sl{args.seq_len}_pl{args.pred_len}"
        f"_dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}"
        f"_df{args.d_ff}_p{args.patch_len}_s{args.stride}"
        f"_et{args.event_target_kind}_hh{args.stage1_head_hidden}"
        f"_{args.des}_F{args.cv_fold}_seed{args.random_seed}"
    )
    Path(args.config_root).mkdir(parents=True, exist_ok=True)
    data_path = str(Path(args.root_path) / args.data_path)
    config_path = Path(args.config_root) / (
        f"{args.des}_stage1_F{args.cv_fold}_seed{args.random_seed}_"
        f"{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    config_path.write_text(
        json.dumps(
            {
                "experiment_id": args.des,
                "setting": setting,
                "data_file": data_path,
                "data_sha256": sha256(data_path),
                "event_labels": args.event_labels,
                "event_labels_sha256": sha256(args.event_labels),
                "cv_file": args.cv_file,
                "cv_sha256": sha256(args.cv_file),
                "params": vars(args),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(args)
    print(f"config: {config_path}")
    print(f"setting: {setting}")
    exp = Exp_CV5_Stage1(args)
    if args.is_training:
        exp.train(setting)
    exp.test(setting)


if __name__ == "__main__":
    main()
