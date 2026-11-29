"""CV5 dataset wrapper that attaches audited cycle-event targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from .cv5_data import Dataset_BlockCV


EVENT_COLUMNS = [
    "next_peak_raw",
    "months_to_next_peak",
    "months_to_next_trough",
    "cycle_length",
]
STAGE1_COLUMNS = [
    "next_peak_amplitude",
    "months_to_next_peak",
    "next_trough_amplitude",
    "months_to_next_trough",
]


class Dataset_BlockCV_Event(Dataset_BlockCV):
    """Use the frozen CV5 windows and append event labels as targets only."""

    def __init__(
        self,
        *args,
        event_labels_path: str,
        event_target_kind: str = "raw",
        event_layout: str = "curve_aux",
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.event_labels_path = str(event_labels_path)
        self.event_target_kind = event_target_kind
        self.event_layout = event_layout
        if not Path(event_labels_path).exists():
            raise FileNotFoundError(event_labels_path)

        labels = pd.read_csv(event_labels_path)
        labels = labels.loc[
            (labels["fold"] == self.fold_id) & (labels["flag"] == self.flag)
        ].copy()
        labels = labels.set_index("target_start_index")
        if labels.index.duplicated().any():
            raise ValueError("event labels contain duplicate target_start_index")

        required = {
            *EVENT_COLUMNS,
            "peak_mask",
            "trough_mask",
            "cycle_length_mask",
            "next_peak_date",
            "next_trough_date",
            "target_start_date",
        }
        missing = required.difference(labels.columns)
        if missing:
            raise ValueError(f"event labels missing columns: {sorted(missing)}")

        selected = labels.reindex(self.window_target_starts)
        if selected[list(required)].isna().all(axis=1).any():
            raise ValueError(
                f"fold {self.fold_id} {self.flag}: event labels do not cover all windows"
            )
        observed_dates = [
            self.dates.iloc[start].strftime("%Y-%m")
            for start in self.window_target_starts
        ]
        if observed_dates != selected["target_start_date"].tolist():
            raise ValueError(
                f"fold {self.fold_id} {self.flag}: event-label date alignment failed"
            )

        target_mean = float(self.scaler.mean_[-1])
        target_scale = float(self.scaler.scale_[-1])
        target_by_date = pd.Series(
            self.data_frame[self.target].to_numpy(dtype=float),
            index=self.dates,
        )
        if event_target_kind == "raw":
            amplitude = selected["next_peak_raw"].to_numpy(dtype=float)
        elif event_target_kind == "smooth13":
            peak_dates = pd.to_datetime(
                selected["next_peak_date"], errors="coerce"
            )
            amplitude = target_by_date.reindex(peak_dates).to_numpy(dtype=float)
        else:
            raise ValueError(f"unsupported event_target_kind: {event_target_kind}")
        amplitude_mask = selected["peak_mask"].to_numpy(dtype=bool)
        amplitude_mask &= np.isfinite(amplitude)
        amplitude_z = (amplitude - target_mean) / target_scale
        amplitude_z = np.where(amplitude_mask, amplitude_z, 0.0)

        peak_time = selected["months_to_next_peak"].to_numpy(dtype=float) / 12.0
        trough_time = selected["months_to_next_trough"].to_numpy(dtype=float) / 12.0
        cycle_length = selected["cycle_length"].to_numpy(dtype=float) / 12.0
        peak_time = np.where(amplitude_mask, peak_time, 0.0)

        trough_mask = selected["trough_mask"].to_numpy(dtype=bool)
        trough_time = np.where(trough_mask, trough_time, 0.0)
        cycle_mask = selected["cycle_length_mask"].to_numpy(dtype=bool)
        cycle_length = np.where(cycle_mask, cycle_length, 0.0)

        trough_dates = pd.to_datetime(
            selected["next_trough_date"], errors="coerce"
        )
        trough_amplitude = target_by_date.reindex(trough_dates).to_numpy(dtype=float)
        trough_amplitude_mask = trough_mask & np.isfinite(trough_amplitude)
        trough_amplitude_z = (trough_amplitude - target_mean) / target_scale
        trough_amplitude_z = np.where(
            trough_amplitude_mask, trough_amplitude_z, 0.0
        )

        if event_layout == "stage1":
            targets = [amplitude_z, peak_time, trough_amplitude_z, trough_time]
            masks = [
                amplitude_mask,
                amplitude_mask,
                trough_amplitude_mask,
                trough_mask,
            ]
            self.event_columns = STAGE1_COLUMNS
            self.event_units = [
                "target standard deviations",
                "years",
                "target standard deviations",
                "years",
            ]
        elif event_layout == "curve_aux":
            targets = [amplitude_z, peak_time, trough_time, cycle_length]
            masks = [amplitude_mask, amplitude_mask, trough_mask, cycle_mask]
            self.event_columns = EVENT_COLUMNS
            self.event_units = [
                "target standard deviations",
                "years",
                "years",
                "years",
            ]
        else:
            raise ValueError(f"unsupported event_layout: {event_layout}")

        self.event_targets = np.stack(targets, axis=1).astype(np.float32)
        self.event_masks = np.stack(masks, axis=1).astype(np.float32)

    def __getitem__(self, index: int):
        seq_x, seq_y, seq_x_mark, seq_y_mark = super().__getitem__(index)
        return (
            seq_x,
            seq_y,
            seq_x_mark,
            seq_y_mark,
            self.event_targets[index],
            self.event_masks[index],
        )

    def metadata(self) -> dict:
        meta = super().metadata()
        meta["event_labels_path"] = self.event_labels_path
        meta["event_target_kind"] = self.event_target_kind
        meta["event_columns"] = self.event_columns
        meta["event_target_units"] = self.event_units
        return meta


def build_cv5_event_data(args):
    """Build loaders while keeping the original CV5 scaler and split logic."""

    timeenc = 0 if args.embed != "timeF" else 1
    common = dict(
        root_path=args.root_path,
        data_path=args.data_path,
        fold_spec_path=args.cv_file,
        fold_id=args.cv_fold,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
        target_transform=args.target_transform,
        train_window_limit=args.train_window_limit,
        event_labels_path=args.event_labels,
        event_target_kind=args.event_target_kind,
        event_layout=getattr(args, "event_layout", "curve_aux"),
    )

    train_set = Dataset_BlockCV_Event(flag="train", **common)
    scaler = train_set.scaler
    val_set = Dataset_BlockCV_Event(flag="val", scaler=scaler, **common)
    test_set = Dataset_BlockCV_Event(flag="test", scaler=scaler, **common)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    return {
        "train": (train_set, train_loader),
        "val": (val_set, val_loader),
        "test": (test_set, test_loader),
    }
