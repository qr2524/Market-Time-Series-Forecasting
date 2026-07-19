"""
Generic chronological split + sliding-window construction, operating on
whatever feature frame `transforms.build_feature_frame` produced for the
user's selected ticker/timeframe/transform choices.

The leakage discipline is identical in spirit to a fixed-dataset pipeline,
but is applied here to an ARBITRARY user-chosen ticker and date range at
request time -- which is precisely why it is implemented as a reusable,
independently tested function rather than inline app code: the same
leakage bugs (random split, scaler fit on the full series, windows that
reach across the split boundary for a label) are just as possible on live
data as on a fixed CSV, and are just as easy to introduce by accident when
the pipeline is rebuilt per-request instead of once.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from src import config


class ChronologicalWindowData:
    def __init__(self, feature_df, feature_cols, seq_len: int,
                 train_frac: float = config.TRAIN_FRAC, val_frac: float = config.VAL_FRAC):
        self.df = feature_df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.seq_len = seq_len

        n = len(self.df)
        self.n_train = int(n * train_frac)
        self.n_val = int(n * val_frac)
        self.n_test = n - self.n_train - self.n_val

        self.train_df = self.df.iloc[: self.n_train].reset_index(drop=True)
        self.val_df = self.df.iloc[self.n_train: self.n_train + self.n_val].reset_index(drop=True)
        self.test_df = self.df.iloc[self.n_train + self.n_val:].reset_index(drop=True)

        train_features = self.train_df[feature_cols].values
        self.feature_mean = train_features.mean(axis=0)
        self.feature_std = train_features.std(axis=0) + 1e-8

    def _scale(self, arr):
        return (arr - self.feature_mean) / self.feature_std

    def _build_windows(self, split_len, split_start_idx):
        X, y, dates = [], [], []
        full = self.df
        for i in range(split_len):
            global_idx = split_start_idx + i
            if global_idx - self.seq_len < 0:
                continue
            window = full[self.feature_cols].values[global_idx - self.seq_len: global_idx]
            target = full["target"].values[global_idx]
            X.append(self._scale(window))
            y.append(target)
            dates.append(full["Date"].values[global_idx])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(dates)

    def get_split_arrays(self):
        return {
            "train": self._build_windows(len(self.train_df), 0),
            "val": self._build_windows(len(self.val_df), self.n_train),
            "test": self._build_windows(len(self.test_df), self.n_train + self.n_val),
        }

    def latest_window(self):
        """Most recent seq_len-step window from the FULL series, for a
        live next-period forecast (see inference in the app)."""
        window = self.df[self.feature_cols].values[-self.seq_len:]
        return self._scale(window).astype(np.float32)


class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
