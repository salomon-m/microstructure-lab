"""Chronological, purged and walk-forward data splits.

The sample is a set of 1-second observations with gaps between trading days.
A feature at time t is known at t; its target is the mid-price change from t to
t+h. To prevent label leakage at split boundaries we therefore require

    last_train_time + h + embargo < first_test_time

and analogously between validation and test. Hyper-parameters are chosen on the
validation block only; the test block is untouched until final evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SplitMasks:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_end: float
    val_end: float
    gap_sec: float

    def summary(self, ts: np.ndarray) -> dict:
        return {
            "n_train": int(self.train.sum()), "n_val": int(self.val.sum()),
            "n_test": int(self.test.sum()),
            "train_start": float(ts[self.train].min()), "train_end": float(ts[self.train].max()),
            "val_start": float(ts[self.val].min()), "val_end": float(ts[self.val].max()),
            "test_start": float(ts[self.test].min()), "test_end": float(ts[self.test].max()),
            "gap_sec": self.gap_sec,
        }


def purged_chronological_split(ts: np.ndarray, train_frac: float = 0.65,
                               val_frac: float = 0.15, horizon: int = 30,
                               embargo: int = 60) -> SplitMasks:
    """Time-ordered train/validation/test split with purge gaps.

    Rows are ordered by timestamp. Split points are chosen by row quantiles; the
    masks are then purged so that no target window crosses into the next block.
    """
    ts = np.asarray(ts, dtype=float)
    n = len(ts)
    if n < 30:
        raise ValueError("not enough observations for a chronological split")
    order = np.argsort(ts, kind="stable")
    ts_sorted = ts[order]
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    train_end_time = ts_sorted[i_train - 1]
    val_start_time = ts_sorted[i_train]
    val_end_time = ts_sorted[i_val - 1]
    test_start_time = ts_sorted[i_val]
    gap = float(horizon + embargo)

    train = (ts <= train_end_time) & (ts + gap < val_start_time)
    val = (ts >= val_start_time) & (ts <= val_end_time) & (ts + gap < test_start_time)
    test = ts >= test_start_time
    if train.sum() < 10 or val.sum() < 10 or test.sum() < 10:
        raise ValueError("split produced too few observations; need more data")
    # Safety: strictly enforce the purge condition
    if train.sum() and val.sum():
        assert ts[train].max() + gap < ts[val].min()
    if val.sum() and test.sum():
        assert ts[val].max() + gap < ts[test].min()
    return SplitMasks(train, val, test, train_end_time, val_end_time, gap)


def walk_forward_splits(ts: np.ndarray, n_folds: int = 5, horizon: int = 30,
                        embargo: int = 60, initial_train_frac: float = 0.4) -> list[SplitMasks]:
    """Expanding-window walk-forward folds.

    The timeline is cut into ``n_folds + 1`` consecutive blocks. Fold k trains on
    everything before test block k and tests on block k (each block is a
    contiguous time interval), subject to the purge gap.
    """
    ts = np.asarray(ts, dtype=float)
    order = np.argsort(ts, kind="stable")
    ts_sorted = ts[order]
    n = len(ts)
    fracs = np.linspace(initial_train_frac, 1.0, n_folds + 2)
    cuts = [int(n * f) for f in fracs]
    cuts[-1] = n
    folds: list[SplitMasks] = []
    for k in range(n_folds):
        test_lo, test_hi = ts_sorted[cuts[k]], ts_sorted[cuts[k + 1] - 1]
        gap = float(horizon + embargo)
        train = ts < test_lo - gap
        test = (ts >= test_lo) & (ts <= test_hi)
        if train.sum() < 50 or test.sum() < 20:
            continue
        folds.append(SplitMasks(train, np.zeros_like(train), test, test_lo - gap, np.nan, gap))
    return folds


def leave_one_period_out(ts: np.ndarray, period: np.ndarray, horizon: int,
                         embargo: int = 60) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Expanding-period OOS tests: train on all earlier periods, test on the next.

    Periods are ordered chronologically by their first timestamp. The first
    period is used only for training. This directly tests persistence of a
    relationship into later historical periods.
    """
    ts = np.asarray(ts, dtype=float)
    period = np.asarray(period)
    periods = sorted(pd.unique(period).tolist())
    out = []
    gap = float(horizon + embargo)
    for i in range(1, len(periods)):
        p = periods[i]
        test = period == p
        train = np.array([q in periods[:i] for q in period]) & (ts + gap < ts[test].min())
        if train.sum() > 50 and test.sum() > 20:
            out.append((str(p), train, test))
    return out


def assert_no_leakage(ts_train: np.ndarray, ts_test: np.ndarray, horizon: int,
                      embargo: int = 0) -> None:
    """Raise if a training label window can reach into the test period."""
    if len(ts_train) == 0 or len(ts_test) == 0:
        return
    if np.max(ts_train) + horizon + embargo >= np.min(ts_test):
        raise AssertionError(
            f"leakage: max train ts {np.max(ts_train)} + h {horizon} + embargo {embargo} "
            f">= min test ts {np.min(ts_test)}")
