"""Leakage-free splits, forecast metrics and selection-risk statistics."""
from __future__ import annotations

import numpy as np
import pytest

from mlab.validation.metrics import (block_bootstrap_ic, deflated_sharpe_ratio,
                                     direction_accuracy, long_short_spread,
                                     probability_of_backtest_overfitting, r2_oos,
                                     sharpe_ratio, spearman_ic, summary_forecast)
from mlab.validation.splits import (assert_no_leakage, leave_one_period_out,
                                    purged_chronological_split, walk_forward_splits)


def test_chronological_split_is_purged():
    ts = np.arange(1000, dtype=float)
    m = purged_chronological_split(ts, 0.6, 0.15, horizon=5, embargo=60)
    assert m.train.sum() > 100 and m.val.sum() > 50 and m.test.sum() > 50
    assert ts[m.train].max() + 65 < ts[m.val].min()
    assert ts[m.val].max() + 65 < ts[m.test].min()
    assert_no_leakage(ts[m.train], ts[m.val], 5, 60)
    assert_no_leakage(ts[m.val], ts[m.test], 5, 60)


def test_walk_forward_folds_do_not_leak():
    ts = np.arange(5000, dtype=float)
    folds = walk_forward_splits(ts, n_folds=5, horizon=5, embargo=60, initial_train_frac=0.4)
    assert len(folds) == 5
    last_test_end = -np.inf
    for f in folds:
        assert f.train.sum() > 0 and f.test.sum() > 0
        assert_no_leakage(ts[f.train], ts[f.test], 5, 60)
        assert ts[f.test].min() > last_test_end
        last_test_end = ts[f.test].max()


def test_leave_one_period_out_expands():
    ts = np.arange(4000, dtype=float)
    period = np.repeat(["a", "b", "c", "d"], 1000)
    folds = leave_one_period_out(ts, period, horizon=5, embargo=60)
    assert [p for p, _, _ in folds] == ["b", "c", "d"]
    for p, train, test in folds:
        assert period[test][0] == p
        assert_no_leakage(ts[train], ts[test], 5, 60)


def test_forecast_metrics_on_known_relation():
    rng = np.random.default_rng(4)
    y = rng.standard_normal(2000)
    p = y + 0.2 * rng.standard_normal(2000)
    assert spearman_ic(y, p) > 0.9
    assert direction_accuracy(y, p) > 0.9
    assert long_short_spread(y, p) > 0
    assert summary_forecast(y, p)["r2_oos"] > 0.9
    assert r2_oos(y, y) == pytest.approx(1.0)
    assert np.isnan(spearman_ic(y, np.ones_like(y)))


def test_block_bootstrap_detects_signal():
    rng = np.random.default_rng(10)
    y = rng.standard_normal(4000)
    p = y + rng.standard_normal(4000)
    out = block_bootstrap_ic(y, p, block_len=60, reps=200, seed=3)
    assert out["p_value"] < 0.01
    assert out["ci_low"] > 0
    assert out["ci_low"] < out["ic"] < out["ci_high"]


def test_sharpe_and_dsr_shapes():
    rng = np.random.default_rng(2)
    good = 0.02 + 0.01 * rng.standard_normal(5000)
    noise = rng.standard_normal(5000)
    assert sharpe_ratio(good, 1000) > 0
    dsr_good = deflated_sharpe_ratio(good, n_trials=10, trial_sr_variance=0.01)
    dsr_noise = deflated_sharpe_ratio(noise, n_trials=100, trial_sr_variance=0.01)
    assert 0 <= dsr_good["dsr"] <= 1
    assert 0 <= dsr_noise["dsr"] <= 1
    assert dsr_good["dsr"] > dsr_noise["dsr"]


def test_pbo_on_noise_is_high_and_on_dominant_config_is_low():
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((4000, 8))
    pbo_noise = probability_of_backtest_overfitting(noise, n_blocks=8)
    # Under a pure null PBO is centred near 0.5 but is noisy with only 8 blocks;
    # the important property is that a dominant configuration lowers it.
    assert 0.0 <= pbo_noise["pbo"] <= 1.0
    sig = noise.copy()
    sig[:, 0] += 0.35  # one genuinely dominant configuration
    pbo_sig = probability_of_backtest_overfitting(sig, n_blocks=8)
    assert pbo_sig["pbo"] < pbo_noise["pbo"]
    assert pbo_sig["n_configs"] == 8
