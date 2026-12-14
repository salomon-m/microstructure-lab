"""Feature and target correctness, including look-ahead checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlab.micro.features import (FEATURE_SETS, HORIZONS_ALL, TRADE_FEATURES,
                                 add_targets, compute_features)


def test_all_feature_sets_are_finite_on_synthetic(synthetic_bars):
    for name, cols in FEATURE_SETS.items():
        assert cols, name
        missing = [c for c in cols if c not in synthetic_bars.columns]
        assert not missing, f"{name}: {missing}"
        # rv_60 uses min_periods=20; the production pipeline drops WARMUP_SEC=300.
        vals = synthetic_bars[cols].iloc[300:].to_numpy(float)
        assert np.isfinite(vals).all(), name
    assert set(FEATURE_SETS["ofi"]).issubset(FEATURE_SETS["micro"])
    assert set(FEATURE_SETS["micro"]).issubset(FEATURE_SETS["depth"])
    assert set(FEATURE_SETS["depth"]).issubset(FEATURE_SETS["trades"])


def test_feature_definitions_match_identities(synthetic_bars):
    df = synthetic_bars
    mid = (df["bid"] + df["ask"]) / 2.0
    assert np.allclose(df["mid"], mid)
    assert np.allclose(df["rel_spread_bps"], (df["ask"] - df["bid"]) / mid * 1e4)
    expected_micro = (df["bid"] * df["ask_qty"] + df["ask"] * df["bid_qty"]) / (
        df["bid_qty"] + df["ask_qty"])
    assert np.allclose(df["microprice"], expected_micro)
    assert np.allclose(df["micro_dev_bps"], (expected_micro - mid) / mid * 1e4)
    assert np.allclose(df["qimb"], (df["bid_qty"] - df["ask_qty"]) /
                       (df["bid_qty"] + df["ask_qty"]))
    assert np.allclose(df["tfi"], (df["buy_qty"] - df["sell_qty"]) /
                       np.maximum(df["buy_qty"] + df["sell_qty"], 1e-12))


def test_targets_are_strictly_forward(synthetic_bars):
    df = add_targets(synthetic_bars, horizons=[1, 5, 30])
    mid = df["mid"].to_numpy(float)
    for h in [1, 5, 30]:
        y = df[f"fwd_ret_{h}"].to_numpy(float)
        t = 123
        expected = (mid[t + h] - mid[t]) / mid[t] * 1e4
        assert np.isclose(y[t], expected)
        assert np.isnan(y[-h:]).all()
        assert np.array_equal(df[f"fwd_sign_{h}"].to_numpy(float)[:-h],
                              np.sign(y[:-h]))


def test_no_lookahead_in_features(synthetic_bars):
    base = synthetic_bars.iloc[:900].copy()
    cutoff = 600
    altered = base.copy()
    # Shock every future quote/trade by a large amount; features before cutoff
    # must not change because they are causal.
    altered.loc[cutoff:, ["bid", "ask"]] *= 1.25
    altered.loc[cutoff:, ["bid_qty", "ask_qty"]] *= 7.0
    altered.loc[cutoff:, "ofi_raw"] *= -9.0
    altered.loc[cutoff:, ["buy_qty", "sell_qty"]] = altered.loc[cutoff:, ["sell_qty", "buy_qty"]].values
    a = compute_features(base)
    b = compute_features(altered)
    for c in TRADE_FEATURES + ["mid", "spread", "microprice"]:
        assert np.allclose(a[c].to_numpy(float)[:cutoff], b[c].to_numpy(float)[:cutoff],
                           equal_nan=True), c
    # And targets do change when the future changes (sanity check).
    ta = add_targets(a)
    tb = add_targets(b)
    assert not np.allclose(ta["fwd_ret_5"].to_numpy()[cutoff - 10:cutoff],
                           tb["fwd_ret_5"].to_numpy()[cutoff - 10:cutoff])


def test_banded_depth_features():
    n = 40
    df = pd.DataFrame({
        "sec": np.arange(n), "bid": 100.0, "ask": 101.0, "bid_qty": 2.0, "ask_qty": 2.0,
        "ofi_raw": 0.0, "bid_added": 0.0, "bid_removed": 0.0, "ask_added": 0.0,
        "ask_removed": 0.0, "buy_qty": 0.0, "sell_qty": 0.0, "trade_qty": 0.0,
        "trade_notional": 0.0, "trade_vwap": np.nan, "max_trade_notional": 0.0,
        "n_trades": 0.0,
    })
    for k in range(1, 6):
        df[f"bid_notional_{k}"] = 1000.0 * k
        df[f"ask_notional_{k}"] = 500.0 * k
    out = compute_features(df)
    assert np.allclose(out["depth_imb_1"], (1000 - 500) / 1500)
    assert np.allclose(out["log_depth_1"], np.log1p(1500.0))
    assert np.allclose(out["depth_slope"], (3000 - 1500) / 1500)


def test_all_horizons_available():
    assert HORIZONS_ALL == [1, 5, 15, 30, 60, 120]
