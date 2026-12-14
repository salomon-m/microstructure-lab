"""Execution-cost accounting and non-overlapping simulation invariants."""
from __future__ import annotations

import numpy as np

from mlab.config import ExecutionConfig, FeeConfig, LabConfig
from mlab.execution.costs import (calibrate_impact, participation_rate,
                                  square_root_impact_bps, total_round_trip_cost_bps)
from mlab.execution.simulator import (cost_sensitivity, simulate_maker_entry,
                                      simulate_taker)


def test_cost_identities_and_monotonicity():
    assert np.isclose(participation_rate(1000.0, 100.0, 5.0), 2.0)
    assert np.isclose(participation_rate(1000.0, 100.0, 0.0), 1000.0 / 1e-12)
    assert square_root_impact_bps(4.0, 0.5) == 1.0
    assert square_root_impact_bps(9.0, 0.5) > square_root_impact_bps(4.0, 0.5)
    cfg = ExecutionConfig(fee=FeeConfig(taker_fee_bps=5.0, maker_fee_bps=2.0))
    c = total_round_trip_cost_bps(cfg, spread_bps=0.1, entry_participation=1.0,
                                  exit_participation=1.0)
    assert np.isclose(c, 10.0 + 0.1 + 1.0)


def test_taker_simulation_accounting(synthetic_bars):
    df = synthetic_bars
    cfg = ExecutionConfig()
    pred = df["fwd_ret_5"].to_numpy(float)
    out = simulate_taker(df, pred, 5, cfg)
    assert out["n_trades"] > 100
    assert np.isclose(out["mean_net_bps"],
                      out["mean_gross_bps"] - out["mean_fee_bps"] - out["mean_impact_bps"]
                      - 2 * cfg.extra_slippage_bps - out["mean_funding_bps"])
    assert np.isclose(np.mean(out["net_series"]), out["mean_net_bps"])
    n_slots = len(range(0, len(df) - 5 - int(cfg.latency_sec) - 1, 5))
    assert len(out["net_aligned"]) == n_slots
    assert np.isclose(np.sum(out["net_aligned"]), np.sum(out["net_series"]))
    assert np.all(np.diff(out["equity_t_sec"]) >= 5)


def test_taker_latency_and_fees_reduce_net(synthetic_bars):
    df = synthetic_bars
    pred = df["fwd_ret_5"].to_numpy(float)
    base = simulate_taker(df, pred, 5, ExecutionConfig())
    slow = ExecutionConfig()
    slow.latency_sec = 3
    slow_out = simulate_taker(df, pred, 5, slow)
    assert slow_out["n_trades"] > 0 and slow_out["latency_sec"] == 3
    assert slow_out["mean_fee_bps"] == base["mean_fee_bps"] == 10.0
    sens = cost_sensitivity(df, pred, 5, ExecutionConfig())
    fees = [r["net_bps"] for r in sens["fee_sensitivity"] if r["net_bps"] is not None]
    assert all(a >= b - 1e-9 for a, b in zip(fees, fees[1:]))


def test_maker_variant_is_labelled_optimistic(synthetic_bars):
    df = synthetic_bars
    pred = df["fwd_ret_5"].to_numpy(float)
    out = simulate_maker_entry(df, pred, 5, ExecutionConfig())
    assert out["n_trades"] > 0
    assert "queue" in out["caveat"].lower()
    assert 0.0 <= out["fill_rate"] <= 1.0


def test_impact_calibration_output(synthetic_bars):
    out = calibrate_impact(synthetic_bars, horizons=(1, 5, 30))
    assert set(out["horizons"]) <= {"h1", "h5", "h30"}
    for h, row in out["horizons"].items():
        assert np.isfinite(row["lambda_bps_per_unit"])
        assert row["n"] > 100


def test_config_defaults_are_realistic():
    cfg = LabConfig()
    assert cfg.execution.fee.taker_fee_bps == 5.0
    assert cfg.execution.fee.maker_fee_bps == 2.0
    assert cfg.primary_horizon_sec in cfg.horizons_sec
