"""Synthetic power checks and the Hawkes extension."""
from __future__ import annotations

import numpy as np

from mlab.experiments.controls import _ridge_fit_predict
from mlab.micro.features import FEATURE_SETS
from mlab.models.hawkes import (discrete_hawkes_intensity, fit_hawkes,
                                fit_hawkes_discrete, intensity_on_grid,
                                simulate_hawkes, simulate_hawkes_discrete)
from mlab.synthetic import simulate_bars
from mlab.validation.metrics import spearman_ic
from mlab.validation.splits import purged_chronological_split


def _ic_for_alpha(alpha: float, seed: int) -> float:
    df = simulate_bars(n=6000, alpha_bps=alpha, seed=seed).reset_index(drop=True)
    y = df["fwd_ret_5"].to_numpy(float)
    good = np.isfinite(y)
    m = purged_chronological_split(df["sec"].to_numpy(float)[good], 0.65, 0.15, 5, 60)
    X = df.loc[good, FEATURE_SETS["ofi"]].to_numpy(float)
    p = _ridge_fit_predict(X[m.train], y[good][m.train], X[m.test])
    return spearman_ic(y[good][m.test], p)


def test_synthetic_null_has_no_power_and_alternative_does():
    null_ics = [_ic_for_alpha(0.0, seed) for seed in (100, 101, 102)]
    alt_ics = [_ic_for_alpha(0.6, seed) for seed in (200, 201, 202)]
    assert np.mean(np.abs(null_ics)) < 0.15
    assert np.mean(alt_ics) > 0.08


def test_hawkes_recovers_self_excitation_and_intensity():
    events = simulate_hawkes(mu=0.5, alpha=0.4, beta=1.2, T=8000.0, seed=4)
    assert len(events) > 500
    # Fit the first 4000 events with T set to the last fitted event (the
    # likelihood must not integrate over a future window with no events).
    fit = fit_hawkes(events, max_events=4000, n_starts=1)
    assert 0.05 < fit["branching_ratio"] < 0.85
    assert fit["alpha"] > 0 and fit["beta"] > 0 and fit["mu"] > 0
    assert fit["half_life_sec"] > 0
    grid = np.arange(0, 200, dtype=np.int64)
    lam = intensity_on_grid(np.floor(events).astype(np.int64), grid,
                            fit["mu"], fit["alpha"], fit["beta"])
    assert len(lam) == len(grid)
    assert np.isfinite(lam).all() and (lam > 0).all()


def test_event_time_hawkes_keeps_tied_timestamps():
    # Exchange timestamps tie at millisecond resolution; ties must not be
    # silently dropped (the old np.unique bug reduced 12000 events to 5112).
    base = np.linspace(0.0, 300.0, 400)
    events = np.repeat(base, 3)  # three trades per timestamp
    fit = fit_hawkes(events, T=301.0, n_starts=1)
    assert fit["n_events"] == len(events)
    assert 0 < fit["branching_ratio"] < 1
    assert np.isfinite(fit["loglik"]) and fit["lr_vs_poisson"] > 0


def test_discrete_hawkes_recovers_parameters_and_intensity():
    y = simulate_hawkes_discrete(mu=2.0, rho=0.5, phi=0.5, T=6000, seed=0)
    fit = fit_hawkes_discrete(y)
    assert 0.35 < fit["branching_ratio"] < 0.65
    assert 0.35 < fit["phi"] < 0.65
    assert 1.5 < fit["mu"] < 2.6
    assert fit["lr_vs_poisson"] > 100
    lam = discrete_hawkes_intensity(y, fit["mu"], fit["rho"], fit["phi"])
    assert len(lam) == len(y) and np.isfinite(lam).all() and (lam > 0).all()


def test_hawkes_requires_enough_events():
    try:
        fit_hawkes(np.arange(10.0))
    except ValueError as exc:
        assert "at least 50" in str(exc)
    else:
        raise AssertionError("expected ValueError")
