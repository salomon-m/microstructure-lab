"""Synthetic data generators used ONLY for tests and statistical controls.

All synthetic output is explicitly labelled. It is never mixed into the real
Binance research sample without that label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .micro.features import compute_features


def simulate_bars(n: int = 20_000, alpha_bps: float = 0.0, phi: float = 0.6,
                  noise_bps: float = 0.8, spread_bps: float = 1.0,
                  seed: int = 0, start_price: float = 40_000.0,
                  start_sec: int = 1_700_000_000) -> pd.DataFrame:
    """Synthetic 1s bars with a controlled OFI -> future-return relation.

    DGP:
        x_t   = phi * x_{t-1} + eps_t               (normalized OFI, AR(1))
        r_{t+1} = alpha_bps * x_t + eta_t           (future 1s return in bps)
        mid_{t+1} = mid_t * exp(r_{t+1} / 1e4)

    Quotes are placed symmetrically around the mid with a constant relative
    spread; quoted sizes are inversely related to x_t so that the top-of-book
    queue imbalance and microprice carry the same information as OFI. Trades are
    generated with a taker-buy probability increasing in x_t.

    alpha_bps = 0 is the null (no predictability); alpha_bps > 0 is an
    alternative used to check statistical power.
    """
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    innov = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi ** 2) * innov[i]
    x = np.clip(x, -4, 4)
    # r_{t+1} = alpha * x_t + eta_{t+1}: the return realised from t to t+1
    # depends only on information known at t (plus independent noise).
    ret = np.zeros(n)
    ret[1:] = alpha_bps * x[:-1] + noise_bps * rng.standard_normal(n - 1)
    log_mid = np.log(start_price) + np.cumsum(ret / 1e4)
    mid = np.exp(log_mid)
    half_spread = mid * spread_bps / 1e4 / 2.0
    bid = mid - half_spread
    ask = mid + half_spread
    base_size = 4.0
    bid_qty = base_size * np.exp(-0.25 * x) * (0.8 + 0.4 * rng.random(n))
    ask_qty = base_size * np.exp(0.25 * x) * (0.8 + 0.4 * rng.random(n))
    ofi = 100.0 * x  # arbitrary raw units; normalization divides by depth
    # trades: Poisson count with buy probability linked to x
    counts = rng.poisson(1.0, n)
    p_buy = 1.0 / (1.0 + np.exp(-0.8 * x))
    buy_qty = np.zeros(n)
    sell_qty = np.zeros(n)
    for i in range(n):
        if counts[i] == 0:
            continue
        buys = rng.binomial(counts[i], p_buy[i])
        sells = counts[i] - buys
        buy_qty[i] = buys * rng.uniform(0.01, 0.5)
        sell_qty[i] = sells * rng.uniform(0.01, 0.5)
    trade_qty = buy_qty + sell_qty
    df = pd.DataFrame({
        "sec": np.arange(start_sec, start_sec + n, dtype=np.int64),
        "bid": bid, "ask": ask, "bid_qty": bid_qty, "ask_qty": ask_qty,
        "ofi_raw": ofi, "bid_added": np.maximum(ofi, 0) + 1.0,
        "bid_removed": np.maximum(-ofi, 0) + 1.0,
        "ask_added": np.maximum(-ofi, 0) + 1.0, "ask_removed": np.maximum(ofi, 0) + 1.0,
        "n_quotes": 1.0, "n_crossed": 0.0,
        "buy_qty": buy_qty, "sell_qty": sell_qty,
        "buy_notional": buy_qty * mid, "sell_notional": sell_qty * mid,
        "n_trades": counts.astype(float), "trade_qty": trade_qty,
        "trade_notional": trade_qty * mid,
        "max_trade_notional": np.maximum(buy_qty, sell_qty) * mid,
        "sum_sq_qty": buy_qty ** 2 + sell_qty ** 2,
        "trade_low": np.where(trade_qty > 0, mid, np.nan),
        "trade_high": np.where(trade_qty > 0, mid, np.nan),
        "trade_vwap": mid,
        "quote_age": 0.0,
        "depth_age": -1.0, "has_depth_snapshot": 0, "has_quote_update": 1,
    })
    df["mid"] = (bid + ask) / 2.0
    df = compute_features(df)
    from .micro.features import add_targets
    df = add_targets(df)
    df["synthetic"] = True
    return df


def simulate_random_walk_bars(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Null generator: mid is a driftless random walk independent of OFI."""
    return simulate_bars(n=n, alpha_bps=0.0, seed=seed)


def synthetic_hawkes_events(mu: float = 0.5, alpha: float = 0.4, beta: float = 1.2,
                            T: float = 20_000.0, seed: int = 0) -> np.ndarray:
    from .models.hawkes import simulate_hawkes
    return simulate_hawkes(mu, alpha, beta, T, seed=seed)
