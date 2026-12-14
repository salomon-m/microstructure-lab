"""Feature engineering for 1-second microstructure bars.

Every feature at time t is computed only from information available up to the end
of second t (inclusive). Targets are future mid-price changes computed strictly
after t. The build step computes features and targets *within each trading day*
before any pooling so that no rolling window or target crosses a day boundary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .orderbook import microprice, relative_spread_bps, trade_flow_imbalance

EPS = 1e-12
HORIZONS_ALL = [1, 5, 15, 30, 60, 120]
WARMUP_SEC = 300

# Feature groups. `baseline` is a price/volatility momentum benchmark kept
# separate from the directional microstructure blocks. `ofi` -> `micro` ->
# `depth` -> `trades` are nested (each step adds one information block), so
# differences measure the incremental value of that block. Keeping past-return
# features out of the OFI block avoids confounding the order-flow signal with
# short-term reversal/momentum, which behaves very differently across regimes.
BASE_FEATURES = ["ret_1", "ret_5", "ret_30", "rv_60"]

OFI_FEATURES = ["ofi_norm", "ofi_lag1", "ofi_roll5", "ofi_roll30", "ofi_decay"]

MICRO_FEATURES = OFI_FEATURES + [
    "micro_dev_bps", "qimb", "qimb_delta_30",
]

DEPTH_FEATURES = MICRO_FEATURES + [
    "depth_imb_1", "depth_imb_2", "depth_imb_5", "depth_imb_avg",
    "log_depth_1", "depth_slope", "ofi_x_depthimb",
]

TRADE_FEATURES = DEPTH_FEATURES + [
    "tfi", "tfi_roll5", "tfi_roll30", "signed_qty_norm", "trade_intensity",
    "log_avg_trade_notional", "vwap_dev_bps", "spread_z",
    "cancel_imbalance", "replenish_ratio",
]

FEATURE_SETS = {
    "baseline": BASE_FEATURES,
    "ofi": OFI_FEATURES,
    "micro": MICRO_FEATURES,
    "depth": DEPTH_FEATURES,
    "trades": TRADE_FEATURES,
}

FEATURE_DESCRIPTIONS = {
    "ret_1": "Last 1-second mid-price log return (bps)",
    "ret_5": "Last 5-second mid-price log return (bps)",
    "ret_30": "Last 30-second mid-price log return (bps)",
    "rv_60": "Realized volatility: 60s rolling std of 1s returns, scaled to 1-minute (bps)",
    "ofi_norm": "Order Flow Imbalance of current second / rolling median top-of-book depth",
    "ofi_lag1": "One-second lag of normalized OFI",
    "ofi_roll5": "5-second rolling sum of normalized OFI",
    "ofi_roll30": "30-second rolling sum of normalized OFI",
    "ofi_decay": "EWM (half-life 5s) normalized OFI",
    "micro_dev_bps": "(microprice - mid) / mid in bps",
    "qimb": "Queue imbalance (bid_qty - ask_qty)/(bid_qty + ask_qty) at end of second",
    "qimb_delta_30": "Change in queue imbalance over 30 seconds",
    "depth_imb_1": "BookDepth notional imbalance within +/-1% of mid",
    "depth_imb_2": "BookDepth notional imbalance within +/-2% of mid",
    "depth_imb_5": "BookDepth notional imbalance within +/-5% of mid",
    "depth_imb_avg": "Average of +/-1..5% depth band imbalances",
    "log_depth_1": "ln(1 + bid+ask notional within +/-1%)",
    "depth_slope": "Depth growth from +/-1% to +/-2% band: (D2-D1)/D1",
    "ofi_x_depthimb": "Interaction: ofi_roll5 * depth_imb_1",
    "tfi": "Trade flow imbalance of current second (taker buy vs sell volume)",
    "tfi_roll5": "5-second volume-weighted trade flow imbalance",
    "tfi_roll30": "30-second volume-weighted trade flow imbalance",
    "signed_qty_norm": "Signed taker volume / 60s average traded volume per second",
    "trade_intensity": "ln(1 + number of trades in the second)",
    "log_avg_trade_notional": "ln(1 + average trade notional USD) in the second",
    "vwap_dev_bps": "(trade VWAP - mid) / mid in bps",
    "spread_z": "Z-score of relative quoted spread vs trailing 300s distribution",
    "cancel_imbalance": "(bid cancellations - ask cancellations)/(bid+ask cancellations), 30s",
    "replenish_ratio": "(depth added)/(depth removed) at top of book, 30s",
}


def normalized_entropy_weights(n: int) -> np.ndarray:
    return np.ones(n) / max(n, 1)


def compute_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute all microstructure features on a continuous 1-second bar frame.

    Expected columns: ts (int seconds, sorted), bid, ask, bid_qty, ask_qty,
    ofi_raw, bid_added, bid_removed, ask_added, ask_removed, buy_qty, sell_qty,
    trade_qty, trade_notional, trade_vwap, max_trade_notional, n_trades, and
    optional depth band columns bid_notional_1..5 / ask_notional_1..5.
    """
    df = bars.copy()
    n = len(df)
    if n == 0:
        return df
    bid = df["bid"].to_numpy(float)
    ask = df["ask"].to_numpy(float)
    bq = df["bid_qty"].to_numpy(float)
    aq = df["ask_qty"].to_numpy(float)
    mid = (bid + ask) / 2.0
    df["mid"] = mid
    df["spread"] = ask - bid
    df["rel_spread_bps"] = relative_spread_bps(bid, ask, mid)
    df["microprice"] = microprice(bid, ask, bq, aq)
    df["micro_dev_bps"] = (df["microprice"] - mid) / np.maximum(mid, EPS) * 1e4
    df["qimb"] = (bq - aq) / np.maximum(bq + aq, EPS)
    df["qimb_delta_30"] = df["qimb"] - df["qimb"].shift(30)
    df["log_depth"] = np.log1p(np.maximum(bq, 0) + np.maximum(aq, 0))

    log_mid = np.log(np.maximum(mid, EPS))
    ret1 = pd.Series(log_mid, index=df.index).diff() * 1e4
    ret1.iloc[0] = 0.0
    # keep returns in bps; log returns approximate simple returns at 1s horizon
    df["ret_1"] = ret1
    df["ret_5"] = ret1.rolling(5, min_periods=1).sum()
    df["ret_30"] = ret1.rolling(30, min_periods=1).sum()
    df["rv_60"] = ret1.rolling(60, min_periods=20).std() * np.sqrt(60.0)

    # --- OFI normalization by trailing median top-of-book depth --------------
    top_depth = pd.Series(np.maximum(bq, 0) + np.maximum(aq, 0), index=df.index)
    depth_med = top_depth.rolling(300, min_periods=10).median().clip(lower=EPS)
    ofi_raw = pd.Series(df["ofi_raw"].to_numpy(float), index=df.index).fillna(0.0)
    ofi_n = ofi_raw / depth_med
    df["ofi_norm"] = ofi_n
    df["ofi_lag1"] = ofi_n.shift(1).fillna(0.0)
    df["ofi_roll5"] = ofi_n.rolling(5, min_periods=1).sum()
    df["ofi_roll30"] = ofi_n.rolling(30, min_periods=1).sum()
    df["ofi_decay"] = ofi_n.ewm(halflife=5, adjust=False).mean()

    # --- trades ---------------------------------------------------------------
    buy_q = pd.Series(df["buy_qty"].to_numpy(float), index=df.index).fillna(0.0)
    sell_q = pd.Series(df["sell_qty"].to_numpy(float), index=df.index).fillna(0.0)
    tot_q = buy_q + sell_q
    signed = buy_q - sell_q
    df["tfi"] = np.where(tot_q > EPS, signed / np.maximum(tot_q, EPS), 0.0)
    df["tfi_roll5"] = signed.rolling(5, min_periods=1).sum() / tot_q.rolling(5, min_periods=1).sum().clip(lower=EPS)
    df["tfi_roll30"] = signed.rolling(30, min_periods=1).sum() / tot_q.rolling(30, min_periods=1).sum().clip(lower=EPS)
    vol_avg = tot_q.rolling(60, min_periods=10).mean().clip(lower=EPS)
    df["signed_qty_norm"] = signed / vol_avg
    n_trades = pd.Series(df["n_trades"].to_numpy(float), index=df.index).fillna(0.0)
    df["trade_intensity"] = np.log1p(n_trades)
    trade_notional = pd.Series(df["trade_notional"].to_numpy(float), index=df.index).fillna(0.0)
    avg_notional = trade_notional / n_trades.replace(0, np.nan)
    df["log_avg_trade_notional"] = np.log1p(avg_notional.fillna(0.0))
    vwap = pd.Series(df["trade_vwap"].to_numpy(float), index=df.index)
    df["vwap_dev_bps"] = np.where(trade_notional > 0, (vwap - df["mid"]) / np.maximum(df["mid"], EPS) * 1e4, 0.0)
    rs = pd.Series(df["rel_spread_bps"].to_numpy(float), index=df.index)
    rs_med = rs.rolling(300, min_periods=30).median()
    rs_std = rs.rolling(300, min_periods=30).std().clip(lower=EPS)
    df["spread_z"] = ((rs - rs_med) / rs_std).clip(-10, 10)

    # --- cancellation / replenishment proxies (top of book) -------------------
    bid_rem = pd.Series(df["bid_removed"].to_numpy(float), index=df.index).fillna(0.0)
    ask_rem = pd.Series(df["ask_removed"].to_numpy(float), index=df.index).fillna(0.0)
    bid_add = pd.Series(df["bid_added"].to_numpy(float), index=df.index).fillna(0.0)
    ask_add = pd.Series(df["ask_added"].to_numpy(float), index=df.index).fillna(0.0)
    rem30 = (bid_rem + ask_rem).rolling(30, min_periods=1).sum()
    add30 = (bid_add + ask_add).rolling(30, min_periods=1).sum()
    bid_rem30 = bid_rem.rolling(30, min_periods=1).sum()
    ask_rem30 = ask_rem.rolling(30, min_periods=1).sum()
    df["cancel_imbalance"] = (bid_rem30 - ask_rem30) / np.maximum(bid_rem30 + ask_rem30, EPS)
    df["replenish_ratio"] = np.log((add30 + EPS) / (rem30 + EPS))

    # --- banded depth from bookDepth snapshots (optional) ---------------------
    has_depth = all(f"bid_notional_{k}" in df.columns for k in (1, 2, 5))
    if has_depth:
        imb = {}
        for k in (1, 2, 3, 4, 5):
            bc, ac = f"bid_notional_{k}", f"ask_notional_{k}"
            if bc in df.columns and ac in df.columns:
                b = df[bc].to_numpy(float)
                a = df[ac].to_numpy(float)
                imb[k] = (b - a) / np.maximum(np.abs(b) + np.abs(a), EPS)
                df[f"depth_imb_{k}"] = imb[k]
            else:
                df[f"depth_imb_{k}"] = 0.0
        df["depth_imb_avg"] = np.mean([df[f"depth_imb_{k}"].to_numpy(float) for k in (1, 2, 3, 4, 5)], axis=0)
        d1 = df["bid_notional_1"].fillna(0.0) + df["ask_notional_1"].fillna(0.0)
        d2 = df["bid_notional_2"].fillna(0.0) + df["ask_notional_2"].fillna(0.0)
        df["log_depth_1"] = np.log1p(np.maximum(d1, 0.0))
        df["depth_slope"] = (d2 - d1) / np.maximum(d1, EPS)
    else:
        for k in (1, 2, 3, 4, 5):
            df[f"depth_imb_{k}"] = 0.0
        df["depth_imb_avg"] = 0.0
        df["log_depth_1"] = 0.0
        df["depth_slope"] = 0.0
    df["ofi_x_depthimb"] = df["ofi_roll5"] * df["depth_imb_1"]

    # Replace residual infinities/NaNs in features (never silently in targets)
    feat_cols = TRADE_FEATURES
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def add_targets(bars: pd.DataFrame, horizons: list[int] | None = None) -> pd.DataFrame:
    """Add forward mid-price returns in bps for each horizon (within one day).

    fwd_ret_{h} = (mid_{t+h} - mid_t) / mid_t * 1e4
    """
    horizons = horizons or HORIZONS_ALL
    df = bars.copy()
    mid = df["mid"].to_numpy(float)
    n = len(mid)
    for h in horizons:
        fwd = np.full(n, np.nan)
        if h < n:
            fwd[:-h] = (mid[h:] - mid[:-h]) / np.maximum(mid[:-h], EPS) * 1e4
        df[f"fwd_ret_{h}"] = fwd
        df[f"fwd_sign_{h}"] = np.sign(fwd)
    return df


def strategy_returns_from_signal(signal: np.ndarray, mid: np.ndarray, horizon: int) -> np.ndarray:
    """Simple no-cost, same-timestamp research return for a signal held h bars."""
    n = len(mid)
    out = np.full(n - horizon, np.nan)
    if n <= horizon:
        return out
    out[:] = np.sign(signal[: n - horizon]) * (mid[horizon:] - mid[: n - horizon]) / mid[: n - horizon] * 1e4
    return out
