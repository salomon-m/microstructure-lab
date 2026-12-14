"""Execution simulation for short-horizon signals on 1-second bars.

Deliberately conservative defaults: taker fees on both sides, full quoted
spread, latency of one second, and a square-root impact charge proportional to
order size relative to top-of-book depth. No queue-position advantage is
assumed in the headline results. Results are *simulated*, never actual trading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import ExecutionConfig
from ..validation.metrics import block_bootstrap_mean, max_drawdown, sharpe_ratio
from .costs import square_root_impact_bps, participation_rate

EPS = 1e-12


def _prepare(df: pd.DataFrame, pred: np.ndarray | None = None) -> pd.DataFrame:
    d = df.copy()
    if pred is not None:
        d["pred"] = np.asarray(pred, dtype=float)
    need = ["sec", "bid", "ask", "bid_qty", "ask_qty", "mid"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError(f"simulation requires columns {missing}")
    for c in ["trade_low", "trade_high", "trade_vwap", "n_trades"]:
        if c not in d.columns:
            d[c] = np.nan if c != "n_trades" else 0.0
    return d.reset_index(drop=True)


def _align_net(idx_all: np.ndarray, valid: np.ndarray, net: np.ndarray) -> list[float]:
    """Net PnL aligned to every decision slot (0.0 where no trade was taken)."""
    out = np.zeros(len(idx_all), dtype=float)
    out[np.flatnonzero(valid)] = net
    return out.tolist()


def simulate_taker(df: pd.DataFrame, pred: np.ndarray, horizon_sec: int,
                   cfg: ExecutionConfig, threshold_bps: float = 0.0,
                   step_sec: int | None = None) -> dict:
    """Non-overlapping taker round-trips.

    At each decision time t (every `step_sec`, default = horizon) the signal is
    executed at t + latency using the prevailing ask (long) or bid (short), and
    unwound at t + latency + horizon at the bid/ask. All PnL is in basis points
    of entry notional. Costs are explicit and decomposed.
    """
    d = _prepare(df, pred)
    n = len(d)
    step = int(step_sec or horizon_sec)
    lat = int(round(cfg.latency_sec))
    max_i = n - horizon_sec - lat - 1
    if max_i <= 0:
        return {"n_trades": 0, "error": "not enough bars"}
    idx_all = np.arange(0, max_i, step, dtype=int)
    entry_idx = idx_all + lat
    exit_idx = entry_idx + horizon_sec
    p_all = d["pred"].to_numpy(float)[idx_all]
    side_all = np.sign(p_all)
    side_all[np.abs(p_all) <= threshold_bps] = 0
    idx, p, side = idx_all, p_all, side_all
    bid = d["bid"].to_numpy(float)
    ask = d["ask"].to_numpy(float)
    mid = d["mid"].to_numpy(float)
    bq = d["bid_qty"].to_numpy(float)
    aq = d["ask_qty"].to_numpy(float)
    secv = d["sec"].to_numpy(np.int64)
    # Require contiguous timestamps so no round-trip straddles a data gap
    # (e.g. the boundary between two trading-day windows).
    contiguous = (secv[entry_idx] - secv[idx] == lat) & \
                 (secv[exit_idx] - secv[entry_idx] == horizon_sec)
    valid = (side != 0) & contiguous & np.isfinite(bid[entry_idx]) & np.isfinite(ask[entry_idx]) \
        & np.isfinite(bid[exit_idx]) & np.isfinite(ask[exit_idx]) \
        & (bid[entry_idx] > 0) & (ask[entry_idx] > 0)
    idx, entry_idx, exit_idx, side = idx[valid], entry_idx[valid], exit_idx[valid], side[valid]
    if len(idx) < 10:
        return {"n_trades": int(len(idx)), "error": "too few valid trades"}

    entry_price = np.where(side > 0, ask[entry_idx], bid[entry_idx])
    exit_price = np.where(side > 0, bid[exit_idx], ask[exit_idx])
    gross = side * (exit_price - entry_price) / entry_price * 1e4

    part_entry = np.array([
        participation_rate(cfg.order_notional_usd, entry_price[i],
                           aq[entry_idx[i]] if side[i] > 0 else bq[entry_idx[i]])
        for i in range(len(idx))])
    part_exit = np.array([
        participation_rate(cfg.order_notional_usd, exit_price[i],
                           bq[exit_idx[i]] if side[i] > 0 else aq[exit_idx[i]])
        for i in range(len(idx))])
    impact = np.array([square_root_impact_bps(pe, cfg.impact_coef) for pe in part_entry]) + \
             np.array([square_root_impact_bps(pe, cfg.impact_coef) for pe in part_exit])
    fees = 2.0 * cfg.fee.taker_fee_bps
    extra = 2.0 * cfg.extra_slippage_bps
    funding = side * cfg.fee.funding_rate_8h_bps * (horizon_sec / (8 * 3600.0))
    spread_cost = np.abs(ask[entry_idx] - bid[entry_idx]) / mid[entry_idx] * 1e4 / 2.0 + \
                  np.abs(ask[exit_idx] - bid[exit_idx]) / mid[exit_idx] * 1e4 / 2.0
    net = gross - fees - impact - extra - funding

    # mid-to-mid paper return (spread-free) and implementation shortfall
    paper = side * (mid[exit_idx] - mid[idx]) / mid[idx] * 1e4
    mid_move = side * (mid[exit_idx] - mid[entry_idx]) / mid[entry_idx] * 1e4
    ishort = paper - net
    # markouts after entry (signal quality / adverse selection)
    def markout(h: int) -> float:
        j = np.minimum(entry_idx + h, n - 1)
        mm = side * (mid[j] - entry_price) / entry_price * 1e4
        return float(np.mean(mm))

    ppy = 365.0 * 24.0 * 3600.0 / horizon_sec
    eq = np.cumprod(1.0 + net / 1e4)
    boot = block_bootstrap_mean(net, block_len=10, reps=400, seed=7)
    out = {
        "n_trades": int(len(net)),
        "horizon_sec": int(horizon_sec),
        "latency_sec": lat,
        "threshold_bps": float(threshold_bps),
        "mean_gross_bps": float(np.mean(gross)),
        "mean_net_bps": float(np.mean(net)),
        "median_net_bps": float(np.median(net)),
        "std_net_bps": float(np.std(net, ddof=1)),
        "mean_fee_bps": float(fees),
        "mean_spread_cost_bps": float(np.mean(spread_cost)),
        "mean_impact_bps": float(np.mean(impact)),
        "mean_funding_bps": float(np.mean(funding)),
        "mean_implementation_shortfall_bps": float(np.mean(ishort)),
        "mean_trade_direction_hit_rate": float(np.mean(gross > 0)),
        "mean_net_win_rate": float(np.mean(net > 0)),
        "net_sharpe_per_trade": (float(np.mean(net) / np.std(net, ddof=1))
                                 if np.std(net, ddof=1) > EPS else None),
        "net_sharpe_annualised": sharpe_ratio(net, ppy),
        "gross_sharpe_annualised": sharpe_ratio(gross, ppy),
        "max_drawdown": max_drawdown(net / 1e4),
        "total_net_return": float(eq[-1] - 1.0),
        "avg_participation_entry": float(np.mean(part_entry)),
        "mean_markout_1s_bps": markout(1),
        "mean_markout_5s_bps": markout(5),
        "mean_markout_30s_bps": markout(30),
        "bootstrap_net_bps": boot,
        "long_share": float(np.mean(side > 0)),
        "mean_mid_move_bps": float(np.mean(mid_move)),
        "mean_all_in_cost_bps": float(np.mean(mid_move - net)),
        "costs_share_of_mid_move": (float(1.0 - np.mean(net) / np.mean(mid_move))
                                    if np.mean(mid_move) > 0 else None),
        "net_series": net.tolist(),
        "net_aligned": _align_net(idx_all, valid, net),
        "equity_curve": eq.tolist(),
        "equity_t_sec": d["sec"].to_numpy()[exit_idx].astype(int).tolist(),
        "trades_sample": pd.DataFrame({
            "decision_sec": d["sec"].to_numpy()[idx], "side": side,
            "entry_price": entry_price, "exit_price": exit_price,
            "gross_bps": gross, "net_bps": net,
            "pred_bps": p[valid],
        }).head(500).to_dict(orient="records"),
    }
    return out


def simulate_maker_entry(df: pd.DataFrame, pred: np.ndarray, horizon_sec: int,
                         cfg: ExecutionConfig, threshold_bps: float = 0.0,
                         fill_window_sec: int = 5) -> dict:
    """Passive-entry variant (optimistic bound; no queue-position model).

    A long limit order is placed at the prevailing bid at t+latency and is
    assumed filled if any trade at or below that price occurs within
    `fill_window_sec` (trade_low <= limit). Exit is taker at the touch after the
    horizon. Maker fee is charged on entry, taker fee on exit. This ignores queue
    priority, so fills (and results) are an upper bound and are labelled as such.
    """
    d = _prepare(df, pred)
    n = len(d)
    lat = int(round(cfg.latency_sec))
    step = horizon_sec
    max_i = n - horizon_sec - lat - fill_window_sec - 1
    idx = np.arange(0, max(1, max_i), step, dtype=int)
    if len(idx) < 10:
        return {"n_trades": 0, "error": "not enough bars"}
    entry_idx = idx + lat
    exit_idx = entry_idx + horizon_sec
    p = d["pred"].to_numpy(float)[idx]
    side = np.sign(p)
    side[np.abs(p) <= threshold_bps] = 0
    bid, ask = d["bid"].to_numpy(float), d["ask"].to_numpy(float)
    mid = d["mid"].to_numpy(float)
    low, high = d["trade_low"].to_numpy(float), d["trade_high"].to_numpy(float)
    limit = np.where(side > 0, bid[entry_idx], ask[entry_idx])
    fill = np.zeros(len(idx), dtype=bool)
    for k in range(len(idx)):
        if side[k] == 0:
            continue
        lo = entry_idx[k]
        hi = min(lo + fill_window_sec, n - 1)
        seg_low, seg_high = low[lo:hi + 1], high[lo:hi + 1]
        if side[k] > 0:
            fill[k] = np.nanmin(seg_low) <= limit[k] if np.isfinite(seg_low).any() else False
        else:
            fill[k] = np.nanmax(seg_high) >= limit[k] if np.isfinite(seg_high).any() else False
    secv = d["sec"].to_numpy(np.int64)
    contiguous = (secv[entry_idx] - secv[idx] == lat) & \
                 (secv[exit_idx] - secv[entry_idx] == horizon_sec)
    valid = fill & contiguous & np.isfinite(ask[exit_idx]) & np.isfinite(bid[exit_idx])
    idx, entry_idx, exit_idx, side, p = idx[valid], entry_idx[valid], exit_idx[valid], side[valid], p[valid]
    if len(idx) < 10:
        return {"n_trades": int(len(idx)), "error": "too few maker fills"}
    entry_price = np.where(side > 0, bid[entry_idx], ask[entry_idx])
    exit_price = np.where(side > 0, bid[exit_idx], ask[exit_idx])
    gross = side * (exit_price - entry_price) / entry_price * 1e4 - cfg.extra_slippage_bps * 2
    net = gross - cfg.fee.maker_fee_bps - cfg.fee.taker_fee_bps - cfg.fee.funding_rate_8h_bps * (horizon_sec / (8 * 3600.0)) * side
    ppy = 365.0 * 24.0 * 3600.0 / horizon_sec
    return {
        "n_signals": int(len(p)), "n_trades": int(len(net)),
        "fill_rate": float(len(net) / max(len(p), 1)),
        "horizon_sec": int(horizon_sec),
        "mean_gross_bps": float(np.mean(gross)), "mean_net_bps": float(np.mean(net)),
        "net_sharpe_annualised": sharpe_ratio(net, ppy),
        "mean_markout_5s_bps": float(np.mean(side * (mid[np.minimum(entry_idx + 5, n - 1)] - entry_price) / entry_price * 1e4)),
        "caveat": "Maker fills ignore queue priority; results are an optimistic upper bound.",
    }


def cost_sensitivity(df: pd.DataFrame, pred: np.ndarray, horizon_sec: int,
                     cfg: ExecutionConfig, fee_grid: list[float] | None = None,
                     latency_grid: list[int] | None = None,
                     impact_grid: list[float] | None = None,
                     threshold_grid: list[float] | None = None) -> dict:
    """Grid over fees, latency, impact coefficient and signal threshold."""
    from copy import deepcopy

    fee_grid = fee_grid or [0.0, 1.0, 2.0, 5.0, 10.0]
    latency_grid = latency_grid or [1, 2, 5, 10]
    impact_grid = impact_grid or [0.0, 0.5, 1.0, 2.0, 5.0]
    threshold_grid = threshold_grid or [0.0, 0.5, 1.0, 2.0, 5.0]

    fee_rows = []
    for f in fee_grid:
        c = deepcopy(cfg)
        c.fee.taker_fee_bps = float(f)
        r = simulate_taker(df, pred, horizon_sec, c)
        fee_rows.append({"taker_fee_bps": f, "net_bps": r.get("mean_net_bps"),
                         "sharpe": r.get("net_sharpe_annualised")})
    lat_rows = []
    for l in latency_grid:
        c = deepcopy(cfg)
        c.latency_sec = int(l)
        r = simulate_taker(df, pred, horizon_sec, c)
        lat_rows.append({"latency_sec": l, "net_bps": r.get("mean_net_bps"),
                         "sharpe": r.get("net_sharpe_annualised")})
    imp_rows = []
    for k in impact_grid:
        c = deepcopy(cfg)
        c.impact_coef = float(k)
        r = simulate_taker(df, pred, horizon_sec, c)
        imp_rows.append({"impact_coef": k, "net_bps": r.get("mean_net_bps"),
                         "sharpe": r.get("net_sharpe_annualised")})
    thr_rows = []
    for th in threshold_grid:
        r = simulate_taker(df, pred, horizon_sec, cfg, threshold_bps=th)
        thr_rows.append({"threshold_bps": th, "n_trades": r.get("n_trades"),
                         "net_bps": r.get("mean_net_bps"),
                         "sharpe": r.get("net_sharpe_annualised")})
    return {"fee_sensitivity": fee_rows, "latency_sensitivity": lat_rows,
            "impact_sensitivity": imp_rows, "threshold_sensitivity": thr_rows}
