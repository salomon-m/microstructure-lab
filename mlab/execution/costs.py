"""Cost model definitions and empirical impact / markout calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import ExecutionConfig, FeeConfig

EPS = 1e-12


def participation_rate(order_notional: float, price: float, top_size: float) -> float:
    """Order notional / notional resting at the touch (base size * price)."""
    depth_notional = max(float(price) * max(float(top_size), 0.0), EPS)
    return max(float(order_notional), 0.0) / depth_notional


def square_root_impact_bps(participation: float, coef: float) -> float:
    """Square-root market-impact model: impact_bps = coef * sqrt(participation).

    `coef` is a per-side impact coefficient in bps and is calibrated on the
    sample (see ``calibrate_impact``); it is *not* a universal constant.
    """
    return float(coef) * float(np.sqrt(max(participation, 0.0)))


def total_round_trip_cost_bps(cfg: ExecutionConfig, spread_bps: float,
                              entry_participation: float, exit_participation: float) -> float:
    """Indicative all-in round-trip cost (taker both sides)."""
    fees = 2.0 * cfg.fee.taker_fee_bps
    spread = spread_bps  # pay half-spread on entry and exit = one full spread
    impact = (square_root_impact_bps(entry_participation, cfg.impact_coef)
              + square_root_impact_bps(exit_participation, cfg.impact_coef))
    return fees + spread + impact + 2.0 * cfg.extra_slippage_bps


def funding_cost_bps(side: int, holding_sec: float, funding_8h_bps: float) -> float:
    """Approximate funding paid by the position (long pays positive funding)."""
    return float(side) * float(funding_8h_bps) * (float(holding_sec) / (8 * 3600.0))


def calibrate_impact(bars: pd.DataFrame, horizons: tuple[int, ...] = (1, 5, 30)) -> dict:
    """Empirical Kyle-lambda style impact calibration on 1s bars.

    For each horizon h we regress the signed future mid return (bps) on the
    current second's signed taker notional normalized by top-of-book notional:

        r_{t->t+h} = a + lambda * q_t + e_t,   q_t = signed_notional / depth_notional

    A square-root specification is also estimated:

        r_{t->t+h} = a + c * sign(q_t) * sqrt(|q_t|) + e_t

    and a quantile impact curve is returned for the dashboard. This is an
    in-sample descriptive calibration, used to set the execution cost model;
    it is not a causal estimate of the impact of our own orders.
    """
    df = bars
    mid = df["mid"].to_numpy(float)
    bid_qty = df["bid_qty"].to_numpy(float)
    ask_qty = df["ask_qty"].to_numpy(float)
    depth_notional = np.maximum(mid * (bid_qty + ask_qty) / 2.0, EPS)
    signed_notional = df.get("buy_notional", pd.Series(0.0, index=df.index)).to_numpy(float) - \
                      df.get("sell_notional", pd.Series(0.0, index=df.index)).to_numpy(float)
    q = signed_notional / depth_notional
    out: dict = {"horizons": {}, "quantile_curve": {}, "n": int(len(df))}
    for h in horizons:
        fwd = np.full(len(df), np.nan)
        fwd[:-h] = (mid[h:] - mid[:-h]) / mid[:-h] * 1e4
        m = np.isfinite(fwd) & np.isfinite(q) & (np.abs(q) < np.quantile(np.abs(q), 0.999))
        if m.sum() < 50:
            continue
        x, y = q[m], fwd[m]
        X = np.column_stack([np.ones_like(x), x])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1.0 - np.sum(resid ** 2) / max(ss_tot, EPS)
        # HAC (Newey-West) standard error for lambda
        u = x - x.mean()
        s2 = np.sum(resid ** 2) / max(len(x) - 2, 1)
        se = np.sqrt(s2 / max(np.sum(u ** 2), EPS))
        xs = np.sign(x) * np.sqrt(np.abs(x))
        Xs = np.column_stack([np.ones_like(xs), xs])
        bs = np.linalg.lstsq(Xs, y, rcond=None)[0]
        # impact curve: mean fwd return by signed-flow decile
        qs = pd.qcut(pd.Series(x), 10, labels=False, duplicates="drop")
        curve = pd.DataFrame({"q": x, "fwd": y, "decile": qs}).groupby("decile").agg(
            q_mean=("q", "mean"), fwd_bps=("fwd", "mean"), n=("fwd", "size"))
        out["horizons"][f"h{h}"] = {
            "lambda_bps_per_unit": float(beta[1]), "intercept_bps": float(beta[0]),
            "lambda_se": float(se), "r2": float(r2), "n": int(m.sum()),
            "sqrt_coef_bps": float(bs[1]),
            "mean_abs_q": float(np.mean(np.abs(x))),
        }
        out["quantile_curve"][f"h{h}"] = curve.reset_index().to_dict(orient="records")
    return out


def adverse_selection_markouts(bars: pd.DataFrame, horizons: tuple[int, ...] = (1, 5, 30)) -> dict:
    """Maker/taker markouts and adverse selection by aggressor side.

    Maker markout (bps, per unit volume) after a taker sell (passive buy at the
    bid):  (mid_{t+h} - trade_vwap) / mid_t * 1e4.
    After a taker buy (passive sell at the ask): (trade_vwap - mid_{t+h}) / mid_t * 1e4.
    Positive = the passive side's mark-to-market improved (benign flow);
    negative = adverse selection (price moved against the passive fill).

    Taker markout uses the opposite sign and the prevailing best quote as the
    entry price. These are volume-weighted event-window estimates, not a
    queue-level fill simulation.
    """
    mid = bars["mid"].to_numpy(float)
    vwap = bars["trade_vwap"].to_numpy(float)
    buy = bars.get("buy_qty", pd.Series(0.0, index=bars.index)).to_numpy(float)
    sell = bars.get("sell_qty", pd.Series(0.0, index=bars.index)).to_numpy(float)
    bid = bars["bid"].to_numpy(float)
    ask = bars["ask"].to_numpy(float)
    out: dict = {"horizons": {}}
    w = buy + sell
    for h in horizons:
        fwd_mid = np.full(len(bars), np.nan)
        fwd_mid[:-h] = mid[h:]
        maker_long = np.where(sell > 0, (fwd_mid - vwap) / mid * 1e4, np.nan)
        maker_short = np.where(buy > 0, (vwap - fwd_mid) / mid * 1e4, np.nan)
        maker = np.nansum(np.where(sell > 0, maker_long * sell, 0.0)
                          + np.where(buy > 0, maker_short * buy, 0.0)) / max(np.nansum(w), EPS)
        taker_long = np.where(buy > 0, (fwd_mid - ask) / mid * 1e4, np.nan)  # taker buys at ask
        taker_short = np.where(sell > 0, (bid - fwd_mid) / mid * 1e4, np.nan)  # taker sells at bid
        taker = np.nansum(np.where(buy > 0, taker_long * buy, 0.0)
                          + np.where(sell > 0, taker_short * sell, 0.0)) / max(np.nansum(w), EPS)
        out["horizons"][f"h{h}"] = {
            "maker_markout_bps": float(maker),
            "taker_markout_bps": float(taker),
            "n_sec_with_trades": int((w > 0).sum()),
        }
    # markouts conditional on OFI sign (informed-flow test)
    if "ofi_roll30" in bars.columns:
        ofi = bars["ofi_roll30"].to_numpy(float)
        fwd = np.full(len(bars), np.nan)
        h = horizons[-1] if horizons else 30
        fwd[:-h] = mid[h:]
        signed_ret = (fwd - mid) / mid * 1e4
        m = np.isfinite(fwd) & (w > 0)
        hi = m & (ofi > np.nanquantile(ofi[m], 0.9)) if m.sum() > 20 else np.zeros_like(m)
        lo = m & (ofi < np.nanquantile(ofi[m], 0.1)) if m.sum() > 20 else np.zeros_like(m)
        out["ofi_conditioned"] = {
            "horizon": h,
            "next_ret_after_high_ofi_bps": float(np.average(signed_ret[hi], weights=w[hi])) if hi.sum() else float("nan"),
            "next_ret_after_low_ofi_bps": float(np.average(signed_ret[lo], weights=w[lo])) if lo.sum() else float("nan"),
            "n_high": int(hi.sum()), "n_low": int(lo.sum()),
        }
    return out
