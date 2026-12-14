"""Build 1-second microstructure bars from raw Binance files for one trading day."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ARTIFACT_DIR, DATA_DIR, RAW_DIR, ROOT, SYMBOL
from ..io.binance import fetch_dataset
from ..io.loaders import (load_agg_trades, load_book_depth, load_bookticker_seconds,
                          load_klines, load_metrics)
from ..micro.features import WARMUP_SEC, add_targets, compute_features
from .manifest import QUALITY_DIR, upsert_dataset


def _iso(sec: int) -> str:
    return pd.Timestamp(int(sec), unit="s", tz="UTC").isoformat()


def _default_prefix_bytes() -> int:
    return int(50 * 1024 * 1024)


def build_day(date: str, raw_dir: Path = RAW_DIR, out_dir: Path = DATA_DIR,
              symbol: str = SYMBOL, bt_prefix_bytes: int | None = None,
              register: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Process one day into a parquet of 1s bars with features and targets."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"bars_{symbol}_{date}.parquet"
    if out_path.exists() and not verbose:
        return {"date": date, "path": str(out_path), "cached": True}

    if bt_prefix_bytes is None:
        bt_prefix_bytes = _default_prefix_bytes()

    if verbose:
        print(f"[build {date}] fetching/loading raw files...", flush=True)
    bt_csv = fetch_dataset("bookTicker", date, symbol, prefix_bytes=bt_prefix_bytes, raw_dir=raw_dir)
    agg_csv = fetch_dataset("aggTrades", date, symbol, raw_dir=raw_dir)
    depth_csv = fetch_dataset("bookDepth", date, symbol, raw_dir=raw_dir)
    metrics_csv = fetch_dataset("metrics", date, symbol, raw_dir=raw_dir)
    klines_csv = None
    try:
        klines_csv = fetch_dataset("klines_1m", date, symbol, raw_dir=raw_dir)
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"[build {date}] klines unavailable: {exc}", flush=True)

    # --- quote events ---------------------------------------------------------
    if verbose:
        print(f"[build {date}] aggregating bookTicker events...", flush=True)
    quotes, n_bt_events, bt_meta = load_bookticker_seconds(bt_csv)
    if quotes.empty:
        raise RuntimeError(f"no bookTicker events parsed for {date}")
    trades, n_agg = load_agg_trades(agg_csv)
    depth, n_depth_rows = load_book_depth(depth_csv)
    metrics, n_metrics = load_metrics(metrics_csv)
    klines = load_klines(klines_csv) if klines_csv is not None else None

    start_sec = int(quotes.index.min())
    end_sec = int(quotes.index.max())
    grid = pd.DataFrame({"sec": np.arange(start_sec, end_sec + 1, dtype=np.int64)})

    # quotes: forward-fill last observed state; keep event-flow sums at 0
    q = grid.merge(quotes.reset_index(), on="sec", how="left")
    last_evt_sec = (q["last_event_ns"] // 10**9).ffill()
    q["quote_age"] = (q["sec"] - last_evt_sec).fillna(0).clip(lower=0)
    for c in ["bid", "ask", "bid_qty", "ask_qty"]:
        q[c] = q[c].ffill()
    flow_cols = ["ofi_raw", "bid_added", "bid_removed", "ask_added", "ask_removed",
                 "n_quotes", "n_crossed"]
    q[flow_cols] = q[flow_cols].fillna(0.0)
    q = q.drop(columns=["last_event_ns"])
    q["has_quote_update"] = (q["n_quotes"] > 0).astype(int)
    quote_seconds_coverage = float(q["has_quote_update"].mean())

    # trades
    q = q.merge(trades.reset_index(), on="sec", how="left")
    trade_fill = ["buy_qty", "sell_qty", "buy_notional", "sell_notional", "n_trades",
                  "trade_qty", "trade_notional", "max_trade_notional", "sum_sq_qty"]
    for c in trade_fill:
        if c not in q.columns:
            q[c] = 0.0
        q[c] = q[c].fillna(0.0)
    if "trade_low" not in q.columns:
        q["trade_low"] = np.nan
        q["trade_high"] = np.nan
        q["trade_vwap"] = np.nan

    # depth snapshots (30s) forward-filled up to the next snapshot
    depth_cols: list[str] = []
    if depth is not None and not depth.empty:
        d = depth.reset_index().rename(columns={"sec": "snap_sec"})
        q = q.merge(d, left_on="sec", right_on="snap_sec", how="left")
        depth_cols = [c for c in depth.columns]
        last_snap = q["snap_sec"].where(q["snap_sec"].notna()).ffill()
        q["depth_age"] = (q["sec"] - last_snap).fillna(-1).clip(lower=0)
        q[depth_cols] = q[depth_cols].ffill()
        q["has_depth_snapshot"] = (q["snap_sec"].notna() & (q["depth_age"] == 0)).astype(int)
        q = q.drop(columns=["snap_sec"])
    else:
        q["depth_age"] = -1.0
        q["has_depth_snapshot"] = 0

    # metrics (5-minute open interest etc.)
    if metrics is not None and not metrics.empty:
        m = metrics.reset_index()
        q = q.merge(m, on="sec", how="left")
        mcols = [c for c in metrics.columns]
        q[mcols] = q[mcols].ffill()
    else:
        for c in ["oi_value", "oi_qty", "taker_ls_ratio", "top_trader_ls_ratio"]:
            q[c] = np.nan

    q = q.sort_values("sec").reset_index(drop=True)

    # --- features & targets (strictly within-day) -----------------------------
    if verbose:
        print(f"[build {date}] computing features for {len(q)} seconds...", flush=True)
    q = compute_features(q)
    q = add_targets(q)
    q = q.iloc[WARMUP_SEC:].reset_index(drop=True)
    q = q.dropna(subset=["bid", "ask", "mid"]).reset_index(drop=True)
    q["datetime"] = pd.to_datetime(q["sec"], unit="s", utc=True)

    # reorder: identifiers, raw state, features, targets
    first = ["sec", "datetime", "bid", "ask", "mid", "bid_qty", "ask_qty", "spread",
             "rel_spread_bps", "microprice", "quote_age", "trade_vwap"]
    rest = [c for c in q.columns if c not in first]
    q = q[first + rest]
    q.to_parquet(out_path, index=False)

    # --- quality report -------------------------------------------------------
    bars_span = max(int(q["sec"].max() - q["sec"].min()) + 1, 1)
    kline_check: dict[str, Any] = {"available": False}
    if klines is not None and len(klines) > 0:
        try:
            minute = (q["sec"] // 60) * 60
            last_mid = q.groupby(minute)["mid"].last()
            k = klines.copy()
            k["minute"] = (k["sec"] // 60) * 60
            k = k.groupby("minute")["close"].last()
            j = pd.concat([last_mid.rename("mid"), k.rename("kclose")], axis=1).dropna()
            if len(j) > 5:
                kline_check = {
                    "available": True,
                    "merged_minutes": int(len(j)),
                    "corr_mid_vs_close": float(np.corrcoef(j["mid"], j["kclose"])[0, 1]),
                    "mean_abs_diff_bps": float(np.mean(np.abs(j["mid"] - j["kclose"]) / j["kclose"]) * 1e4),
                }
        except Exception as exc:  # noqa: BLE001
            kline_check = {"available": False, "error": str(exc)}

    quality: dict[str, Any] = {
        "date": date,
        "symbol": symbol,
        "source": "Binance USD-M Futures public data (data.binance.vision)",
        "bookTicker_prefix_bytes": int(bt_prefix_bytes),
        "raw_csv_bytes": {
            "bookTicker": Path(bt_csv).stat().st_size,
            "aggTrades": Path(agg_csv).stat().st_size,
            "bookDepth": Path(depth_csv).stat().st_size,
            "metrics": Path(metrics_csv).stat().st_size,
        },
        "events": {"bookTicker_updates_used": int(n_bt_events),
                   "bookTicker_discarded_events": int(bt_meta.get("discarded_events", 0)),
                   "bookTicker_archive_segments": bt_meta.get("n_segments", 1),
                   "aggTrades": int(n_agg),
                   "bookDepth_rows": int(n_depth_rows), "metrics_rows": int(n_metrics)},
        "bookTicker_archive_note": (
            "Archive rows were sorted by (transaction_time, update_id), de-duplicated and split at gaps > 120s; "
            "the longest contiguous segment was used. Disjoint end-of-day fragments present in some prefix "
            "archives were excluded to keep targets and rolling windows strictly intraday."),
        "bars_rows": int(len(q)),
        "window_start": _iso(int(q["sec"].min())),
        "window_end": _iso(int(q["sec"].max())),
        "window_hours": round(bars_span / 3600.0, 2),
        "quote_seconds_coverage": quote_seconds_coverage,
        "mean_updates_per_second": float(quotes["n_quotes"].mean()),
        "max_quote_age_sec": float(q["quote_age"].max()),
        "stale_quote_frac_gt5s": float((q["quote_age"] > 5).mean()),
        "crossed_events": int(quotes["n_crossed"].sum()),
        "zero_spread_frac": float((q["spread"] <= 0).mean()),
        "mean_spread_bps": float(q["rel_spread_bps"].mean()),
        "median_spread_bps": float(q["rel_spread_bps"].median()),
        "p99_spread_bps": float(q["rel_spread_bps"].quantile(0.99)),
        "trade_second_coverage": float((q["n_trades"] > 0).mean()),
        "trades_per_second_mean": float(q["n_trades"].mean()),
        "volume_btc": float(q["trade_qty"].sum()),
        "notional_usd": float(q["trade_notional"].sum()),
        "buy_volume_frac": float(q["buy_qty"].sum() / max(q["trade_qty"].sum(), 1e-12)),
        "depth_snapshot_seconds": int((q["has_depth_snapshot"] == 1).sum()) if "has_depth_snapshot" in q else 0,
        "depth_band_coverage": float((q.get("bid_notional_1", pd.Series(0.0, index=q.index)).fillna(0) > 0).mean()),
        "depth_max_age_sec": float(q["depth_age"].max()) if "depth_age" in q else None,
        "kline_cross_check": kline_check,
        "warmup_seconds_dropped": WARMUP_SEC,
        "feature_nan_frac": {c: float(q[c].isna().mean()) for c in
                             ["ofi_norm", "micro_dev_bps", "depth_imb_1", "tfi"]
                             if c in q.columns},
        "mid_min": float(q["mid"].min()), "mid_max": float(q["mid"].max()),
        "built_at": pd.Timestamp.now(tz="UTC").strftime("%Y"),
        "build_seconds": round(time.time() - t0, 1),
    }
    qpath = QUALITY_DIR / f"quality_{date}.json"
    qpath.write_text(json.dumps(quality, indent=2))

    entry = {
        "id": f"binance_{symbol}_{date}",
        "label": f"BTCUSDT perp · {date}",
        "source": "Binance USD-M public (data.binance.vision)",
        "exchange": "Binance", "symbol": symbol, "date": date,
        "start": quality["window_start"], "end": quality["window_end"],
        "rows": int(len(q)), "path": str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
        "synthetic": False, "kind": "bars", "quality_file": str(qpath.name),
        "description": (f"Real BTCUSDT USDT-M perpetual futures: bookTicker top-of-book events, "
                        f"aggTrades, 30s bookDepth snapshots, 5m metrics, 1m klines (first hours of {date} UTC)."),
    }
    if register:
        upsert_dataset(entry)
    if verbose:
        print(f"[build {date}] saved {len(q)} bars -> {out_path} ({time.time()-t0:.1f}s)", flush=True)
    return {"date": date, "path": str(out_path), "entry": entry, "quality": quality}


def build_many(dates: list[str], verbose: bool = True, **kwargs) -> list[dict[str, Any]]:
    return [build_day(d, verbose=verbose, **kwargs) for d in dates]
