#!/usr/bin/env python3
"""Download the Binance BTCUSDT perpetual research sample.

Runs safely in the background / repeatedly (resumable, skips completed files).

Usage:
    python scripts/fetch_data.py [--dates 2024-01-02,2024-02-13,...] [--bt-mb 50]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlab.config import RAW_DIR, load_config  # noqa: E402
from mlab.io.binance import fetch_dataset, remote_size  # noqa: E402

DEFAULT_DATES = ["2023-11-09", "2024-01-02", "2024-02-13", "2024-03-15"]
# 2024-01-02 bookTicker prefix already fetched (63.6 MB ~ 7.4 hours); others 50 MB (~5.8 hours)
DEFAULT_PREFIX_MB = {"2024-01-02": 63.6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default=",".join(DEFAULT_DATES))
    ap.add_argument("--bt-mb", type=float, default=50.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    dates = [d.strip() for d in args.dates.split(",") if d.strip()]

    # 1) small complete datasets first
    for date in dates:
        for ds in ["metrics", "bookDepth", "klines_1m", "aggTrades"]:
            try:
                t0 = time.time()
                p = fetch_dataset(ds, date)
                print(f"[ok] {ds:10s} {date} -> {p.name} ({p.stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s)", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[ERR] {ds} {date}: {exc}", flush=True)

    # 2) large bookTicker archives as prefix downloads
    for date in dates:
        mb = DEFAULT_PREFIX_MB.get(date, args.bt_mb)
        try:
            t0 = time.time()
            p = fetch_dataset("bookTicker", date, prefix_bytes=int(mb * 1024 * 1024))
            print(f"[ok] bookTicker {date} -> {p.name} ({p.stat().st_size/1e6:.1f} MB csv, {time.time()-t0:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERR] bookTicker {date}: {exc}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
