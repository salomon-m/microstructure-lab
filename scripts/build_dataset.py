#!/usr/bin/env python3
"""Build processed one-second bar datasets from Binance public archives.

The raw files are downloaded on demand into data/raw/ and cached.  A bookTicker
prefix download is used because the full daily file is large; the prefix yields
a contiguous window of the first hours of the UTC day.

Usage:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --dates 2024-03-15 --prefix-mb 80 --force
    python scripts/build_dataset.py --list
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlab.config import DATA_DIR, ensure_dirs  # noqa: E402
from mlab.data.build import build_day  # noqa: E402

DEFAULT_DATES = ["2023-11-09", "2024-01-02", "2024-02-13", "2024-03-15"]
# bookTicker archives are only published through 2024-03-30.  2024-01-02 was
# fetched with a slightly larger prefix because its archive interleaves a short
# late-evening segment after the morning window.
DEFAULT_PREFIX_MB = {"2024-01-02": 63.6}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dates", default=",".join(DEFAULT_DATES),
                    help="comma-separated UTC dates (YYYY-MM-DD)")
    ap.add_argument("--prefix-mb", type=float, default=None,
                    help="bookTicker ZIP prefix in MB for every date (default: per-date)")
    ap.add_argument("--force", action="store_true", help="rebuild even if parquet exists")
    ap.add_argument("--list", action="store_true", help="list processed parquet files and exit")
    args = ap.parse_args()

    ensure_dirs()
    if args.list:
        files = sorted(DATA_DIR.glob("bars_*.parquet"))
        for p in files:
            print(f"{p.name:45s} {p.stat().st_size / 1e6:8.1f} MB")
        if not files:
            print("No processed datasets yet.")
        return 0

    dates = [d.strip() for d in args.dates.split(",") if d.strip()]
    failures = 0
    for date in dates:
        out = DATA_DIR / f"bars_BTCUSDT_{date}.parquet"
        if out.exists() and not args.force:
            print(f"[skip] {date}: {out.name} already exists (use --force to rebuild)")
            continue
        mb = args.prefix_mb if args.prefix_mb is not None else DEFAULT_PREFIX_MB.get(date, 50.0)
        print(f"[build] {date}: bookTicker prefix {mb:.1f} MB", flush=True)
        t0 = time.time()
        try:
            result = build_day(date, bt_prefix_bytes=int(mb * 1024 * 1024), verbose=True)
            q = result.get("quality", {})
            print(f"[ok] {date}: {q.get('bars_rows', '?')} bars, "
                  f"{q.get('window_start', '?')} -> {q.get('window_end', '?')}, "
                  f"{time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[ERR] {date}: {type(exc).__name__}: {exc}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
