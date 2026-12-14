# Data: sources, windows, quality and limitations

## 1. Source

All market data come from **Binance public historical archives**:

```
https://data.binance.vision/data/futures/um/daily/<dataset>/BTCUSDT/
```

| Dataset | Files used | Content |
| --- | --- | --- |
| `bookTicker` | `BTCUSDT-bookTicker-YYYY-MM-DD.zip` (byte-prefix) | top-of-book bid/ask price and size updates (`update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time`, ms timestamps) |
| `aggTrades` | full-day CSV/ZIP | every aggregated trade with `is_buyer_maker` |
| `bookDepth` | full-day CSV/ZIP | 30-second snapshots of resting notional in ±1 %…±5 % bands |
| `metrics` | full-day CSV/ZIP | 5-minute open-interest / long-short / taker-volume metrics |
| `klines_1m` | full-day ZIP | 1-minute OHLCV, used only as an independent price cross-check |

No API key, paid feed, cloud service or private endpoint is used. The raw files
are cached under `data/raw/`. Processed one-second bars are written to
`data/processed/` and registered in `artifacts/data/datasets.json`.

## 2. Why four windows and not one full day

Binance's daily `bookTicker` archives are large (tens to hundreds of MB per
day), and for the sample period they are only published through **2024-03-30**.
Fetching the complete top-of-book stream for many days would be heavy for a
local machine. Instead the platform downloads a **byte prefix** of the daily
ZIP, inflates the available portion, and works with the first contiguous hours
of the day. This is a deliberate, documented trade-off:

* four windows across different volatility regimes (Nov 2023, Jan 2024,
  Feb 2024, Mar 2024);
* about **73,541 one-second bars** after warm-up;
* each window is a few hours long, not a full session, and windows are not
  adjacent. Intraday seasonality and overnight effects are therefore not
  represented.

The prefix size is configurable (`--prefix-mb`, default 50 MB; 63.6 MB for
2024-01-02). Increasing it extends the window at the cost of download size.

### Archive segment quirk

`bookTicker` archives in this period are not always one contiguous morning
stream. The loader sorts events, drops duplicates, splits the stream wherever
the time gap exceeds 120 seconds, keeps the **longest contiguous segment**, and
records the number of discarded fragments/events in the quality JSON. Fragments
are never treated as separate independent samples.

Examples:

* `2024-01-02`: 2 segments — the morning window plus a small late-evening
  fragment (180,806 events discarded).
* `2024-02-13`: 2 segments of roughly equal event count (3,030,028 events
  discarded); the kept segment covers only 1.65 hours, so this day has the
  smallest weight in pooled statistics.
* `2023-11-09` and `2024-03-15`: single contiguous segments.

## 3. Sample actually used

| Date (UTC) | Bars | Window | Hours | Quote coverage | Mean spread (bps) | Median spread (bps) | p99 spread (bps) | Updates/s | Trades | Volume (BTC) | Notional (USD) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023-11-09 | 27,615 | 00:05:00 → 07:45:14 | 7.67 | 0.99996 | 0.0310 | 0.0274 | 0.0281 | 158.7 | 2,647,443 | 185,741 | 6.76 bn |
| 2024-01-02 | 26,355 | 00:05:00 → 07:24:14 | 7.32 | 1.00000 | 0.0233 | 0.0221 | 0.0225 | 216.2 | 1,677,641 | 155,806 | 7.02 bn |
| 2024-02-13 | 5,924 | 00:05:00 → 01:43:43 | 1.65 | 1.00000 | 0.0202 | 0.0200 | 0.0200 | 486.8 | 1,471,393 | 19,134 | 0.96 bn |
| 2024-03-15 | 13,647 | 00:05:00 → 03:52:26 | 3.79 | 0.99993 | 0.0476 | 0.0140 | 0.9070 | 332.7 | 4,265,593 | 175,344 | 12.16 bn |
| **Pooled** | **73,541** | | | | | | | | **10.06 M** | | |

Columns are the actual numbers stored in `artifacts/data/quality_*.json`.
`mean_updates_per_second` counts `bookTicker` events per second; note that a
single depth change can produce several update rows and the archive includes
bursts, so this is not the same as a REST polling rate.

Other quality checks (all four days):

* **Zero crossed quotes** after cleaning; `zero_spread_frac = 0`;
  `stale_quote_frac_gt5s = 0`.
* **Trade-second coverage** 99.5 %–99.8 % (seconds with at least one aggTrade).
* **Warm-up** of 300 seconds removed per day.
* **Feature NaNs** after warm-up: 0 % for `ofi_norm`, `micro_dev_bps`,
  `depth_imb_1`, `tfi`.
* **bookDepth**: ~2880 raw snapshot rows per day across all bands; within the
  kept bar window there are 198–921 distinct snapshot seconds, max forward-fill
  age 37–40 s, band coverage 100 %.
* **Independent kline cross-check** (1-minute mid vs 1-minute close):

  | Date | Merge minutes | corr(mid, close) | Mean abs diff (bps) |
  | --- | ---: | ---: | ---: |
  | 2023-11-09 | 461 | 0.999998 | 0.030 |
  | 2024-01-02 | 440 | 0.999967 | 0.034 |
  | 2024-02-13 | 99 | 0.999872 | 0.036 |
  | 2024-03-15 | 228 | 0.999999 | 0.048 |

  The small mean absolute difference is consistent with comparing a last-trade
  close to a bid–ask mid at the same minute boundary.

## 4. Rebuilding the datasets

```bash
.venv/bin/python scripts/build_dataset.py                 # all four days (skips existing)
.venv/bin/python scripts/build_dataset.py --dates 2024-03-15 --prefix-mb 80 --force
.venv/bin/python scripts/build_dataset.py --list
```

`scripts/fetch_data.py` performs only the raw downloads (resumable). The
dashboard can also build a day or import a local CSV/parquet (columns: `sec`
or `datetime`, `bid`, `ask`; missing microstructure fields are filled with
neutral defaults and the import is flagged if synthetic). Uploaded synthetic
files are excluded from real-data runs.

## 5. Data limitations (explicit)

1. **Top-of-book only.** `bookTicker` has best bid/ask and sizes. Queue
   dynamics beyond the touch, hidden liquidity and individual cancellations are
   not observable. `cancel_imbalance` and `replenish_ratio` are proxies derived
   from size changes at the touch.
2. **Banded depth is coarse.** `bookDepth` is a 30-second aggregated snapshot
   (±1 %…±5 % bands), not a full L2 diff event stream. Depth features are
   forward-filled between snapshots and therefore change slowly. A proper L2
   reconstruction module (`L2OrderBook`) is included and tested, but the public
   sample does not contain raw L2 diffs to feed it.
3. **Short, non-adjacent windows.** Four windows of 1.65–7.67 hours, all in the
   early UTC morning. Results may not generalise to other times of day, later
   market regimes, or other instruments.
4. **Regime shift.** The sample spans BTC prices from roughly $35k to $70k.
   Adversarial validation can distinguish train from test rows almost
   perfectly, largely because absolute depth/liquidity levels changed. Rank IC
   and normalised features reduce but do not eliminate this issue.
5. **Latency and fill uncertainty.** The simulation assumes a 1-second bar
   close-to-execution delay and full fills at the quoted touch plus a
   square-root impact charge. Real latency, partial fills, queue position and
   exchange outages are not modelled.
6. **Funding and borrow.** Funding is a flat 1 bp/8 h pro-rata charge; actual
   funding is path-dependent and can spike. No margin, liquidation or borrow
   constraints are modelled.
7. **No live execution.** Every trading number is a hypothetical simulation
   after an explicit cost model. None of it is an actual track record.
