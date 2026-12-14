# Data

## Included

`processed/` contains four one-second BTCUSDT perpetual bar files built from
Binance public archives:

| File | Rows | Window (UTC) |
| --- | ---: | --- |
| `bars_BTCUSDT_2023-11-09.parquet` | 27,615 | 00:05:00 → 07:45:14 |
| `bars_BTCUSDT_2024-01-02.parquet` | 26,355 | 00:05:00 → 07:24:14 |
| `bars_BTCUSDT_2024-02-13.parquet` | 5,924 | 00:05:00 → 01:43:43 |
| `bars_BTCUSDT_2024-03-15.parquet` | 13,647 | 00:05:00 → 03:52:26 |

These files make the dashboard and the experiment pipeline runnable without
network access. They are small enough to keep in the repository.

## Not included

`raw/` is excluded from git because the full Binance archives are several GB.
Rebuild them with:

```bash
.venv/bin/python scripts/build_dataset.py
```

The builder downloads only the ZIP prefixes it needs for `bookTicker`, plus the
full-day `aggTrades`, `bookDepth`, `metrics` and `klines_1m` files. Cache files
are reused on later runs.

## Provenance

All data come from the public Binance USD-M archive:

```text
https://data.binance.vision/data/futures/um/daily/<dataset>/BTCUSDT/
```

No API key, paid feed or private endpoint is used. Dataset metadata and quality
checks are stored in `artifacts/data/`. Synthetic data exist only inside tests
and robustness controls and are labelled as synthetic.
