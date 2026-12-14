# Architecture

MICROSTRUCTURE LAB is a local Python package plus a Streamlit dashboard. There
is no server, database, cloud job or API key. The dashboard reads artifacts that
were produced on the same machine by the experiment suite.

## 1. Data flow

```
Binance public archives (data.binance.vision)
        │
        ▼
mlab/io/binance.py       resumable downloads, ZIP-prefix extraction
mlab/io/loaders.py       bookTicker → 1s quotes + OFI; aggTrades → 1s flow;
                         bookDepth → banded depth; klines/metrics as-of joins
        │
        ▼
mlab/data/build.py       1s bars, features, targets, quality JSON,
                         dataset manifest (artifacts/data/)
        │
        ▼
mlab/experiments/core.py        pooled loading, main grid, regimes,
                                persistence, walk-forward, sensitivity
mlab/experiments/controls.py    negative controls, synthetic power,
                                adversarial validation, Hawkes
mlab/experiments/runner.py      orchestration, execution analysis,
                                DSR/PBO, verdict, artifact persistence
        │
        ├── artifacts/experiments/run_<id>.json  (complete run document)
        ├── artifacts/experiments/latest.json    (same, canonical)
        ├── artifacts/experiments/preds_long_latest.parquet
        ├── artifacts/experiments/test_primary_latest.parquet
        ├── artifacts/figures/*.png
        ▼
mlab/reporting/report.py    Markdown + PDF from the run document only
        │
        ▼
app/dashboard.py            seven-section local Streamlit UI
```

## 2. Package map

| Module | Responsibility |
| --- | --- |
| `mlab/config.py` | paths, `LabConfig`, `ExecutionConfig`, `FeeConfig`, YAML loading |
| `mlab/io/binance.py` | dataset URLs, resumable download, ZIP-prefix extraction, listing |
| `mlab/io/loaders.py` | timestamp units, bookTicker 1s aggregation + OFI, aggTrades, bookDepth, klines/metrics |
| `mlab/data/build.py` | one-day pipeline, quality checks, manifest registration |
| `mlab/data/manifest.py` | dataset registry (real vs synthetic, path, window, provenance) |
| `mlab/micro/orderbook.py` | mid/spread/microprice/imbalance, OFI event deltas, `L2OrderBook` (snapshot, diff, gap detection, VWAP) |
| `mlab/micro/features.py` | feature definitions, nested sets, targets, warm-up |
| `mlab/validation/splits.py` | purged chronological, walk-forward, leave-one-period-out, leakage assertions |
| `mlab/validation/metrics.py` | Spearman/Pearson IC, direction accuracy, OOS R², long–short spread, block bootstrap, Sharpe, DSR, PBO |
| `mlab/models/registry.py` | OLS/Ridge/Lasso/Logistic/HGB regression/classification, validation tuning |
| `mlab/models/hawkes.py` | event-time and discrete-time Hawkes MLE, simulation, intensity |
| `mlab/execution/costs.py` | participation, square-root impact, funding, impact calibration, markouts |
| `mlab/execution/simulator.py` | non-overlapping taker round-trips, maker-entry variant, cost sensitivity, drift and random-sign controls |
| `mlab/experiments/core.py` | experiment grids, regime splits, persistence, walk-forward, sensitivity |
| `mlab/experiments/controls.py` | placebo/permutation controls, synthetic null/power, adversarial validation, Hawkes extension |
| `mlab/experiments/runner.py` | full suite, selection, DSR/PBO, verdict, artifacts |
| `mlab/reporting/figures.py` | ten static figures from the run document/parquet |
| `mlab/reporting/report.py` | Markdown and ReportLab PDF report |
| `mlab/synthetic.py` | labelled synthetic bar DGP for tests and negative/positive controls |
| `mlab/utils.py` | JSON-safe serialisation, timestamps, save helpers |
| `app/dashboard.py` | local Streamlit dashboard (seven sections + actions) |

## 3. Artifact schema (important fields)

`artifacts/experiments/latest.json`:

| Key | Contents |
| --- | --- |
| `run_id`, `created_at`, `config` | run identity and effective config |
| `panel` | pooled row count, datasets, periods, start/end |
| `main` | full configuration grid, per-config val/test metrics, CIs, q-values, best model, `primary_test` artifact path |
| `regimes` | IC by volatility, spread, depth, period |
| `persistence` | within-day and cross-period IC summaries |
| `walk_forward` | per-fold metrics and summary |
| `sensitivity` | IC vs horizon, OFI window; impact/fee/latency grids |
| `execution` | headline taker, maker variant, cost sensitivity, drift benchmarks, random-sign control, DSR, PBO, impact calibration, adverse selection, config matrix |
| `robustness` | protocol, permuted target, shuffled features, placebo, synthetic null/alternative, adversarial validation |
| `hawkes` | discrete-time fit, out-of-sample intensity evaluation, sample series |
| `summary`, `verdict` | headline metrics, BH counts, economic conclusion |
| `artifacts` | paths to parquet files |

`test_primary_latest.parquet` contains the untouched test rows, the target `y`
and one prediction column per configuration (`pred__<features>__<model>`), so
any result can be recomputed or audited.

`preds_long_latest.parquet` contains long-format predictions for all
configurations.

`artifacts/tests/test_summary.json` contains the pytest totals, per-test
outcomes and a raw output tail. The dashboard reads it for the visible test
banner.

## 4. Dashboard sections

1. **Overview** — headline metrics, verdict, sample composition, integrity table,
   artifact status, test banner.
2. **Market Microstructure** — mid/spread, OFI, queue imbalance, microprice
   deviation, banded depth, formulas and quality JSON for a chosen dataset.
3. **Research Experiments** — full grid heatmap, per-config table with CIs,
   BH q-values, persistence, walk-forward, horizon/OFI-window sensitivity.
4. **Model Analysis** — selected model, feature information, prediction vs
   realised, decile calibration, incremental feature blocks, regime dependence.
5. **Execution Analysis** — cost bridge, implementation gap, fee/latency
   sensitivity, drift benchmarks, random-sign control, DSR/PBO, equity curve,
   configuration matrix, adverse-selection and impact calibration.
6. **Robustness Laboratory** — negative-control distributions, synthetic
   null/power, adversarial validation, Hawkes extension, automated tests.
7. **Research Reports** — Markdown preview, PDF/Markdown download, figure
   gallery, regenerate button.

Sidebar actions: choose a completed run, run pytest, run a quick or selected
research suite, build a Binance day, or import local bars. Long actions show a
live status panel and write the same artifacts as the CLI.

## 5. Reproducibility

* All randomness is seeded (`rng_seed = 20240102`; bootstrap/controls use fixed
  seeds recorded in the artifact).
* The effective configuration is stored in every run document; `configs/default.yaml`
  is the human-editable overlay.
* Processed parquet files and the manifest make the experiments independent of
  network availability once data are built.
* `scripts/run_tests.py` and the dashboard show the offline test summary.
* The report generator reads only the run document, figures and parquet paths;
  no number is typed by hand.

## 6. Extending the platform

* **New feature** — add it to `FEATURE_DESCRIPTIONS` and to the appropriate
  `FEATURE_SETS` list in `mlab/micro/features.py`; add a test asserting the
  formula and no look-ahead.
* **New estimator** — add a branch in `mlab/models/registry.py`, list it in
  `MODEL_NAMES`, and the grid/report/dashboard pick it up automatically.
* **New cost model** — implement it in `mlab/execution/costs.py` and expose the
  fields in `simulate_taker`; keep `net = gross − fees − impact − extra −
  funding` auditable.
* **New dataset** — call `build_day` (Binance) or `import_uploaded` in the
  dashboard (local CSV/parquet) and register it in the manifest. Synthetic data
  must be flagged so real-data runs exclude it.
* **New validation scheme** — add it to `mlab/validation/splits.py` and assert
  no leakage in `tests/test_validation.py`.
