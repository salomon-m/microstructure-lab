# MICROSTRUCTURE LAB

**A local quantitative research platform for limit-order-book microstructure, order flow and short-horizon alpha on Binance BTCUSDT perpetual futures.**

![Python](https://img.shields.io/badge/python-3.11%2B-6ea8fe)
![Tests](https://img.shields.io/badge/tests-53%20passed-5ec4a2)
![Data](https://img.shields.io/badge/data-Binance%20public-f4a261)
![License](https://img.shields.io/badge/license-MIT-b28dff)

![MICROSTRUCTURE LAB dashboard — Market Microstructure view](docs/assets/dashboard_microstructure.png)

> **Project in one paragraph.** I built an end-to-end research stack that turns raw
> Binance top-of-book and trade archives into one-second microstructure features,
> tests whether order flow predicts future mid-price moves, and then asks the harder
> question: does that predictability survive realistic execution costs? The answer
> in this sample is **yes statistically, no economically** — a deliberately honest
> result that separates forecasting skill from tradable alpha.

**Start here:** [PDF research report](reports/research_report.pdf) ·
[methodology](docs/METHODOLOGY.md) · [full results](docs/RESULTS.md) ·
[dashboard source](app/dashboard.py) · [test coverage](docs/TESTING.md).

---

## Project brief

I built **MICROSTRUCTURE LAB** as an independent quantitative research project to
answer a specific market-microstructure question with the rigor of a research desk,
rather than stopping at a single backtest Sharpe ratio.

**The question.** Does order flow and top-of-book liquidity pressure in the
BTCUSDT perpetual futures market predict the next few seconds of mid-price
movement — and if it does, can that predictability be monetised after realistic
execution costs?

**My hypotheses.**

| # | Hypothesis | Result in this sample |
| --- | --- | --- |
| **H1** | **Order-flow imbalance (OFI) at the touch predicts short-horizon mid-price returns.** | Supported at very short horizons: OFI-only Ridge test IC **+0.078** (p = 0.002); the best model reaches **+0.104** at 5 s. |
| **H2** | **Microprice and queue imbalance add information beyond price history.** | Supported: the selected `micro` model beats the return/volatility baseline; baseline test IC is **−0.107**. |
| **H3** | **The predictive edge decays quickly with horizon.** | Supported: IC falls from about **+0.166** at 1 s to **+0.078** at 5 s and is insignificant beyond roughly 15 s. |
| **H4** | **A naive taker strategy will not survive fees, latency and impact.** | Supported: simulated net PnL is **−12.19 bps per trade**, with DSR ≈ 0 and PBO 51.4 %. |

**Where I built it.** I built the entire platform locally on my Mac in Python
(3.13), using only public Binance historical archives. There is no cloud service,
external database, paid data feed or private API key.

**How I built it.** I designed the project as a modular research pipeline: a data
layer that downloads and cleans Binance archives into one-second bars; a
microstructure layer that computes OFI, microprice, spread, queue imbalance, depth
and trade-flow features; a validation layer with purged chronological splits,
walk-forward folds, block-bootstrap confidence intervals, Benjamini–Hochberg
correction, DSR and PBO; an execution layer with explicit latency, fees, spread,
square-root impact and funding; a robustness layer with negative controls,
adversarial validation and a Hawkes trade-arrival model; and finally a seven-section
Streamlit dashboard and automated PDF report generated directly from the experiment
artifacts. I wrote an offline pytest suite to protect the leakage, accounting and
data-parsing invariants.

**What it is for.** It is a portfolio-grade demonstration of quantitative research
engineering: hypothesis-driven microstructure research, rigorous out-of-sample
testing, realistic cost modelling, negative-result discipline, and a product that
lets a reviewer inspect every number interactively.

---

## Why the signal works — and why the strategy does not

At the top of the order book, bid/ask price moves and size changes reveal net
buying or selling pressure. The Cont–Kukanov–Stoikov order-flow imbalance turns
that event stream into a signed measure: a bid improvement or size increase at an
unchanged bid is positive, an ask improvement is negative. When buy-side pressure
builds, market makers and takers update quotes upward over the next few seconds,
which is why OFI has genuine short-horizon predictive power for the mid-price.

That is also why the predictive edge is small and fast-decaying. A signal computed
at the end of second `t` cannot be executed until at least `t + 1`; by then, much
of the 1–5 second reversion has already happened, and crossing the spread plus
paying 5 bps per side costs roughly 10 bps per round-trip. The simulation therefore
finds a real statistical signal and a negative trading result at the same time.
The platform deliberately separates **prediction** (rank IC on the untouched test
block) from **trading** (net PnL after explicit costs) so the two cannot be
confused.

---

## Why this project exists

Most “alpha” projects stop at a backtest Sharpe ratio. This one is built around the
questions a market-microstructure researcher or quant interviewer will actually ask:

- Is the signal measured **without look-ahead leakage**?
- Does it survive **purged chronological splits**, walk-forward validation and
  multiple-testing correction?
- Is the effect **stable across volatility regimes, trading days and horizons**?
- Does it remain after **fees, quoted spread, latency, market impact and funding**?
- Would a **negative control** have produced the same result by chance?
- Is the result robust to **data quirks** (archive gaps, timestamp ties, top-of-book-only data)?

The platform is designed so a reviewer can inspect every number, rerun every
experiment and see the negative evidence as clearly as the positive evidence.

---

## What is inside

| Layer | What it does |
| --- | --- |
| **Data ingestion** | Resumable downloads from `data.binance.vision`; ZIP-prefix extraction for large `bookTicker` archives; archive-segment detection; one-second bar construction; quality reports |
| **Microstructure** | Mid-price, quoted spread, microprice, queue imbalance, Cont–Kukanov–Stoikov order-flow imbalance, banded depth, trade flow, cancellation/replenishment proxies |
| **Research design** | Pooled purged chronological split, five-fold walk-forward, cross-period persistence, regime splits, horizon and OFI-window sensitivity |
| **Models** | OLS, Ridge, Lasso, Logistic, HistGradientBoosting regression and classification; hyper-parameters selected on validation only |
| **Uncertainty & selection risk** | Circular block bootstrap, Benjamini–Hochberg q-values, Deflated Sharpe Ratio, Probability of Backtest Overfitting (CSCV) |
| **Execution** | 1-second latency, taker/maker fees, quoted spread, square-root impact, funding, implementation shortfall, markouts, cost sensitivity, drift benchmarks |
| **Robustness** | Permuted targets, shuffled features, placebo features, synthetic null and power tests, adversarial validation, Hawkes trade-arrival model |
| **Product** | Seven-section Streamlit dashboard, Markdown/PDF report, pytest suite with a visible test summary |
| **Reproducibility** | Seeds, effective config stored in every run, processed sample included, all figures generated from the same artifacts |

---

## Key results from the included run

**Sample:** four Binance BTCUSDT perpetual windows — 2023-11-09, 2024-01-02,
2024-02-13 and 2024-03-15 — totalling **73,541 one-second bars** after warm-up.

### Prediction: statistically real

| Metric | Result |
| --- | ---: |
| Validation-selected model | `micro · Lasso · 5 s` |
| **Test IC (untouched block)** | **+0.1039** |
| 95 % block-bootstrap CI | +0.0772 to +0.1310 |
| Bootstrap p-value | 0.002 |
| OFI-only Ridge test IC | +0.0783 |
| Baseline return/volatility test IC | −0.1071 |
| Configurations with BH q < 0.05 | 67 / 120 |
| Walk-forward, `trades · Ridge` | 5 / 5 positive folds |

The signal is concentrated at very short horizons: IC decays from about **+0.166**
at 1 s to **+0.078** at 5 s and becomes statistically indistinguishable from zero
beyond roughly 15 s.

### Execution: the edge does not survive costs

Headline simulation: taker both sides, 5 bps/side, 1 s latency, $100k order,
full quoted spread, square-root impact coefficient 0.5.

| Metric | Result |
| --- | ---: |
| Trades | 2,939 |
| Gross PnL / trade | −0.043 bps |
| Fees (both sides) | 10.000 bps |
| Impact | 2.144 bps |
| **Net PnL / trade** | **−12.186 bps** |
| Per-trade Sharpe | −1.84 |
| Break-even taker fee | none (gross ≤ 0) |
| Deflated Sharpe Ratio | ≈ 0 |
| PBO | 51.4 % |
| Random-sign control p-value | 0.693 |
| Always-long / always-short net | −12.25 / −11.98 bps |

**Interpretation:** the one-second implementation delay and the 10 bps round-trip
taker fee consume the entire short-horizon edge. A naive taker implementation loses
money, and constant-side benchmarks lose almost the same amount. This is the central
finding, not a footnote.

### Robustness

| Check | Result |
| --- | --- |
| Permuted training target | mean IC +0.0029, p = 0.161 |
| Row-shuffled features | mean IC −0.0002, p = 0.048 |
| Placebo random feature | IC +0.0779 |
| Synthetic null (α = 0) | mean IC −0.0025 |
| Synthetic alternative | mean IC +0.4695, 100 % positive (power) |
| Adversarial validation AUC | 0.9998 — strong regime shift |
| Hawkes branching ratio | 0.839 (< 1, stationary) |
| Hawkes half-life | 2.26 s |

The adversarial AUC is an important negative result: absolute liquidity and depth
levels differ strongly across windows, so persistence claims are limited even though
normalised OFI remains informative in every period.

Full results: [`docs/RESULTS.md`](docs/RESULTS.md).  
Methodology: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).  
Data details: [`docs/DATA.md`](docs/DATA.md).  
Test coverage: [`docs/TESTING.md`](docs/TESTING.md).

---

## Dashboard

Seven sections, all reading the same local artifacts:

1. **Overview** — headline metrics, verdict, sample, data integrity.
2. **Market Microstructure** — prices, spread, OFI, queue imbalance, microprice,
   banded depth, formulas and quality checks.
3. **Research Experiments** — full grid heatmap, confidence intervals, BH q-values,
   persistence, walk-forward, sensitivity.
4. **Model Analysis** — selected model, feature importance, prediction diagnostics,
   incremental feature blocks, regime dependence.
5. **Execution Analysis** — cost bridge, implementation shortfall, fee/latency/impact
   sensitivity, drift benchmarks, random-sign control, DSR/PBO, equity curve.
6. **Robustness Laboratory** — negative controls, synthetic power, distribution
   shift, Hawkes arrivals, automated tests.
7. **Research Reports** — Markdown/PDF preview and download, figure gallery.

More screenshots: [`docs/screenshots.md`](docs/screenshots.md).

---

## Quick start

The repository includes a processed four-window sample and the latest experiment
artifacts, so the dashboard opens immediately without downloading market data.

```bash
# from the repository root
./run.sh            # macOS / Linux
run.bat             # Windows
```

`run.sh` creates `.venv` and installs `requirements.txt` on first use, runs the
offline tests if no test summary exists, and starts Streamlit at
<http://127.0.0.1:8501>. Use `MLAB_PORT=8600 ./run.sh` to change the port.

Manual launch:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

### Rebuild the research from raw public data

```bash
.venv/bin/python scripts/build_dataset.py      # fetch + build the four windows
.venv/bin/python scripts/run_pipeline.py       # full 120-config suite + report
.venv/bin/python scripts/run_tests.py          # pytest + machine-readable summary
```

A faster run:

```bash
.venv/bin/python scripts/run_pipeline.py --quick
```

Raw archives are cached under `data/raw/` (excluded from git because they are
large). Processed one-second bars live in `data/processed/`.

---

## Repository map

```text
microstructure_lab/
├── run.sh / run.bat              one-command local launcher
├── requirements.txt
├── configs/default.yaml          research + execution configuration
├── mlab/                         Python package
│   ├── io/                       Binance archives, loaders, segment handling
│   ├── data/                     one-second bar builder, quality, manifest
│   ├── micro/                    order book, OFI, features, targets
│   ├── validation/               purged splits, walk-forward, bootstrap, DSR/PBO
│   ├── models/                   estimator registry, Hawkes models
│   ├── execution/                costs, impact, taker/maker simulation
│   ├── experiments/              main grid, controls, orchestration
│   └── reporting/                figures, Markdown, PDF
├── app/dashboard.py              seven-section Streamlit dashboard
├── scripts/                      fetch, build, pipeline, tests, screenshots
├── tests/                        53 offline pytest tests
├── data/processed/               included one-second sample
├── artifacts/                    run JSON, figures, quality, test summary
├── reports/                      research_report.md + .pdf
└── docs/                         methodology, data, architecture, results, screenshots
```

---

## Engineering highlights

- **Leakage-safe by construction:** every feature at `t` uses only data up to the
  end of second `t`; targets start strictly after `t`; train/validation/test blocks
  are separated by `horizon + 60 s` purge gaps and the code asserts it.
- **Auditable accounting:** `net = gross − fees − impact − extra slippage − funding`;
  the test suite recomputes the identity to numerical precision.
- **Honest inference:** block-bootstrap CIs, BH correction over 120 configs, DSR and
  PBO rather than a single best backtest number.
- **Real cost model:** entry at ask/bid, exit at bid/ask, one-second delay,
  participation-based square-root impact, funding, and markouts.
- **Negative controls as first-class experiments:** shuffled targets/features,
  placebo features, synthetic null/power data and adversarial validation.
- **Reproducible artifacts:** the effective config, predictions and untouched test
  rows are stored with every run; reports are generated from those files, never
  hand-typed.
- **Tested UI contract:** tests verify the dashboard keeps the required seven
  sections and compiles.

---

## Tests

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/run_tests.py        # writes artifacts/tests/test_summary.json
```

**53 tests, all offline**, covering order-book identities, OFI, no-look-ahead
features, target alignment, purged splits, walk-forward leakage, bootstrap/DSR/PBO,
cost accounting, execution non-overlap, archive parsing, synthetic null/power,
tied-timestamp Hawkes estimation, report formatting and dashboard integrity.
The dashboard shows the latest test summary in the sidebar and in the
Robustness Laboratory.

---

## Limitations and scope

- **Top-of-book, not full L2.** The public sample provides `bookTicker` updates and
  30-second banded depth, not raw L2 diffs. A tested `L2OrderBook` module is included,
  but the included experiments use the coarser public data.
- **Short, non-adjacent windows.** Four windows of 1.65–7.67 hours, all in the early
  UTC morning. They do not represent a full session, overnight effects or a long-run
  regime. Binance `bookTicker` daily archives for this period end on 2024-03-30.
- **Execution is simulated.** No queue position, partial fills, exchange outages,
  margin/liquidation, borrow constraints or live order routing. The maker-entry
  variant is explicitly an optimistic bound without a queue model.
- **Funding is flat.** A baseline 1 bp/8 h charge is accrued pro-rata, not the
  realised funding path.
- **Impact is a model.** Square-root impact with a fixed coefficient, plus a
  descriptive in-sample calibration. It is not a causal estimate of our own impact.
- **Classification scores are not PnL.** Logistic/HGB margins are used for rank IC
  only; execution economics use regression forecasts in basis points.
- **The sample result is negative after taker costs.** That is the finding, not a
  missing feature. Any claim of profitability would require a different execution
  model, better queue priority or a different horizon.
- **Annualised Sharpe on a few-hour window is meaningless.** It is shown with an
  explicit warning; use net bps/trade and per-trade Sharpe.

Everything here is a research simulation on public historical data. It is not
investment advice and not an actual track record.

---

## Data and compliance

- Market data: **Binance USD-M public historical archives** (`data.binance.vision`).
- No API key, private endpoint, paid feed, cloud service or external database is
  required to run the platform.
- Synthetic data appear only in tests and negative/power controls and are clearly
  labelled; they are excluded from real-data experiments.
- Raw archives are not committed. The processed sample and generated artifacts are
  included so reviewers can open the dashboard immediately.

---

## License

MIT — see [`LICENSE`](LICENSE).

If you use or adapt this work, a link back to the repository is appreciated.
