# MICROSTRUCTURE LAB — Research Report

**Quantitative Research into Limit Order Book Dynamics, Order Flow, Price Formation and Short-Horizon Alpha Discovery**

- Run ID: `2026`
- Generated: 2026
- Instrument: **BTCUSDT USDT-M perpetual futures (Binance)**
- Data: 4 daily windows, 73,541 one-second bars, 2023-11-09T00:05:00+00:00 → 2024-03-15T03:52:26+00:00
- Primary horizon: 5 seconds

> **Disclaimer.** This report is an independent quantitative research exercise on public historical market data. All strategy results are hypothetical simulations after an explicit cost model; they are not actual trading results and do not constitute investment advice.

## 1. Executive summary

The validation-selected model is **micro|lasso|h5** (micro features, lasso). On the untouched chronological test block its Spearman IC is **+0.1039** (95% block-bootstrap CI +0.0772 to +0.1310, p = +0.002).

The parsimonious OFI-only Ridge model has test IC **+0.0783** (p = +0.002), versus baseline-feature IC **-0.1071**.

Simulated taker execution of the selected signal yields **-12.186 bps net per trade** (executable gross -0.043 bps; all-in cost 12.190 bps), a per-trade Sharpe of **-1.84**, and a break-even taker fee of **none (executable gross ≤ 0)** (baseline fee is 5 bps per side; none means the strategy does not recover costs even at zero fee). Deflated Sharpe Ratio = **+0.000**; PBO = **51.4%**. Predictive information is statistically detectable in the test block, but does not survive the baseline taker cost model (fees, spread and impact). The Deflated Sharpe Ratio is near zero, so there is no statistical evidence of positive risk-adjusted performance once the number of trials is accounted for. PBO is high, meaning the validation-selected configuration is not reliably the best out of sample.

*Honest reading:* predictive structure can be statistically detectable while a naive taker implementation still loses money. The economic verdict above is based only on the explicit cost model, not on the statistical IC. The test block is roughly four hours long, so the annualised Sharpe shown in the execution tables is a mechanical extrapolation; the mean net PnL per trade and the per-trade Sharpe are the relevant economic statistics.

## 2. Data and experimental design

| Period | Rows (1s) | Window start (UTC) | Window end (UTC) |
| --- | --- | --- | --- |
| 2023-11-09 | 27,615 | 2023-11-09T00:05:00+00:00 | 2023-11-09T07:45:14+00:00 |
| 2024-01-02 | 26,355 | 2024-01-02T00:05:00+00:00 | 2024-01-02T07:24:14+00:00 |
| 2024-02-13 | 5,924 | 2024-02-13T00:05:00+00:00 | 2024-02-13T01:43:43+00:00 |
| 2024-03-15 | 13,647 | 2024-03-15T00:05:00+00:00 | 2024-03-15T03:52:26+00:00 |

**Sources.** Binance USD-M public archives (`data.binance.vision`): `bookTicker` (every best bid/ask update), `aggTrades` (taker-aggressor trades), `bookDepth` (30-second aggregated depth in ±1..5% bands), 5-minute open-interest/long-short `metrics`, and 1-minute `klines` used only as a cross-check. No API key is required. To control bandwidth, bookTicker archives were downloaded as compressed ZIP prefixes; the resulting research window is the first hours of each selected UTC day (documented per dataset).

**Protocol.** All features at time *t* use information up to the end of second *t*. Targets are future mid-price changes. Train/validation/test splits are strictly chronological, with a purge gap equal to the horizon plus 60 seconds; hyper-parameters are selected on the validation block only. Walk-forward folds expand the training window and test on the next contiguous block. The test block is never used for feature selection, model selection or hyper-parameter tuning.

**Limitations of the data.** Full exchange event-level L2 diff feeds are not available in bulk for this sample. We therefore reconstruct best-bid/offer dynamics from bookTicker events, use banded depth snapshots for depth information, and implement a separate L2 reconstruction engine (with sequence-gap detection) for user-supplied snapshot/diff data. Trade-level cancellation inference is a proxy: at the top of book, size decreases cannot be perfectly separated into cancellations and executions. The maker-fill simulation ignores queue position.

## 3. Main experiment results

Primary horizon **5s**. Train/validation/test sizes: 47,723 / 10,963 / 14,705 one-second observations. IC confidence intervals use a circular block bootstrap (block = 60s, 500 replications).

| Features | Model | h (s) | Val IC | Test IC | 95% CI | p | OOS R² | Dir. acc. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| micro | lasso | 1 | +0.4616 | +0.2364 | [+0.2110, +0.2594] | +0.002 | -0.1196 | +0.645 |
| micro | ridge | 1 | +0.4591 | +0.2274 | [+0.2024, +0.2514] | +0.002 | -0.1259 | +0.644 |
| micro | ols | 1 | +0.4591 | +0.2273 | [+0.2023, +0.2513] | +0.002 | -0.1264 | +0.644 |
| depth | lasso | 1 | +0.4614 | +0.2214 | [+0.1948, +0.2472] | +0.002 | -0.1255 | +0.637 |
| micro | hgb_reg | 1 | +0.4660 | +0.2133 | [+0.1884, +0.2346] | +0.002 | +0.0075 | +0.636 |
| trades | hgb_reg | 1 | +0.4534 | +0.2034 | [+0.1766, +0.2274] | +0.002 | -0.0050 | +0.634 |
| depth | ridge | 1 | +0.4503 | +0.2004 | [+0.1754, +0.2247] | +0.002 | -0.1390 | +0.630 |
| depth | ols | 1 | +0.4449 | +0.1988 | [+0.1737, +0.2230] | +0.002 | -0.1400 | +0.630 |
| depth | hgb_reg | 1 | +0.4184 | +0.1713 | [+0.1482, +0.1930] | +0.002 | -0.0102 | +0.601 |
| ofi | lasso | 1 | +0.3400 | +0.1682 | [+0.1467, +0.1888] | +0.002 | +0.0001 | +0.599 |
| ofi | ridge | 1 | +0.3343 | +0.1667 | [+0.1452, +0.1873] | +0.002 | -0.0001 | +0.599 |
| ofi | ols | 1 | +0.3338 | +0.1665 | [+0.1450, +0.1872] | +0.002 | -0.0001 | +0.599 |
| ofi | hgb_reg | 1 | +0.3639 | +0.1475 | [+0.1255, +0.1696] | +0.002 | +0.0012 | +0.603 |
| trades | lasso | 1 | +0.4278 | +0.1318 | [+0.1053, +0.1588] | +0.002 | -0.0298 | +0.603 |
| trades | ridge | 1 | +0.4196 | +0.1137 | [+0.0901, +0.1400] | +0.002 | -0.0927 | +0.595 |
| trades | ols | 1 | +0.4162 | +0.1130 | [+0.0894, +0.1393] | +0.002 | -0.0938 | +0.593 |
| micro | lasso | 5 | +0.3272 | +0.1039 | [+0.0772, +0.1310] | +0.002 | -0.0825 | +0.573 |
| micro | ridge | 5 | +0.3272 | +0.1038 | [+0.0771, +0.1310] | +0.002 | -0.0825 | +0.573 |

Across all 120 configurations in the main grid, **67** have Benjamini–Hochberg q < 0.05 (72 have q < 0.10). Multiple-testing adjustment is essential: a large grid makes isolated 'significant' cells likely by chance.

![Mid-price and relative spread](../artifacts/figures/fig_price_spread.png)
*1-second mid-price and quoted relative spread for the first real-data period.*

## 4. Does OFI predict future mid-price changes? (H1)

OFI is computed event-by-event with the Cont–Kukanov–Stoikov definition and summed within each second. Normalising by trailing median top-of-book depth makes the coefficient comparable across liquidity conditions. The OFI-only Ridge model's test IC is **+0.0783** with p = +0.002; adding microprice and queue imbalance changes test IC to **+0.1038**, depth features to **+0.0610**, and trade-flow features to **+0.0584**.

Interpretation: the incremental comparison is the relevant test. A higher IC for the larger model is not evidence that the added block is useful unless it improves out-of-sample IC and survives costs.

![OFI deciles and forward returns](../artifacts/figures/fig_ofi_deciles.png)
*Monotonicity check: average future mid-price change by OFI decile on the test block.*

## 5. Regime and period dependence

**Volatility**

| Regime | n | IC | 95% CI | p | Dir. acc. |
| --- | --- | --- | --- | --- | --- |
| low_vol | 4,902 | +0.2844 | [+0.2465, +0.3241] | +0.002 | +0.646 |
| mid_vol | 4,901 | +0.1452 | [+0.1028, +0.1878] | +0.002 | +0.580 |
| high_vol | 4,902 | +0.0167 | [-0.0184, +0.0531] | +0.390 | +0.508 |

**Depth**

| Regime | n | IC | 95% CI | p | Dir. acc. |
| --- | --- | --- | --- | --- | --- |
| thin_book | 4,902 | +0.0109 | [-0.0214, +0.0500] | +0.562 | +0.509 |
| mid_depth | 4,901 | +0.1818 | [+0.1386, +0.2297] | +0.002 | +0.604 |
| deep_book | 4,902 | +0.2280 | [+0.1873, +0.2665] | +0.002 | +0.615 |

**Period**

| Regime | n | IC | 95% CI | p | Dir. acc. |
| --- | --- | --- | --- | --- | --- |
| 2024-02-13 | 1,063 | +0.2608 | [+0.1824, +0.3257] | +0.002 | +0.656 |
| 2024-03-15 | 13,642 | +0.0954 | [+0.0687, +0.1230] | +0.002 | +0.568 |

**Spread**

| Regime | n | IC | 95% CI | p | Dir. acc. |
| --- | --- | --- | --- | --- | --- |
| tight_spread | 4,902 | +0.1935 | [+0.1477, +0.2419] | +0.002 | +0.601 |
| mid_spread | 4,901 | +0.1576 | [+0.1189, +0.2007] | +0.002 | +0.594 |
| wide_spread | 4,902 | +0.0219 | [-0.0133, +0.0609] | +0.226 | +0.526 |

Persistence across periods is tested twice: (i) within each trading day, training on the first 60% of the day and testing on the last 30% (10% validation), and (ii) expanding across days, training on all earlier periods and testing on the next period.

| Features | Model | Within-day mean IC | Positive share | Cross-period mean IC | Positive share | Days |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | ridge | +0.0856 | 75.0% | -0.0751 | 0.0% | 4 |
| baseline | hgb_reg | +0.0929 | 75.0% | +0.0882 | 100.0% | 4 |
| ofi | ridge | +0.1355 | 100.0% | +0.1339 | 100.0% | 4 |
| ofi | hgb_reg | +0.1768 | 100.0% | +0.1293 | 100.0% | 4 |
| trades | ridge | +0.1666 | 75.0% | +0.1456 | 100.0% | 4 |
| trades | hgb_reg | +0.1728 | 75.0% | +0.0352 | 100.0% | 4 |

![Regime analysis](../artifacts/figures/fig_regimes.png)
*IC by volatility, depth, spread and historical period on the test block.*

## 6. Walk-forward validation

| Features | Model | Mean OOS IC | Std | Positive folds | Folds |
| --- | --- | --- | --- | --- | --- |
| baseline | ridge | -0.0524 | +0.0393 | 0 | 5 |
| baseline | hgb_reg | +0.0993 | +0.0435 | 5 | 5 |
| ofi | ridge | +0.1515 | +0.0525 | 5 | 5 |
| ofi | hgb_reg | +0.1576 | +0.0737 | 5 | 5 |
| trades | ridge | +0.1897 | +0.0916 | 5 | 5 |
| trades | hgb_reg | +0.1102 | +0.0539 | 5 | 5 |

![Walk-forward validation](../artifacts/figures/fig_walk_forward.png)
*Each fold trains on all data before the test block (with purge gap) and tests on the next block.*

## 7. Execution and economic significance

Selected signal: `micro|lasso|h5`. Execution assumes taker fees of 5.00 bps per side, a one-second latency, the full quoted spread, a square-root impact charge with coefficient 0.50 at a $100,000 order, and funding at 1.0 bps / 8h.

| Metric | Value |
| --- | --- |
| Trades (non-overlapping) | 2939 |
| Mean gross PnL / trade (executable, spread crossed) | -0.043 bps |
| Mean mid-price move in trade direction | +0.003 bps |
| All-in cost / trade | 12.190 bps |
| Mean net PnL / trade | -12.186 bps |
| Net Sharpe per trade | -1.84 |
| Net Sharpe (annualised; mechanical extrapolation) | -4,625.8 |
| Max drawdown | -97.22% |
| Fees (both sides) | 10.000 bps |
| Quoted spread crossed (both sides) | +0.046 bps |
| Square-root impact (both sides) | +2.144 bps |
| Implementation shortfall (decision mid vs net) | 12.354 bps |
| Mean markout from entry at +5s | -0.020 bps |
| Bootstrap 95% CI on net PnL | [-12.507, -11.898] bps |
| Break-even taker fee | none (executable gross ≤ 0) |
| Deflated Sharpe Ratio | +0.000 |
| PBO (CSCV, 8 blocks) | 51.4% |

The rank IC of **+0.1039** is measured on the forecast target from *t* to *t+h*. The execution engine can only enter one second later (at *t+1*, after the bar closes) and exits at *t+1+h*. Because the predictive relation decays quickly, most of the executable gross edge is lost to this one-second implementation delay: the direction accuracy against the forecast target is higher than the executable hit rate. This gap is the implementation shortfall, not a data inconsistency.

**Drift benchmarks (same execution engine, constant side).**

| Strategy | Trades | Gross bps/trade | Net bps/trade |
| --- | --- | --- | --- |
| always long | 2939 | -0.186 | -12.251 |
| always short | 2939 | +0.093 | -11.976 |

The test window had a non-zero mid-price drift, so a constant long or short position also earns or loses gross PnL. A signal must be judged against these benchmarks, not against zero.

**Cost sensitivity.**

| Taker fee (bps/side) | Mean net PnL (bps) | Sharpe |
| --- | --- | --- |
| 0.0 | -2.186 | -829.90 |
| 1.0 | -4.186 | -1,589.1 |
| 2.0 | -6.186 | -2,348.3 |
| 5.0 | -12.186 | -4,625.8 |
| 10.0 | -22.186 | -8,421.8 |

| Latency (s) | Mean net PnL (bps) | Sharpe |
| --- | --- | --- |
| 1 | -12.186 | -4,625.8 |
| 2 | -12.218 | -4,646.8 |
| 5 | -12.007 | -4,503.4 |
| 10 | -12.046 | -4,585.3 |

**Maker-entry variant (optimistic upper bound, no queue model).** Fill rate 100.0%; mean net PnL -7.008 bps; Sharpe -3,012.7. This variant assumes a passive fill whenever a trade prints at/through the limit inside five seconds, ignoring queue position. It is reported for execution research only and is not the headline result.

**Market impact calibration (in-sample descriptive).**

| Horizon | λ (bps per unit signed flow / depth) | SE | sqrt coef | R² | n |
| --- | --- | --- | --- | --- | --- |
| h1 | -0.000 | +0.002 | +0.033 | +0.0000 | 14,689 |
| h5 | +0.000 | +0.004 | +0.083 | +0.0000 | 14,685 |
| h30 | -0.002 | +0.009 | -0.053 | +0.0000 | 14,660 |

**Adverse selection.**

| Horizon | Maker markout (bps) | Taker markout (bps) | Trade seconds |
| --- | --- | --- | --- |
| h1 | -0.776 | -0.052 | 14,664 |
| h5 | -1.085 | +0.257 | 14,664 |
| h30 | +0.204 | -1.032 | 14,664 |

![Simulated net equity curve (taker costs)](../artifacts/figures/fig_equity_curve.png)
*Hypothetical simulated results after fees, spread, latency and impact; not actual trading results.*

## 8. Adversarial robustness

Reference OFI Ridge test IC = +0.0781.

| Control | Mean/null IC | p | Reps |
| --- | --- | --- | --- |
| Permuted training target | +0.0029 | +0.161 | 30 |
| Row-shuffled features | -0.0002 | +0.048 | 20 |
| Placebo random feature | +0.0779 | — | — |

| Synthetic DGP | Mean IC | Std | Share abs(IC) ≥ observed | Seeds |
| --- | --- | --- | --- | --- |
| Random walk, no OFI relation (null) | -0.0025 | +0.0277 | 0.0% | 12 |
| Known OFI→return relation (power) | +0.4695 | +0.0141 | 100.0% | 12 |

Adversarial validation (train-vs-test classifier) AUC = **+1.000** — strong distribution shift. Top shift drivers: `depth_imb_5`, `log_depth_1`, `trade_intensity`, `depth_imb_1`, `micro_dev_bps`.

Random-sign execution control: 100 random strategies produce mean net PnL -12.116 bps (95th percentile -11.893); p-value for the observed strategy = +0.693.

![Negative-control distributions](../artifacts/figures/fig_negative_controls.png)
*Permuted targets and synthetic null data centre on zero; the synthetic alternative confirms power.*

## 9. Hawkes trade-arrival extension

Discrete-time exponential-kernel Hawkes MLE on one-second trade counts (2023-11-09, 299,401 aggTrade arrivals in 10,800 fit bins): μ = +1.184 events/s, φ = +0.736, α = +0.222, branching ratio **+0.839**, excitation half-life 2.26s. Log-likelihood improvement over a homogeneous Poisson model: 310,498.2. An event-time MLE is also provided in <code>mlab/models/hawkes.py</code>, but millisecond timestamp ties make its decay parameter poorly identified; the binned likelihood is used here.

Out-of-sample (post-fit window), the log Hawkes intensity has Spearman IC **+0.1888** with next-5s absolute mid return and **+0.1356** with next-30s absolute return. Baseline trailing trade intensity IC is +0.1375. This supports Hawkes as a volatility/arrival model; the extension is not used as a directional alpha signal.

## 10. Conclusions and limitations

- Best validation-selected model: **micro|lasso|h5**, test IC **+0.1039** (p = +0.002).
- After taker fees, spread, latency and impact, simulated net PnL is **-12.186 bps/trade** (Sharpe -4,625.8).
- DSR +0.000 and PBO 51.4% summarise selection risk across the model grid.
- Cross-period positive share (trades · Ridge): 100.0%; walk-forward positive folds: 5 / 5.
- The sample is limited to the first hours of four UTC days because of public archive size and bandwidth. This is enough to demonstrate the pipeline and measure short-horizon relations, but not to claim a universal, seasonality-free effect.
- bookTicker provides top-of-book only; bookDepth provides banded snapshots every 30 seconds. Full L2 event reconstruction is implemented but not exercised on a bulk exchange diff feed. Cancellation/replenishment measures are top-of-book proxies.
- The execution model is deliberately conservative but not a market simulator: no queue position, no partial fills, no exchange outages, and funding is approximated.
- Reported ICs use overlapping labels; inference relies on block bootstrap. The effective sample size is therefore much smaller than the raw row count.

## 11. Reproduction

```bash
cd microstructure_lab
./run.sh            # launches the local dashboard
# or, headless:
.venv/bin/python scripts/run_pipeline.py --dates 2023-11-09,2024-01-02,2024-02-13,2024-03-15
.venv/bin/pytest -q
```

Artifacts: `artifacts/experiments/run_2026.json`, `artifacts/experiments/test_primary_2026.parquet`, `artifacts/experiments/preds_long_2026.parquet`.
