# Results of the current full run

These are the numbers stored in `artifacts/experiments/latest.json`
(run `2026`, runtime 206.8 s).
They are copied from the artifact; if you rerun the pipeline the run ID and
possibly small Monte-Carlo details will change, but the data and protocol are
identical.

> All trading results are hypothetical simulations after an explicit cost
> model. They are not actual trading results and not investment advice.

## Sample

* 4 real datasets, 73,541 one-second bars after 300 s warm-up per day.
* 2023-11-09 (7.67 h), 2024-01-02 (7.32 h), 2024-02-13 (1.65 h),
  2024-03-15 (3.79 h).
* Primary horizon 5 s; pooled chronological split with gap `h + 60 s`:
  train 47,723 / validation 10,963 / test 14,705 rows.

## Main prediction results

* Validation-selected model: **`micro|lasso|h5`** (Lasso α = 0.0001 on 8
  features).
* Validation Spearman IC: **+0.3272**.
* Test Spearman IC: **+0.1039**, 95 % circular block-bootstrap CI
  **[+0.0772, +0.1310]**, p = 0.002.
* OFI-only Ridge test IC: **+0.0783** (p = 0.002).
* Baseline (past returns/volatility) Ridge test IC: **−0.1071**.
* Across 120 configurations: **67** have BH q < 0.05, **72** have q < 0.10.

Best configuration by validation IC at each horizon (test IC shown only for
audit):

| Horizon | Selected config | Validation IC | Test IC |
| ---: | --- | ---: | ---: |
| 1 s | `micro|hgb_reg|h1` | +0.4660 | +0.2133 |
| 5 s | `micro|lasso|h5` | +0.3272 | +0.1039 |
| 30 s | `depth|lasso|h30` | +0.0925 | −0.0145 |
| 60 s | `micro|hgb_reg|h60` | +0.0794 | +0.0281 |

Sensitivity of OFI·Ridge across horizons: +0.1665 (1 s), +0.0781 (5 s),
+0.0215 (15 s), +0.0108 (30 s), +0.0116 (60 s), −0.0094 (120 s). The
relationship is concentrated at very short horizons and is statistically
indistinguishable from zero beyond ~15 s.

OFI aggregation-window sensitivity (Spearman IC): 1 s +0.0945, 5 s +0.1064,
15 s +0.0891, 30 s +0.0688, 60 s +0.0308.

Walk-forward: OFI·Ridge 5/5 positive folds (mean IC +0.1515); trades·Ridge
5/5 (mean +0.1897); baseline·Ridge 0/5 (−0.0524).

Cross-period (expanding, earlier days → next day): OFI·Ridge mean IC +0.1339,
positive in all three transitions; trades·Ridge mean +0.1456, all positive.

## Execution results

Selected signal `micro|lasso|h5`, taker both sides, 5 bps/side, 1 s latency,
$100k order, square-root impact coefficient 0.5, funding 1 bp/8 h.

| Metric | Value |
| --- | ---: |
| Non-overlapping trades | 2,939 |
| Executable gross bps / trade | −0.043 |
| Fees (both sides) | 10.000 bps |
| Quoted spread crossed (descriptive) | 0.046 bps |
| Square-root impact | 2.144 bps |
| Funding | ≈ 0 bps (5 s holding) |
| All-in cost (mid move − net) | 12.190 bps |
| **Net PnL / trade** | **−12.186 bps** |
| Bootstrap 95 % CI on net | [−12.507, −11.898] bps |
| Net Sharpe per trade | −1.84 |
| Annualised Sharpe (mechanical extrapolation) | −4,625.8 |
| Max drawdown | −97.2 % |
| Mean mid-price move in trade direction | +0.003 bps |
| Executable hit rate | 48.1 % |
| Implementation shortfall | +12.354 bps |
| Mean markout at +5 s | −0.020 bps |
| Average entry participation | 23.0× top-of-book size |
| Break-even taker fee | none (gross ≤ 0) |
| DSR | 0.000 |
| PBO (CSCV, 8 blocks, 30 primary-horizon configs) | 51.4 % |

Drift benchmarks on the same trade times: always long −12.251 bps net/trade
(gross −0.186); always short −11.976 bps net/trade (gross +0.093). The signal
earns essentially the same gross PnL as a constant side, and both lose heavily
after costs and latency.

Random-sign control (100 repetitions, same trade times): mean net −12.116 bps,
95th percentile −11.893, observed-vs-random p = 0.693.

Maker-entry variant (passive entry, taker exit, no queue model, optimistic):
2,923 fills (100 % fill rate by construction), gross −0.008 bps, net
−7.008 bps/trade. It is reported only as an optimistic bound.

## Robustness

| Control | Mean / value | p | Reps / detail |
| --- | ---: | ---: | --- |
| Permuted training target | IC +0.0029 | 0.161 | 30 |
| Row-shuffled features | IC −0.0002 | 0.048 | 20 |
| Placebo random feature | IC +0.0779 | — | 1 |
| Synthetic null (α = 0) | IC −0.0025 ± 0.0277 | — | 12 seeds |
| Synthetic alternative (α = 0.6 bps) | IC +0.4695 ± 0.0141 | — | 12 seeds, 100 % positive |
| Adversarial validation AUC | 0.9998 | — | strong shift |
| Random-sign execution control | net −12.116 bps | 0.693 | 100 reps |

Top adversarial shift drivers: `depth_imb_5`, `log_depth_1`,
`trade_intensity`, `depth_imb_1`, `micro_dev_bps`.

## Hawkes trade-arrival extension

Discrete-time exponential-kernel Hawkes MLE on one-second trade counts for
2023-11-09 (fit on first 10,800 s / 3 h containing 299,401 arrivals; evaluated
on the remaining 16,810 s):

* μ = 1.184 events/s, φ = 0.736, α = 0.222;
* branching ratio ρ = α/(1 − φ) = **0.839** (< 1, stationary);
* excitation half-life = **2.26 s**;
* log-likelihood improvement over homogeneous Poisson: **+310,498**;
* out-of-sample: Spearman IC of log Hawkes intensity with next-5 s absolute
  mid return **+0.1888** (next-30 s: +0.1356), versus +0.1375 for trailing
  trade intensity alone;
* combined linear model for next-5 s absolute return has OOS R² **−0.099**:
  the intensity ranks volatility but is not calibrated in level.

This is a volatility/arrival model, not a directional alpha signal.

## Verdict recorded in the artifact

> Predictive information is statistically detectable in the test block, but
> does not survive the baseline taker cost model (fees, spread and impact). The
> Deflated Sharpe Ratio is near zero, so there is no statistical evidence of
> positive risk-adjusted performance once the number of trials is accounted
> for. PBO is high, meaning the validation-selected configuration is not
> reliably the best out of sample.

The key scientific takeaway is the separation between prediction and trading:
short-horizon order-flow imbalances genuinely predict mid-price moves over the
next few seconds, but the edge is too small and too fast-decaying to survive a
one-second implementation delay and realistic taker costs.
