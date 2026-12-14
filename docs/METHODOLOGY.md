# Methodology

This document describes exactly what MICROSTRUCTURE LAB computes. The code is the
authority; file and function references are given so that every formula can be
checked. Nothing here is a trading recommendation.

## 1. Sample and bar construction

* Instrument: **BTCUSDT USDT-M perpetual futures** on Binance.
* Source: public archives at `data.binance.vision` (`bookTicker`, `aggTrades`,
  `bookDepth`, `metrics`, `klines_1m`). No private API, key or paid feed is used.
* Frequency: **one-second bars**. Each bar `t` summarises the interval
  `[t, t+1)` (inclusive left, exclusive right).
* Quotes: the last top-of-book update in the second is the state of the book at
  the end of that second; if there is no update, the previous quote is carried
  forward and `quote_age` increases. Crossed quotes are counted and never used
  as a mid-price observation.
* Trades: `aggTrades` are aggregated within the second. `is_buyer_maker=True`
  means the aggressor was a seller; that volume is **negative** signed volume.
* Depth: `bookDepth` is a 30-second aggregated snapshot of resting notional in
  ±1 %…±5 % bands around the mid. It is forward-filled as-of (never backward).
  It is **not** a full L2 diff stream.
* The first **300 seconds** of each day are dropped as feature warm-up
  (rolling medians, realised volatility, spread z-scores). Targets are computed
  inside each day before pooling; no target or rolling window crosses a day.

`mlab/data/build.py` performs this construction and writes a per-day quality
JSON. `mlab/micro/features.py` computes the features and targets.

## 2. Prices, spread and microprice

For bid `b_t`, ask `a_t`, bid size `q^b_t`, ask size `q^a_t`:

```
mid_t          = (a_t + b_t) / 2
spread_t       = a_t - b_t
rel_spread_t   = (a_t - b_t) / mid_t                    (basis points: ×10^4)
microprice_t   = (b_t q^a_t + a_t q^b_t) / (q^b_t + q^a_t)
micro_dev_t    = (microprice_t - mid_t) / mid_t × 10^4   (bps)
qimb_t         = (q^b_t - q^a_t) / (q^b_t + q^a_t)       ∈ [-1, 1]
```

The microprice shifts toward the side with less displayed size: a large bid and
a thin ask imply upward pressure. `qimb` is the same information in [-1, 1].

## 3. Order Flow Imbalance (OFI)

OFI follows Cont, Kukanov & Stoikov (2014). For consecutive top-of-book events
`n-1 → n`, with prices `b, a` and sizes `q^b, q^a`:

```
ΔOFI_n =  1[b_n ≥ b_{n-1}] · q^b_n  −  1[b_n ≤ b_{n-1}] · q^b_{n-1}
        −  1[a_n ≤ a_{n-1}] · q^a_n  +  1[a_n ≥ a_{n-1}] · q^a_{n-1}
```

Interpretation: a bid improvement (or size increase at an unchanged bid) is
positive; an ask improvement is negative; bid cancellations and ask additions
are negative. The per-second OFI is the sum of event deltas in that second.

To compare across liquidity regimes the series is normalised by trailing depth:

```
ofi_norm_t = OFI_t / median_{s∈[t-300,t]} (q^b_s + q^a_s)
```

and the OFI block is:

| Feature | Definition |
| --- | --- |
| `ofi_norm` | current-second normalised OFI |
| `ofi_lag1` | one-second lag |
| `ofi_roll5` | 5-second rolling sum |
| `ofi_roll30` | 30-second rolling sum |
| `ofi_decay` | EWM mean with 5-second half-life |

`mlab/micro/orderbook.py::ofi_event_deltas` implements the event formula; the
loader applies it to the raw `bookTicker` stream.

## 4. Depth, trade-flow and baseline features

Banded depth imbalance for band `k` (notional in percent band `k`):

```
depth_imb_k = (B_k − A_k) / (|B_k| + |A_k|)
log_depth_1 = ln(1 + B_1 + A_1)
depth_slope = (B_2 + A_2 − B_1 − A_1) / (B_1 + A_1)
```

Trade-flow features use taker buy volume `V^+` and taker sell volume `V^-`:

```
tfi_t            = (V^+ − V^-) / (V^+ + V^-)              (0 when no trades)
tfi_roll5/30     = Σ(V^+ − V^-) / Σ(V^+ + V^-) over the window
signed_qty_norm  = (V^+ − V^-) / mean_{60s}(V^+ + V^-)
trade_intensity  = ln(1 + N_trades)
vwap_dev         = (trade VWAP − mid) / mid × 10^4
spread_z         = (rel_spread − median_300s) / std_300s, clipped to ±10
cancel_imbalance = (bid cancels − ask cancels) / (bid + ask cancels), 30s
replenish_ratio  = ln((depth added + ε) / (depth removed + ε)), 30s
```

The last two are **top-of-book proxies**; true order-level cancellations are
not observable from `bookTicker`. The `baseline` block is separate and contains
past returns and realised volatility:

```
ret_k  = ln(mid_t / mid_{t-k}) × 10^4          k ∈ {1, 5, 30}
rv_60  = std(ret_1 over 60s) × sqrt(60)         (bps, 1-minute scale)
```

## 5. Targets

For horizon `h` seconds:

```
y_t^(h)      = (mid_{t+h} − mid_t) / mid_t × 10^4     (bps)
fwd_sign_t   = sign(y_t^(h))
```

The target starts **after** bar `t`; no feature at `t` uses `mid_{t+1}`.
Horizons used in the main grid are 1, 5, 30 and 60 s; the sensitivity sweep
covers 1, 5, 15, 30, 60 and 120 s. The primary horizon is 5 s because the
signal decays quickly and short horizons show the strongest out-of-sample rank
IC — and the largest relative cost burden.

## 6. Nested feature sets

The sets are deliberately nested so that each difference measures one block:

| Set | Contents |
| --- | --- |
| `baseline` | `ret_1, ret_5, ret_30, rv_60` (past price/volatility benchmark) |
| `ofi` | the five OFI features only |
| `micro` | `ofi` + microprice deviation, queue imbalance, its 30 s change |
| `depth` | `micro` + banded depth imbalance, log depth, depth slope, OFI×depth |
| `trades` | `depth` + trade-flow, intensity, VWAP deviation, spread z, cancel/replenish proxies |

Past returns are kept out of the OFI block so that the OFI coefficient is not
confounded with short-term reversal or momentum, which behave differently in
different volatility regimes.

## 7. Validation protocol

### Pooled chronological split

All days are pooled and ordered by time. With purge gap `g = h + 60 s`:

```
train = [0, t1)         65 %
val   = [t1 + g, t2)    15 %      (hyper-parameter selection only)
test  = [t2 + g, T)     20 %      (untouched)
```

`mlab/validation/splits.py` asserts that the maximum training timestamp plus
`h + embargo` is strictly before the first validation timestamp, and likewise
for validation → test. This prevents an `h`-second target in one block from
overlapping the next block.

### Walk-forward

Five expanding folds. Fold `k` trains on all observations before its test block
(with the same purge gap) and tests on the next contiguous block. No future data
is used for fitting or tuning.

### Persistence

* **Within-day**: first 60 % train, 10 % validation, last 30 % test, per day.
* **Cross-period**: train on all earlier days, test on the next day, expanding.

### Conditional analysis

The selected model's test predictions are split into terciles of realised
volatility, quoted spread, top-of-book depth, and by trading day. Each cell gets
a block-bootstrap CI, so regime dependence is visible rather than averaged away.

### Sensitivity

The same protocol is repeated for horizons 1–120 s and for OFI aggregation
windows of 1/5/15/30/60 s. A conclusion that only exists at one arbitrary
setting is not treated as robust.

## 8. Models

`mlab/models/registry.py` provides six estimators, all fitted on the training
block with scaling fitted on training data only:

* `ols` — ordinary least squares on standardised features.
* `ridge` — L2 penalty, `alpha ∈ {0.1, 1, 10, 100}` selected on validation.
* `lasso` — L1 penalty, `alpha ∈ {1e-4, 1e-3, 1e-2, 1e-1}` selected on validation.
* `logit` — logistic regression on the sign of the forward return, `C` grid;
  the continuous decision score (log-odds) is used for IC.
* `hgb_reg` — scikit-learn `HistGradientBoostingRegressor`.
* `hgb_cls` — `HistGradientBoostingClassifier` on the sign; the decision margin
  is used for IC.

Classification scores are not return forecasts in basis points. The report's
economic tables are built from regression scores; classification results are
kept for rank-IC comparison only.

## 9. Forecast metrics and uncertainty

* **Spearman IC** — rank correlation between prediction and realised forward
  return on the test block.
* **Direction accuracy** — share of test rows where `sign(prediction)` equals
  `sign(y)`, excluding zero returns for classification fitting only.
* **Long–short spread** — mean return of the top prediction tercile minus the
  bottom tercile, in bps.
* **OOS R²** — `1 − SSE / SST` against the test-block mean, not an in-sample fit.
* **Circular block bootstrap** — 500 replications with 60-second blocks,
  preserving autocorrelation and cross-sectional dependence within a block.
  Percentile 95 % CI and a two-sided p-value for IC = 0 are reported.
* **Benjamini–Hochberg** — q-values across the whole configuration grid, so
  that "best of many" is not mistaken for a discovery.
* **Deflated Sharpe Ratio (DSR)** — Bailey & López de Prado: probability that
  the observed Sharpe exceeds the expected maximum of `N` trials with the
  observed trial variance. DSR near 0 means selection alone could explain the
  result.
* **Probability of Backtest Overfitting (PBO)** — CSCV over aligned net-PnL
  series: split the sample into blocks, choose the best configuration in-sample
  on half the blocks, and measure how often it underperforms out-of-sample.
  High PBO means the selection procedure is unreliable.

## 10. Execution and cost model

A forecast is not a trade. The execution engine (`mlab/execution/simulator.py`)
acts at `t + latency` (default 1 s), because a signal computed from bar `t` can
only be sent after that bar closes. Trades are non-overlapping and require
contiguous timestamps; a round-trip that would straddle a data gap is skipped.

For a long (short is symmetric), with entry at the ask (bid) and exit at the bid
(ask):

```
gross_bps   = side × (exit_price − entry_price) / entry_price × 10^4
fees_bps    = 2 × taker_fee_bps                     (entry + exit)
impact_bps  = coef × sqrt(participation_entry)
            + coef × sqrt(participation_exit)
participation = order_notional / (price × top_of_book_size)
funding_bps = side × funding_8h_bps × holding_sec / (8 × 3600)
net_bps     = gross_bps − fees_bps − impact_bps − extra_slippage − funding_bps
```

Defaults: taker 5 bps/side (Binance USD-M VIP0), maker 2 bps/side, funding
1 bp/8 h, latency 1 s, order notional 100,000 USD, impact coefficient 0.5. The
quoted spread is already paid inside `gross_bps` (entry at ask, exit at bid);
the separately reported `mean_spread_cost_bps` is descriptive and is **not**
subtracted again. `mean_all_in_cost_bps = mean(mid_move − net)` measures the
total wedge between the mid-price move and realised net PnL.

Additional outputs:

* **Implementation shortfall** — `paper (decision mid → exit mid) − net`.
* **Markouts** — mid-price move after entry at +1/+5/+30 s, in the trade
  direction; negative markouts indicate adverse selection.
* **Drift benchmarks** — the same engine with a constant long or short signal.
  They separate sample drift from signal timing.
* **Cost sensitivity** — net PnL across taker fees 0–10 bps/side, latency
  1–10 s, impact coefficients 0–5, and signal thresholds.
* **Maker-entry variant** — passive entry, taker exit. It assumes a fill when a
  trade prints at or through the limit within 5 s and **ignores queue position**;
  it is an optimistic bound, not a headline result.
* **Break-even fee** — the taker fee at which mean net PnL is zero, if it exists
  in the tested range. If executable gross is already ≤ 0, no fee can rescue it.

Annualised Sharpe in the execution table is a mechanical extrapolation from a
few-hour test window and is flagged as such. The economically meaningful
statistics are mean net bps per trade and per-trade Sharpe.

## 11. Robustness and adversarial research

`mlab/experiments/controls.py` runs:

1. **Permuted training target** — fit the real features on a shuffled target;
   the test IC distribution should centre on zero.
2. **Row-shuffled features** — break the feature–target alignment; same null.
3. **Placebo random feature** — add pure noise and check that its coefficient
   and IC are not spuriously large.
4. **Synthetic null DGP** — simulated 1 s bars with no OFI→return relation
   (`alpha = 0`); IC should be near zero. **Synthetic alternative** — known
   OFI→return relation; the pipeline must recover positive IC (power check).
   These data are labelled synthetic and never mixed into the real sample.
5. **Adversarial validation** — a classifier tries to distinguish training from
   test rows. AUC near 0.5 means the feature distribution is stable; AUC near 1
   means strong regime shift, which weakens claims of persistence.
6. **Random-sign control** — repeat the execution simulation with random signs
   at the same trade times; compare observed net PnL with that null.
7. **Hawkes extension** — a discrete-time exponential-kernel Hawkes model on
   one-second trade counts:

   ```
   λ_t = μ + φ λ_{t-1} + α N_{t-1},     N_t ~ Poisson(λ_t)
   branching ratio ρ = α / (1 − φ) < 1
   half-life = −ln 2 / ln φ
   ```

   It is fitted by Poisson MLE on the first half of a day and evaluated on the
   untouched second half. The event-time MLE is also implemented; millisecond
   timestamp ties make its decay parameter weakly identified, so the binned
   likelihood is used for the reported extension. Hawkes is a
   volatility/arrival model, not a directional alpha signal.

## 12. What the verdict does and does not mean

The verdict in the artifact combines (i) statistical evidence on the untouched
test block (bootstrap p-value, BH q-value), (ii) selection-risk diagnostics
(DSR, PBO), and (iii) economic evidence after explicit costs. It is possible —
and in the current sample it happens — that the predictive relation is
statistically detectable while a naive taker implementation loses money after
fees, spread, impact and the one-second implementation delay. That is an honest
result about execution, not a bug in the statistics.
