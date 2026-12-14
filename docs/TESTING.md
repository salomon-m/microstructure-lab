# Testing

All tests are **offline** and run in a few seconds. They use synthetic bars,
temporary CSVs and small in-memory books. No network access, no real-data
download, no external service.

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/run_tests.py        # also writes artifacts/tests/test_summary.json
```

`scripts/run_tests.py` runs the same suite, parses the JUnit XML, and writes a
machine-readable summary that the dashboard displays in the header and in the
**Robustness Laboratory → Automated tests** tab:

```
artifacts/tests/test_summary.json
{
  "generated_at": "...",
  "exit_code": 0,
  "duration_sec": 8.4,
  "totals": {"collected": 53, "passed": 53, "failed": 0, "skipped": 0, "errors": 0},
  "tests": [{"id": "tests.test_orderbook.test_...", "outcome": "passed", ...}],
  "output_tail": "..."
}
```

## What is covered

### Order book and OFI — `tests/test_orderbook.py`

* mid, relative spread and microprice identities;
* queue imbalance and trade-flow imbalance bounds/signs;
* event-level OFI: bid improvement positive, ask improvement negative,
  size changes at unchanged prices, initial previous state;
* `L2OrderBook`: snapshot construction, absolute and diff updates, stale update
  rejection, gap detection, VWAP to fill, insufficient depth → NaN;
* text-book arithmetic vs the same quantities recomputed by hand.

### Features and targets — `tests/test_features.py`

* every feature set is finite after warm-up and nested as documented;
* microprice, queue imbalance, trade-flow imbalance and spread match their
  formulas;
* targets are strictly forward: `y_t = (mid_{t+h}/mid_t − 1) × 10^4`, NaN in the
  last `h` rows, `fwd_sign` consistent;
* **no look-ahead**: shocking all future quotes/trades after a cutoff leaves
  every earlier feature unchanged;
* banded depth imbalance / log depth / slope arithmetic.

### Data IO — `tests/test_data_io.py`

* timestamp unit detection for seconds, milliseconds, microseconds and
  nanoseconds;
* timezone-safe datetime → epoch seconds;
* aggTrade aggressor sign (`is_buyer_maker=True` is a sell), per-second
  aggregation, VWAP and trade count;
* bookTicker segment selection on a synthetic two-segment archive, discarded
  event count, OFI sum;
* bookDepth pivot from long to wide bands.

### Validation and selection risk — `tests/test_validation.py`

* purged chronological split: train/validation/test do not overlap and the
  purge gap is respected;
* walk-forward folds are monotonic, expanding and leakage-free;
* leave-one-period-out folds train only on earlier periods and purge the gap;
* IC, direction accuracy, long–short spread and OOS R² on a known relation;
* block bootstrap detects a real relation (p < 0.01, CI above zero);
* Sharpe and Deflated Sharpe Ratio are finite and bounded;
* PBO on noise is high; a genuinely dominant configuration lowers it.

### Models — `tests/test_models.py`

* all six estimators fit and predict finite values on synthetic bars;
* linear coefficients are named and cover the feature set;
* classification returns a continuous score with many distinct values;
* an unknown model raises a clear error.

### Execution — `tests/test_execution.py`

* participation rate, square-root impact monotonicity, round-trip cost identity;
* taker net equals gross − fees − impact − extra − funding (to numerical
  precision);
* `net_aligned` has one entry per decision slot, zeros where no trade occurred,
  and sums to the realised net series;
* non-overlapping round-trips, one-second latency;
* fee sensitivity is monotone and break-even logic is consistent;
* maker-entry variant is labelled optimistic and reports a fill rate;
* impact calibration returns finite coefficients and sample sizes;
* default fee/latency configuration is the documented one.

### Controls and Hawkes — `tests/test_controls_hawkes.py`

* synthetic null (`alpha = 0`) has near-zero IC; synthetic alternative
  (`alpha > 0`) has positive IC (power check);
* event-time Hawkes recovers a stationary self-exciting process on synthetic
  data and retains tied millisecond timestamps (regression test for a bug that
  silently dropped events);
* discrete-time Hawkes recovers `mu`, branching ratio and persistence on
  simulated counts and produces a positive intensity series;
* too few events raises a clear error.

### Report and dashboard — `tests/test_report_app.py`

* formatting helpers (`f`, `pct`, Markdown table) behave as documented;
* `app/dashboard.py` compiles and contains all seven required section names;
* required launchers/scripts/config/README and the dark theme config exist;
* artifact paths are repository-relative (portable across machines);
* the latest real run artifact contains all required sections and positive
  trade counts;
* the Markdown report builds from the real artifact and contains the
  disclaimer, execution section and Hawkes section.

## Philosophy

The tests are designed to catch the failure modes that would make a
microstructure result look better than it is:

1. **Look-ahead leakage** — future data must not change past features; split
   boundaries must be purged by at least the target horizon.
2. **Accounting errors** — every cost component must reconcile exactly; a
   signal cannot be evaluated on gross PnL while claiming net.
3. **Silent data loss** — timestamp ties, archive segments and unit conversions
   are tested explicitly.
4. **False confidence** — null controls must produce null results, and selection
   risk (DSR/PBO) must respond to the number of trials.
5. **UI drift** — the dashboard source must contain the required sections and
   compile, so the delivered app matches the documented structure.

Tests do not assert that a real-data strategy is profitable. Profitability is an
empirical result, and in the current sample the honest answer is that prediction
is statistically detectable but a naive taker implementation loses money after
costs and latency.
