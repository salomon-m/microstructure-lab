"""Forecast evaluation metrics with time-series-aware uncertainty quantification."""
from __future__ import annotations

import numpy as np
from scipy import stats

EPS = 1e-12


def _clean(x, y=None):
    x = np.asarray(x, dtype=float)
    if y is None:
        return x[np.isfinite(x)]
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def pearson_ic(y_true, y_pred) -> float:
    y, p = _clean(y_true, y_pred)
    if len(y) < 3 or np.std(y) < EPS or np.std(p) < EPS:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def spearman_ic(y_true, y_pred) -> float:
    y, p = _clean(y_true, y_pred)
    if len(y) < 3 or np.std(y) < EPS or np.std(p) < EPS:
        return float("nan")
    ry = stats.rankdata(y)
    rp = stats.rankdata(p)
    if np.std(ry) < EPS or np.std(rp) < EPS:
        return float("nan")
    return float(np.corrcoef(ry, rp)[0, 1])


def r2_oos(y_true, y_pred) -> float:
    """Out-of-sample R^2 against the expanding/mean historical mean (Campbell-Thompson)."""
    y, p = _clean(y_true, y_pred)
    if len(y) < 3:
        return float("nan")
    sse = np.sum((y - p) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    return float(1.0 - sse / max(sst, EPS))


def direction_accuracy(y_true, y_pred) -> float:
    """Share of correctly predicted signs, excluding zero realized returns."""
    y, p = _clean(y_true, y_pred)
    m = y != 0
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(y[m]) == np.sign(p[m])))


def long_short_spread(y_true, y_pred, quantile: float = 0.1) -> float:
    """Mean future return of top-predicted decile minus bottom-predicted decile (bps)."""
    y, p = _clean(y_true, y_pred)
    n = len(y)
    k = max(int(n * quantile), 1)
    if n < 10:
        return float("nan")
    order = np.argsort(p, kind="stable")
    lo = y[order[:k]].mean()
    hi = y[order[-k:]].mean()
    return float(hi - lo)


def calibration_slope(y_true, y_pred) -> float:
    """OLS slope of realized on predicted returns (1.0 = perfectly scaled)."""
    y, p = _clean(y_true, y_pred)
    if len(y) < 10 or np.var(p) < EPS:
        return float("nan")
    return float(np.cov(p, y, ddof=1)[0, 1] / np.var(p, ddof=1))


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------

def _circular_block_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    block_len = max(int(block_len), 1)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_len)[None, :]) % n
    return idx.reshape(-1)[:n]


def block_bootstrap_ic(y_true, y_pred, block_len: int = 60, reps: int = 500,
                       seed: int = 0, method: str = "spearman") -> dict:
    """Moving/circular block bootstrap for the information coefficient.

    Blocks preserve local serial dependence (overlapping forecast horizons and
    autocorrelated microstructure features) that an i.i.d. bootstrap would
    ignore. Returns point estimate, percentile CI and a two-sided bootstrap
    p-value for H0: IC = 0.
    """
    y, p = _clean(y_true, y_pred)
    n = len(y)
    if n < 20:
        return {"ic": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_value": float("nan"), "reps": reps, "block_len": block_len}
    if method == "spearman":
        yv, pv = stats.rankdata(y), stats.rankdata(p)
    else:
        yv, pv = y, p
    point = pearson_ic(yv, pv)
    rng = np.random.default_rng(seed)
    stats_b = np.empty(reps)
    for b in range(reps):
        idx = _circular_block_indices(n, block_len, rng)
        a, c = yv[idx], pv[idx]
        if np.std(a) < EPS or np.std(c) < EPS:
            stats_b[b] = 0.0
        else:
            stats_b[b] = np.corrcoef(a, c)[0, 1]
    lo, hi = np.percentile(stats_b, [2.5, 97.5])
    # two-sided bootstrap p-value using the bootstrap distribution centred at 0
    p_val = float(min(1.0, 2.0 * min(np.mean(stats_b <= 0), np.mean(stats_b >= 0)) + 1.0 / reps))
    return {"ic": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(p_val), "reps": int(reps), "block_len": int(block_len),
            "boot_std": float(np.std(stats_b))}


def block_bootstrap_mean(x, block_len: int = 30, reps: int = 500, seed: int = 0) -> dict:
    """Block bootstrap for the mean of a (return) series: CI and two-sided p-value."""
    x = _clean(x)
    n = len(x)
    if n < 10:
        return {"mean": float(np.mean(x)) if n else float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p_value": float("nan")}
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for b in range(reps):
        means[b] = x[_circular_block_indices(n, block_len, rng)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(means <= 0), np.mean(means >= 0)) + 1.0 / reps))
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": p_val, "reps": int(reps), "block_len": int(block_len)}


def hac_tstat(x, lags: int = 10) -> float:
    """Newey-West HAC t-statistic for the sample mean."""
    x = _clean(x)
    n = len(x)
    if n < 5:
        return float("nan")
    mu = x.mean()
    e = x - mu
    gamma0 = np.dot(e, e) / n
    var = gamma0
    for l in range(1, min(lags, n - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        gamma = np.dot(e[l:], e[:-l]) / n
        var += 2.0 * w * gamma
    if var <= 0:
        return float("nan")
    return float(mu / np.sqrt(var / n))


def summary_forecast(y_true, y_pred) -> dict:
    """Standard forecast-quality bundle."""
    y, p = _clean(y_true, y_pred)
    return {
        "n": int(len(y)),
        "pearson_ic": pearson_ic(y, p),
        "spearman_ic": spearman_ic(y, p),
        "r2_oos": r2_oos(y, p),
        "direction_accuracy": direction_accuracy(y, p),
        "long_short_spread_bps": long_short_spread(y, p, 0.1),
        "calibration_slope": calibration_slope(y, p),
        "rmse_bps": float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan"),
    }


# ---------------------------------------------------------------------------
# Performance statistics
# ---------------------------------------------------------------------------

def sharpe_ratio(returns, periods_per_year: float = 1.0) -> float:
    r = _clean(returns)
    if len(r) < 2 or np.std(r, ddof=1) < EPS:
        return float("nan")
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(periods_per_year))


def equity_curve(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return np.cumprod(1.0 + r)


def max_drawdown(returns) -> float:
    eq = equity_curve(returns)
    if len(eq) == 0:
        return float("nan")
    peak = np.maximum.accumulate(eq)
    return float(np.min(eq / peak - 1.0))


def probabilistic_sharpe_ratio(returns, benchmark_sr: float = 0.0) -> float:
    """PSR: probability that the true (non-annualised) Sharpe exceeds benchmark_sr."""
    r = _clean(returns)
    n = len(r)
    if n < 3 or np.std(r, ddof=1) < EPS:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    denom = np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2, EPS))
    z = (sr - benchmark_sr) * np.sqrt(n - 1.0) / denom
    return float(stats.norm.cdf(z))


def deflated_sharpe_ratio(returns, n_trials: int, trial_sr_variance: float | None = None,
                         benchmark_sr: float = 0.0) -> dict:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Accounts for non-normality (skew, kurtosis), track-record length T and the
    number of independent-ish trials N through the expected maximum Sharpe
    under the null:

        SR0 = sqrt(V[SR]) * ((1-gamma) * Phi^-1(1 - 1/N)
                             + gamma * Phi^-1(1 - 1/(N*e)))

    DSR = Phi( (SR - SR0) * sqrt(T-1) / sqrt(1 - skew*SR + (kurt-1)/4*SR^2) )

    If ``trial_sr_variance`` is not supplied, the variance of the Sharpe
    estimator under the null, (1 + 0.5*SR^2)/T, is used as a proxy.
    """
    r = _clean(returns)
    n = len(r)
    if n < 3 or np.std(r, ddof=1) < EPS or n_trials < 1:
        return {"dsr": float("nan"), "sr_non_annual": float("nan"), "sr0": float("nan"),
                "n_trials": int(n_trials), "psr": float("nan")}
    from scipy.stats import norm

    sr = float(r.mean() / r.std(ddof=1))
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    gamma = 0.5772156649015329
    trials = max(int(n_trials), 1)
    if trials == 1:
        sr0 = float(benchmark_sr)
    else:
        var_sr = trial_sr_variance if trial_sr_variance is not None else (1.0 + 0.5 * sr ** 2) / n
        var_sr = max(float(var_sr), EPS)
        z1 = norm.ppf(1.0 - 1.0 / trials)
        z2 = norm.ppf(1.0 - 1.0 / (trials * np.e))
        sr0 = float(np.sqrt(var_sr) * ((1.0 - gamma) * z1 + gamma * z2)) + benchmark_sr
    denom = np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2, EPS))
    dsr = float(norm.cdf((sr - sr0) * np.sqrt(n - 1.0) / denom))
    return {"dsr": dsr, "sr_non_annual": sr, "sr0": sr0, "n_trials": int(trials),
            "psr": probabilistic_sharpe_ratio(r, benchmark_sr),
            "skew": skew, "kurtosis": kurt, "n_obs": int(n)}


def probability_of_backtest_overfitting(returns_matrix, n_blocks: int = 10) -> dict:
    """PBO via Combinatorially Symmetric Cross-Validation (Bailey et al., 2017).

    Parameters
    ----------
    returns_matrix : array (T, S)
        Per-period returns of S strategy configurations over the same T periods.
    n_blocks : int (even)
        Number of contiguous time blocks. All C(n_blocks, n_blocks/2) ways of
        choosing in-sample blocks are evaluated. In each split the configuration
        with the best in-sample Sharpe is selected and its out-of-sample rank is
        recorded. PBO is the share of splits where the selected configuration
        lands in the bottom half out-of-sample (logit <= 0).
    """
    from itertools import combinations

    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim != 2:
        raise ValueError("returns_matrix must be 2D (T x S)")
    T, S = R.shape
    if S < 2 or T < n_blocks * 2:
        return {"pbo": float("nan"), "n_configs": int(S), "n_combos": 0, "n_blocks": int(n_blocks)}
    if n_blocks % 2 != 0:
        n_blocks -= 1
    block_size = T // n_blocks
    R = R[: block_size * n_blocks]
    blocks = [R[i * block_size:(i + 1) * block_size] for i in range(n_blocks)]

    def sr(mat: np.ndarray) -> np.ndarray:
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1)
        return np.where(sd > EPS, mu / np.maximum(sd, EPS), 0.0)

    logits = []
    selected_oos = []
    for combo in combinations(range(n_blocks), n_blocks // 2):
        is_mat = np.concatenate([blocks[i] for i in combo], axis=0)
        oos_mat = np.concatenate([blocks[i] for i in range(n_blocks) if i not in combo], axis=0)
        is_sr = sr(is_mat)
        best = int(np.argmax(is_sr))
        oos_all = sr(oos_mat)
        ranks = stats.rankdata(oos_all)  # 1 (worst) .. S (best)
        omega = ranks[best] / (S + 1.0)
        omega = min(max(omega, 1e-9), 1 - 1e-9)
        logits.append(float(np.log(omega / (1.0 - omega))))
        selected_oos.append(float(oos_all[best]))
    logits = np.array(logits)
    return {
        "pbo": float(np.mean(logits <= 0)),
        "n_configs": int(S), "n_combos": int(len(logits)), "n_blocks": int(n_blocks),
        "median_logit": float(np.median(logits)),
        "selected_is_mean_oos_sr": float(np.mean(selected_oos)),
        "mean_oos_sr_all": float(np.mean(sr(R))),
    }
