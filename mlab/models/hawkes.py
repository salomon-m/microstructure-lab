"""Univariate exponential-kernel Hawkes process for trade arrivals.

Intensity:  lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta * (t - t_i))

The branching ratio n = alpha / beta is the expected number of daughter events
per event; n < 1 is required for stationarity. Half-life of excitation is
log(2)/beta. Estimated by maximum likelihood with the recursive Ozaki
representation, which is O(N) rather than O(N^2).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-12


def simulate_hawkes(mu: float, alpha: float, beta: float, T: float,
                    seed: int = 0, max_events: int = 2_000_000) -> np.ndarray:
    """Simulate event times on [0, T] by Ogata thinning (for tests/synthetic data).

    Between events the intensity decays monotonically toward mu, so the current
    intensity is a valid upper bound for the next candidate event (Ogata 1981).
    """
    rng = np.random.default_rng(seed)
    events: list[float] = []
    t = 0.0
    lam = mu
    while t < T and len(events) < max_events:
        lam_bar = max(lam, mu)
        dt = rng.exponential(1.0 / max(lam_bar, EPS))
        t_next = t + dt
        if t_next >= T:
            break
        lam_next = mu + (lam - mu) * np.exp(-beta * dt)
        if rng.uniform() <= lam_next / max(lam_bar, EPS):
            events.append(float(t_next))
            lam = lam_next + alpha
        else:
            lam = lam_next
        t = t_next
    return np.asarray(events, dtype=float)


def _neg_loglik(mu: float, alpha: float, beta: float, times: np.ndarray,
                span: float) -> float:
    """Negative log-likelihood for shifted event times on [0, span]."""
    if not (np.isfinite(mu) and np.isfinite(alpha) and np.isfinite(beta)):
        return 1e10
    if mu <= 0 or alpha <= 0 or beta <= 0 or alpha / beta >= 0.999:
        return 1e10
    dt = np.diff(times)
    if np.any(dt <= 0):
        return 1e10
    # Recursive intensity just before each event.  Shifting times so t_0 = 0
    # keeps the exponential terms well conditioned on epoch-second data.
    lam = np.empty(len(times))
    lam[0] = mu
    decay = np.exp(-beta * dt)
    for i in range(1, len(times)):
        lam[i] = mu + (lam[i - 1] + alpha - mu) * decay[i - 1]
    if not np.isfinite(lam).all() or np.any(lam <= 0):
        return 1e10
    loglik = np.sum(np.log(lam))
    integral = mu * span + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (span - times)))
    nll = -(loglik - integral)
    return float(nll) if np.isfinite(nll) else 1e10


def fit_hawkes(times: np.ndarray, T: float | None = None, max_events: int = 200_000,
               n_starts: int = 3, seed: int = 0) -> dict:
    """Fit mu, alpha, beta by MLE. Returns parameters and diagnostics.

    The optimiser parameterises alpha = eta * beta with eta in (1e-4, 0.99),
    which enforces the stationarity requirement alpha/beta < 1 directly.  The
    previous unconstrained parameterisation could start in the explosive region
    and return a penalty value as the 'optimum'.
    """
    times = np.sort(np.asarray(times, dtype=float))
    times = times[np.isfinite(times)]
    if len(times) > max_events:
        times = times[:max_events]
    if len(times) < 50:
        raise ValueError("need at least 50 events to fit a Hawkes process")
    # Exchange timestamps have millisecond resolution and several trades can
    # share one timestamp.  Dropping ties would silently discard events, so
    # break them deterministically within the same millisecond instead.
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        times = np.sort(times, kind="mergesort")
        offset = np.zeros(len(times))
        # offset each event inside a run of identical timestamps by 1 microsecond
        pos = 0
        for i in range(1, len(times)):
            if times[i] == times[i - 1]:
                pos += 1
                offset[i] = pos * 1e-6
            else:
                pos = 0
        times = times + offset
    t0 = float(times[0])
    times = times - t0
    if T is None:
        T = float(times[-1])
    if T <= t0 + times[-1]:
        T = float(times[-1]) + 1.0
    else:
        T = float(T - t0)
    span = max(T, EPS)
    mean_rate = len(times) / span
    rng = np.random.default_rng(seed)
    best = None
    # (mu, branching ratio eta, beta) starts spanning slow and fast excitation.
    starts = [(mean_rate * 0.8, 0.35, 2.0),
              (mean_rate * 0.5, 0.75, 5.0),
              (mean_rate * 0.9, 0.10, 0.5)]
    bounds = [(max(mean_rate * 1e-4, 1e-8), max(mean_rate * 5.0, 1e-3)),
              (1e-4, 0.99), (1e-3, 200.0)]

    def objective(theta: np.ndarray) -> float:
        mu, eta, beta = theta
        return _neg_loglik(mu, eta * beta, beta, times, span)

    for i in range(min(n_starts, len(starts))):
        x0 = np.array(starts[i]) * (1.0 + 0.05 * rng.standard_normal(3))
        x0[1] = min(max(x0[1], 0.01), 0.95)
        x0 = np.maximum(x0, [1e-8, 1e-4, 1e-3])
        try:
            res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 500, "ftol": 1e-12})
        except Exception:  # noqa: BLE001
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None or best.fun >= 1e9:
        raise RuntimeError("Hawkes optimisation failed to find a finite stationary fit")
    mu = float(best.x[0])
    beta = float(best.x[2])
    eta = float(best.x[1])
    alpha = eta * beta
    nll = float(best.fun)
    n_events = len(times)
    # Poisson null: constant rate
    ll_pois = n_events * np.log(mean_rate) - mean_rate * span
    return {
        "mu": mu, "alpha": alpha, "beta": beta,
        "branching_ratio": alpha / beta,
        "half_life_sec": float(np.log(2.0) / beta),
        "mean_event_rate": float(mean_rate),
        "n_events": int(n_events), "span_sec": float(span),
        "loglik": float(-nll), "poisson_loglik": float(ll_pois),
        "lr_vs_poisson": float(2.0 * (-nll - ll_pois)),
        "converged": bool(best.success),
    }


def simulate_hawkes_discrete(mu: float, rho: float, phi: float, T: int,
                             seed: int = 0) -> np.ndarray:
    """Simulate the discrete-time Hawkes count model used by controls.

    lambda_t = mu + phi * lambda_{t-1} + alpha * N_{t-1},
    alpha = rho * (1 - phi), N_t ~ Poisson(lambda_t).
    """
    rng = np.random.default_rng(seed)
    alpha = rho * (1.0 - phi)
    y = np.zeros(int(T), dtype=float)
    lam = mu
    for t in range(int(T)):
        if t > 0:
            lam = mu + phi * lam + alpha * y[t - 1]
        y[t] = rng.poisson(max(lam, 1e-9))
    return y


def discrete_hawkes_intensity(counts: np.ndarray, mu: float, rho: float,
                              phi: float) -> np.ndarray:
    """One-step-ahead conditional intensity for discrete-time Hawkes counts.

    Uses the observed past counts (filtering) so the series is a valid
    out-of-sample intensity for evaluation on a held-out window.
    """
    from scipy.signal import lfilter

    y = np.asarray(counts, dtype=float)
    T = len(y)
    if T == 0:
        return np.zeros(0)
    alpha = rho * (1.0 - phi)
    x = np.empty(T)
    x[0] = mu
    if T > 1:
        x[1:] = mu + alpha * y[:-1]
    return np.maximum(lfilter([1.0], [1.0, -phi], x), 1e-12)


def fit_hawkes_discrete(counts: np.ndarray, n_starts: int = 4,
                        seed: int = 0) -> dict:
    """Poisson MLE for a discrete-time exponential-kernel Hawkes model.

    Model on equal bins (seconds)::

        lambda_t = mu + phi * lambda_{t-1} + alpha * N_{t-1}
        N_t ~ Poisson(lambda_t)

    The branching ratio rho = alpha / (1 - phi) is the expected number of
    daughter events per event; rho < 1 ensures stationarity.  The optimisation
    uses alpha = rho * (1 - phi) and phi in [0, 0.995], rho in [1e-4, 0.99].
    This binned formulation avoids the millisecond-tie pathology of event-time
    MLE on exchange data while remaining a genuine Hawkes likelihood.
    """
    y = np.asarray(counts, dtype=float)
    y = np.where(np.isfinite(y) & (y > 0), y, 0.0)
    T = len(y)
    if T < 100 or y.sum() < 200:
        raise ValueError("need at least 100 bins and 200 events to fit Hawkes")
    mean_rate = float(y.mean())

    def nll(theta: np.ndarray) -> float:
        mu, rho, phi = theta
        if not (np.isfinite(mu) and np.isfinite(rho) and np.isfinite(phi)):
            return 1e12
        if mu <= 0 or phi < 0 or phi >= 0.999 or rho <= 0 or rho >= 0.999:
            return 1e12
        lam = discrete_hawkes_intensity(y, mu, rho, phi)
        val = np.sum(lam - y * np.log(lam))
        return float(val) if np.isfinite(val) else 1e12

    rng = np.random.default_rng(seed)
    starts = [(mean_rate * 0.5, 0.5, 0.3), (mean_rate * 0.3, 0.8, 0.6),
              (mean_rate * 0.7, 0.2, 0.1), (mean_rate * 0.4, 0.9, 0.8)]
    best = None
    bounds = [(1e-6, max(mean_rate * 5.0, 1e-2)), (1e-4, 0.99), (1e-4, 0.995)]
    for i in range(min(n_starts, len(starts))):
        x0 = np.array(starts[i]) * (1.0 + 0.05 * rng.standard_normal(3))
        x0 = np.clip(x0, [1e-5, 1e-3, 1e-3], [mean_rate * 4.0, 0.95, 0.98])
        try:
            res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 400})
        except Exception:  # noqa: BLE001
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None or best.fun >= 1e9:
        raise RuntimeError("discrete Hawkes optimisation failed")
    mu, rho, phi = map(float, best.x)
    alpha = rho * (1.0 - phi)
    lam = discrete_hawkes_intensity(y, mu, rho, phi)
    ll = float(-best.fun)
    ll_pois = float(np.sum(y * np.log(mean_rate) - mean_rate))
    return {
        "mu": mu, "alpha": alpha, "phi": phi, "rho": rho,
        "branching_ratio": rho,
        "half_life_sec": float(-np.log(2.0) / np.log(phi)) if 0 < phi < 1 else 0.0,
        "mean_event_rate": mean_rate,
        "n_bins": int(T), "n_events": int(y.sum()),
        "span_sec": float(T), "loglik": ll, "poisson_loglik": ll_pois,
        "lr_vs_poisson": float(2.0 * (ll - ll_pois)),
        "converged": bool(best.success),
    }


def intensity_on_grid(event_sec: np.ndarray, grid_sec: np.ndarray, mu: float,
                      alpha: float, beta: float) -> np.ndarray:
    """Exact Hawkes intensity at the start of each 1-second grid bin.

    Event times are aggregated to integer-second counts. Between bins the
    intensity decays exponentially; at each bin boundary the counts from the
    previous bin add alpha * N. This is the standard discrete-time equivalent of
    the exponential kernel.
    """
    grid_sec = np.asarray(grid_sec, dtype=np.int64)
    if len(grid_sec) == 0:
        return np.zeros(0)
    event_sec = np.asarray(event_sec, dtype=np.int64)
    counts = np.zeros(int(grid_sec[-1] - grid_sec[0]) + 2, dtype=float)
    rel = event_sec - grid_sec[0]
    rel = rel[(rel >= 0) & (rel < len(counts))]
    np.add.at(counts, rel, 1.0)
    lam = np.empty(len(grid_sec))
    level = mu
    decay = np.exp(-beta)
    for i, g in enumerate(grid_sec):
        r = int(g - grid_sec[0])
        # evolve from previous bin
        if i == 0:
            level = mu
        else:
            level = mu + (level + alpha * counts[r - 1] - mu) * decay
        lam[i] = level
    return lam
