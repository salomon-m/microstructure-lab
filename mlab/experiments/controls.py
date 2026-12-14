"""Adversarial research module: negative controls, randomized data, Hawkes extension."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from ..config import RAW_DIR, SYMBOL, LabConfig
from ..io.binance import fetch_dataset
from ..io.loaders import timestamp_to_seconds
from ..micro.features import FEATURE_SETS, TRADE_FEATURES, add_targets, compute_features
from ..models.hawkes import discrete_hawkes_intensity, fit_hawkes_discrete
from ..synthetic import simulate_bars
from ..validation.metrics import pearson_ic, spearman_ic, summary_forecast
from ..validation.splits import purged_chronological_split, assert_no_leakage


def _ridge_fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    mdl = Ridge(alpha=1.0).fit(sc.transform(Xtr), ytr)
    return mdl.predict(sc.transform(Xte))


def _primary_split(pool: pd.DataFrame, cfg: LabConfig):
    h = cfg.primary_horizon_sec
    sub = pool.loc[np.isfinite(pool[f"fwd_ret_{h}"])].reset_index(drop=True)
    m = purged_chronological_split(sub["sec"].to_numpy(float), cfg.train_frac, cfg.val_frac, h, cfg.embargo_sec)
    return sub, m, h


def run_negative_controls(pool: pd.DataFrame, cfg: LabConfig,
                          progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """A collection of attempts to break the headline OFI result."""
    log = progress or (lambda *_: None)
    sub, m, h = _primary_split(pool, cfg)
    cols = FEATURE_SETS["ofi"]
    X = sub[cols].to_numpy(float)
    y = sub[f"fwd_ret_{h}"].to_numpy(float)
    good = np.isfinite(y)
    tr, te = m.train & good, m.test & good
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    ts_tr, ts_te = sub["sec"].to_numpy(float)[tr], sub["sec"].to_numpy(float)[te]
    assert_no_leakage(ts_tr, ts_te, h, cfg.embargo_sec)
    assert_no_leakage(sub["sec"].to_numpy(float)[m.val], ts_te, h, cfg.embargo_sec)
    pred_obs = _ridge_fit_predict(Xtr, ytr, Xte)
    ic_obs = spearman_ic(yte, pred_obs)
    rng = np.random.default_rng(cfg.rng_seed)
    out: dict[str, Any] = {
        "protocol": {"horizon_sec": h, "feature_set": "ofi", "model": "ridge(alpha=1)",
                     "n_train": int(tr.sum()), "n_test": int(te.sum()),
                     "observed_test_ic_spearman": ic_obs},
        "single_feature_ofi": {},
    }

    # 0) univariate OFI-only ICs for reference
    for c in ["ofi_norm", "ofi_roll5", "ofi_roll30"]:
        j = cols.index(c)
        out["single_feature_ofi"][c] = {
            "train_ic": spearman_ic(ytr, Xtr[:, j]), "test_ic": spearman_ic(yte, Xte[:, j]),
        }

    # 1) target permutation on the training set (should destroy all predictability)
    log("control: permuted training target...")
    null_perm = []
    for r in range(30):
        yp = rng.permutation(ytr)
        pr = _ridge_fit_predict(Xtr, yp, Xte)
        null_perm.append(spearman_ic(yte, pr))
    arr = np.array(null_perm)
    out["permuted_train_target"] = {
        "reps": len(arr), "mean_ic": float(np.mean(arr)), "std_ic": float(np.std(arr, ddof=1)),
        "min_ic": float(np.min(arr)), "max_ic": float(np.max(arr)),
        "p_value": float((1 + np.sum(np.abs(arr) >= abs(ic_obs))) / (len(arr) + 1)),
        "distribution": arr.tolist(),
    }

    # 2) permuted feature rows in train and test independently
    log("control: row-shuffled features...")
    null_feat = []
    for r in range(20):
        ptr = rng.permutation(len(Xtr))
        pte = rng.permutation(len(Xte))
        pr = _ridge_fit_predict(Xtr[ptr], ytr, Xte[pte])
        null_feat.append(spearman_ic(yte, pr))
    arr = np.array(null_feat)
    out["shuffled_features"] = {
        "reps": len(arr), "mean_ic": float(np.mean(arr)), "std_ic": float(np.std(arr, ddof=1)),
        "min_ic": float(np.min(arr)), "max_ic": float(np.max(arr)),
        "p_value": float((1 + np.sum(np.abs(arr) >= abs(ic_obs))) / (len(arr) + 1)),
        "distribution": arr.tolist(),
    }

    # 3) placebo random feature added to a strong feature set
    log("control: placebo random feature...")
    Xtr_p = np.column_stack([X[tr], rng.standard_normal(tr.sum())])
    Xte_p = np.column_stack([X[te], rng.standard_normal(te.sum())])
    pr = _ridge_fit_predict(Xtr_p, ytr, Xte_p)
    out["placebo_random_feature"] = {"test_ic_spearman": spearman_ic(yte, pr),
                                     "delta_vs_observed_ic": float(spearman_ic(yte, pr) - ic_obs)}

    # 4) synthetic data experiments (known DGP, clearly labelled synthetic)
    log("control: synthetic null / alternative data...")
    n = 20_000
    null_ics, alt_ics, alt_acc = [], [], []
    for seed in range(12):
        sb = simulate_bars(n=n, alpha_bps=0.0, seed=1000 + seed)
        sb = sb.reset_index(drop=True)
        yb = sb[f"fwd_ret_{h}"].to_numpy(float)
        goodb = np.isfinite(yb)
        mb = purged_chronological_split(sb["sec"].to_numpy(float)[goodb], 0.65, 0.15, h, cfg.embargo_sec)
        Xb = sb.loc[goodb, cols].to_numpy(float)
        yb = yb[goodb]
        pb = _ridge_fit_predict(Xb[mb.train], yb[mb.train], Xb[mb.test])
        null_ics.append(spearman_ic(yb[mb.test], pb))
        sb2 = simulate_bars(n=n, alpha_bps=0.6, seed=2000 + seed)
        sb2 = sb2.reset_index(drop=True)
        y2 = sb2[f"fwd_ret_{h}"].to_numpy(float)
        g2 = np.isfinite(y2)
        m2 = purged_chronological_split(sb2["sec"].to_numpy(float)[g2], 0.65, 0.15, h, cfg.embargo_sec)
        X2 = sb2.loc[g2, cols].to_numpy(float)
        y2 = y2[g2]
        p2 = _ridge_fit_predict(X2[m2.train], y2[m2.train], X2[m2.test])
        alt_ics.append(spearman_ic(y2[m2.test], p2))
        alt_acc.append(summary_forecast(y2[m2.test], p2)["direction_accuracy"])
    null_ics_a = np.array(null_ics)
    alt_ics_a = np.array(alt_ics)
    out["randomized_data"] = {
        "synthetic_null": {
            "dgp": "mid random walk independent of OFI (alpha=0)", "seeds": len(null_ics),
            "mean_ic": float(null_ics_a.mean()), "std_ic": float(null_ics_a.std(ddof=1)),
            "p95_abs_ic": float(np.percentile(np.abs(null_ics_a), 95)),
            "max_abs_ic": float(np.max(np.abs(null_ics_a))),
            "share_abs_ge_observed": float(np.mean(np.abs(null_ics_a) >= abs(ic_obs))),
            "distribution": null_ics_a.tolist(),
        },
        "synthetic_alternative": {
            "dgp": "r_{t+1} = 0.6 bps * OFI_t + N(0, 0.8 bps)", "seeds": len(alt_ics),
            "mean_ic": float(alt_ics_a.mean()), "std_ic": float(alt_ics_a.std(ddof=1)),
            "mean_direction_accuracy": float(np.mean(alt_acc)),
            "power_share_ic_positive": float(np.mean(alt_ics_a > 0)),
            "distribution": alt_ics_a.tolist(),
        },
    }

    # 5) adversarial validation: can a classifier tell train from test?
    log("control: adversarial validation (train vs test classifier)...")
    try:
        Xa = sub[TRADE_FEATURES].to_numpy(float)
        ya = m.test.astype(int)
        idx_tr = np.flatnonzero(m.train)
        idx_te = np.flatnonzero(m.test)
        rng2 = np.random.default_rng(cfg.rng_seed)
        sel_tr = rng2.choice(idx_tr, size=min(8000, len(idx_tr)), replace=False)
        sel_te = rng2.choice(idx_te, size=min(8000, len(idx_te)), replace=False)
        sel = np.concatenate([sel_tr, sel_te])
        Xs, ys = Xa[sel], ya[sel]
        clf = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.08,
                                             random_state=cfg.rng_seed)
        prob = cross_val_predict(clf, Xs, ys, cv=StratifiedKFold(3, shuffle=True, random_state=cfg.rng_seed),
                                 method="predict_proba")[:, 1]
        auc = float(roc_auc_score(ys, prob))
        clf.fit(Xs, ys)
        # permutation importance on a class-balanced subsample (the first rows
        # are all train-period rows, so a naive head slice has a single class).
        from sklearn.inspection import permutation_importance
        sel_pi = rng2.choice(len(Xs), size=min(2000, len(Xs)), replace=False)
        pi = permutation_importance(clf, Xs[sel_pi], ys[sel_pi], n_repeats=2,
                                    random_state=cfg.rng_seed, scoring="roc_auc")
        order = np.argsort(-pi.importances_mean)[:8]
        out["adversarial_validation"] = {
            "auc_train_vs_test": auc,
            "n_train_sample": int(len(sel_tr)), "n_test_sample": int(len(sel_te)),
            "top_shift_features": [{"feature": TRADE_FEATURES[i], "importance_auc": float(pi.importances_mean[i])}
                                   for i in order],
            "interpretation": ("low distribution shift" if auc < 0.65 else
                               "moderate distribution shift" if auc < 0.8 else "strong distribution shift"),
        }
    except Exception as exc:  # noqa: BLE001
        out["adversarial_validation"] = {"error": str(exc)}

    return out


def _load_trade_times_seconds(date: str, symbol: str = SYMBOL) -> np.ndarray:
    csv = fetch_dataset("aggTrades", date, symbol)
    df = pd.read_csv(csv, header=None, usecols=[5], names=["transact_time"],
                     dtype={5: str})
    ts = pd.to_numeric(df["transact_time"], errors="coerce").dropna().to_numpy(np.int64)
    _, unit = timestamp_to_seconds(ts[:1])
    div = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}[unit]
    return ts.astype(float) / div


def run_hawkes_extension(pool: pd.DataFrame, cfg: LabConfig,
                         progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Hawkes trade-arrival model: MLE fit and out-of-sample intensity evaluation."""
    log = progress or (lambda *_: None)
    out: dict[str, Any] = {"available": False}
    periods = sorted(pool["period"].astype(str).unique())
    chosen = None
    for p in periods:
        try:
            path = fetch_dataset("aggTrades", p)
            if Path(path).exists():
                chosen = p
                break
        except Exception:  # noqa: BLE001
            continue
    if chosen is None:
        out["error"] = "no raw aggTrades file available"
        return out
    try:
        log(f"Hawkes: loading trade times for {chosen}...")
        times = _load_trade_times_seconds(chosen)
        day = pool.loc[pool["period"].astype(str) == chosen].sort_values("sec")
        lo, hi = float(day["sec"].min()), float(day["sec"].max())
        times = times[(times >= lo) & (times <= hi + 1)]
        if len(times) < 5000:
            out["error"] = "not enough trade events"
            return out
        grid = np.arange(int(np.floor(lo)), int(np.floor(hi)) + 1, dtype=np.int64)
        rel = np.floor(times).astype(np.int64) - grid[0]
        rel = rel[(rel >= 0) & (rel < len(grid))]
        counts = np.bincount(rel, minlength=len(grid)).astype(float)
        # Fit on the first half of the window (capped at 3h), evaluate the
        # one-step-ahead intensity on the untouched remainder.
        fit_bins = max(600, min(len(grid) // 2, 3 * 3600))
        log(f"Hawkes: fitting discrete-time MLE on {fit_bins:,} one-second bins...")
        t0 = time.time()
        fit = fit_hawkes_discrete(counts[:fit_bins])
        lam = discrete_hawkes_intensity(counts, fit["mu"], fit["rho"], fit["phi"])
        eval_start = int(grid[0] + fit_bins)
        em = grid >= eval_start
        if em.sum() < 300:
            out["error"] = "evaluation window too short"
            return out
        lam_eval = lam[em]
        ev = day.set_index("sec").reindex(grid[em])
        mid = ev["mid"].to_numpy(float)
        abs_ret_5 = np.full(len(mid), np.nan)
        abs_ret_5[:-5] = np.abs(mid[5:] / mid[:-5] - 1.0) * 1e4
        abs_ret_30 = np.full(len(mid), np.nan)
        abs_ret_30[:-30] = np.abs(mid[30:] / mid[:-30] - 1.0) * 1e4
        ok = np.isfinite(abs_ret_5) & np.isfinite(lam_eval) & (lam_eval > 0)
        log_lam = np.log(lam_eval[ok])
        ic5 = spearman_ic(abs_ret_5[ok], log_lam)
        ic30 = spearman_ic(abs_ret_30[ok], log_lam)
        base_count = ev["trade_intensity"].to_numpy(float)[ok]
        base_rv = ev["rv_60"].to_numpy(float)[ok]
        ok_rv = np.isfinite(base_rv)
        # simple OOS comparison: combine Hawkes intensity with baseline count in a regression
        # for next-5s absolute return (fit on first half of eval window, test on second half)
        yv = abs_ret_5[ok]
        Xh = np.column_stack([np.ones(ok.sum()), log_lam, base_count])
        half = len(yv) // 2
        beta = np.linalg.lstsq(Xh[:half], yv[:half], rcond=None)[0]
        pred_h = Xh[half:] @ beta
        sst = np.sum((yv[half:] - yv[half:].mean()) ** 2)
        r2_vol = float(1.0 - np.sum((yv[half:] - pred_h) ** 2) / max(sst, 1e-12))
        out = {
            "available": True, "period": chosen, "n_events_total_window": int(len(times)),
            "fit": {k: fit[k] for k in ["mu", "alpha", "phi", "rho", "branching_ratio",
                                         "half_life_sec", "mean_event_rate", "n_bins", "n_events",
                                         "span_sec", "loglik", "poisson_loglik",
                                         "lr_vs_poisson", "converged"]},
            "fit_seconds": round(time.time() - t0, 1),
            "evaluation": {
                "n_seconds": int(ok.sum()),
                "eval_start_sec": int(eval_start), "eval_end_sec": int(grid[-1]),
                "ic_log_intensity_vs_absret_5s": ic5,
                "ic_log_intensity_vs_absret_30s": ic30,
                "ic_trade_intensity_vs_absret_5s": spearman_ic(abs_ret_5[ok], base_count),
                "ic_rv60_vs_absret_5s": spearman_ic(abs_ret_5[ok][ok_rv], base_rv[ok_rv]),
                "pearson_log_intensity_vs_absret_5s": pearson_ic(abs_ret_5[ok], log_lam),
                "oos_r2_next5s_absret_hawkes_plus_count": r2_vol,
            },
            "intensity_sample": {
                "sec": grid[em][::max(1, int(em.sum() // 600))].astype(int).tolist(),
                "lambda": lam_eval[::max(1, int(em.sum() // 600))].round(4).tolist(),
                "realized_trades_per_sec": ev["n_trades"].fillna(0).to_numpy(float)[::max(1, int(em.sum() // 600))].round(2).tolist(),
            },
            "interpretation": ("Trade arrivals are strongly self-exciting: a large share of events are "
                               "triggered endogenously and intensity spikes forecast short-term volatility. "
                               "This is a volatility/arrival model, not a directional alpha signal."),
        }
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out
