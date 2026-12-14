"""Core experiment routines: pooled main grid, persistence, regimes, walk-forward."""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from ..config import LabConfig
from ..data.manifest import list_datasets, resolve_path
from ..micro.features import FEATURE_SETS, HORIZONS_ALL, TRADE_FEATURES, WARMUP_SEC
from ..models.registry import (CLASSIFICATION_MODELS, MODEL_LABELS, fit_model, task_of)
from ..validation.metrics import (block_bootstrap_ic, probability_of_backtest_overfitting,
                                  sharpe_ratio, summary_forecast, deflated_sharpe_ratio)
from ..validation.splits import (assert_no_leakage, leave_one_period_out,
                                 purged_chronological_split, walk_forward_splits)

RAW_BAR_COLS = ["sec", "bid", "ask", "mid", "bid_qty", "ask_qty", "spread", "rel_spread_bps",
                "microprice", "quote_age", "trade_vwap", "buy_qty", "sell_qty", "n_trades",
                "trade_qty", "trade_notional", "trade_low", "trade_high", "depth_age",
                "log_depth"]


def load_pool(dates: list[str] | None = None, include_synthetic: bool = False,
              include_uploaded: bool = True) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load registered bar datasets into one chronologically ordered panel."""
    entries = []
    for e in list_datasets():
        if e.get("kind") != "bars":
            continue
        if not include_synthetic and e.get("synthetic"):
            continue
        if not include_uploaded and e.get("origin") == "upload":
            continue
        if dates is not None and e.get("date") not in dates and e.get("id") not in dates:
            continue
        entries.append(e)
    if not entries:
        raise FileNotFoundError("no bar datasets registered; build or import data first")
    frames = []
    for e in entries:
        p = resolve_path(e)
        df = pd.read_parquet(p)
        df["period"] = e.get("date") or e.get("id")
        df["dataset_id"] = e["id"]
        frames.append(df)
    pool = pd.concat(frames, ignore_index=True, sort=False)
    pool = pool.sort_values("sec", kind="stable").drop_duplicates("sec", keep="last").reset_index(drop=True)
    for c in TRADE_FEATURES:
        if c not in pool.columns:
            pool[c] = 0.0
        pool[c] = pd.to_numeric(pool[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for c in RAW_BAR_COLS + [f"fwd_ret_{h}" for h in HORIZONS_ALL] + [f"fwd_sign_{h}" for h in HORIZONS_ALL]:
        if c not in pool.columns:
            pool[c] = np.nan
    for c in ["buy_qty", "sell_qty", "n_trades", "trade_qty", "trade_notional"]:
        pool[c] = pool[c].fillna(0.0)
    pool["sec"] = pool["sec"].astype(np.int64)
    return pool, entries


def _take(X: np.ndarray, y: np.ndarray, mask: np.ndarray):
    m = mask & np.isfinite(y)
    return X[m], y[m], np.flatnonzero(m)


def fit_score(frame: pd.DataFrame, train_mask: np.ndarray, val_mask: np.ndarray | None,
              test_mask: np.ndarray, horizon: int, feature_set: str, model: str,
              seed: int = 42, tune: bool = True):
    """Fit one model on train (tune on val) and score val/test. Returns a bundle."""
    cols = FEATURE_SETS[feature_set]
    y_all = frame[f"fwd_ret_{horizon}"].to_numpy(float)
    X_all = frame[cols].to_numpy(float)
    Xtr, ytr, itr = _take(X_all, y_all, train_mask)
    Xte, yte, ite = _take(X_all, y_all, test_mask)
    if val_mask is not None and val_mask.any():
        Xva, yva, iva = _take(X_all, y_all, val_mask)
    else:
        Xva, yva, iva = np.empty((0, len(cols))), np.empty(0), np.empty(0, dtype=int)
    fitted = fit_model(model, Xtr, ytr, Xva if len(Xva) else None, yva if len(yva) else None,
                       features=cols, seed=seed, tune=tune and len(Xva) > 0)
    pv = fitted.predict(Xva) if len(Xva) else np.empty(0)
    pt = fitted.predict(Xte)
    return {"fitted": fitted, "pv": pv, "pt": pt, "yv": yva, "yt": yte,
            "itr": itr, "iva": iva, "ite": ite, "cols": cols}


def _importance(fitted, X_test: np.ndarray, y_test: np.ndarray, cols: list[str],
                seed: int) -> dict[str, Any] | None:
    coefs = fitted.linear_coefficients()
    if coefs is not None:
        items = sorted(coefs.items(), key=lambda kv: -abs(kv[1]))
        return {"kind": "standardized_coefficient", "values": [{"feature": k, "value": float(v)} for k, v in items]}
    try:
        n = min(len(X_test), 2500)
        if n < 50:
            return None
        pi = permutation_importance(fitted.estimator, X_test[:n], y_test[:n], n_repeats=2,
                                    random_state=seed, scoring="neg_mean_squared_error")
        order = np.argsort(-pi.importances_mean)
        return {"kind": "permutation_importance_mse",
                "values": [{"feature": cols[i], "value": float(pi.importances_mean[i])} for i in order]}
    except Exception:  # noqa: BLE001
        return None


def run_main_grid(pool: pd.DataFrame, horizons: list[int], feature_sets: list[str],
                  models: list[str], cfg: LabConfig, progress: Callable[[str], None] | None = None,
                  collect_predictions: bool = True) -> dict[str, Any]:
    """Chronological pooled train/validation/test experiment across the full grid."""
    log = progress or (lambda *_: None)
    results: list[dict[str, Any]] = []
    long_frames: list[pd.DataFrame] = []
    primary = cfg.primary_horizon_sec if cfg.primary_horizon_sec in horizons else horizons[0]
    primary_preds: dict[str, np.ndarray] = {}
    primary_test: pd.DataFrame | None = None
    primary_split: dict[str, Any] | None = None
    splits_by_h: dict[int, dict[str, Any]] = {}

    for h in horizons:
        sub = pool.loc[np.isfinite(pool[f"fwd_ret_{h}"])].reset_index(drop=True)
        ts = sub["sec"].to_numpy(float)
        masks = purged_chronological_split(ts, cfg.train_frac, cfg.val_frac, h, cfg.embargo_sec)
        splits_by_h[h] = masks.summary(ts)
        primary_test_idx = None
        for fs in feature_sets:
            for model in models:
                t0 = time.time()
                b = fit_score(sub, masks.train, masks.val, masks.test, h, fs, model,
                              seed=cfg.rng_seed, tune=True)
                val_metrics = summary_forecast(b["yv"], b["pv"]) if len(b["yv"]) else {}
                test_metrics = summary_forecast(b["yt"], b["pt"])
                boot = block_bootstrap_ic(b["yt"], b["pt"], block_len=cfg.block_len_sec,
                                          reps=cfg.bootstrap_reps, seed=cfg.rng_seed, method="spearman")
                model_task = task_of(model)
                res = {
                    "id": f"{fs}|{model}|h{h}", "horizon": h, "feature_set": fs, "model": model,
                    "model_label": MODEL_LABELS[model], "score_type": "bps" if model_task == "regression" else "log_odds",
                    "n_features": len(b["cols"]), "best_params": b["fitted"].best_params,
                    "n_train": int(len(b["itr"])), "n_val": int(len(b["iva"])), "n_test": int(len(b["ite"])),
                    "val": val_metrics, "test": test_metrics,
                    "test_ci": boot,
                    "fit_seconds": round(time.time() - t0, 2),
                }
                if h == primary and model in ("ridge", "hgb_reg") and fs in ("ofi", "trades"):
                    imp = _importance(b["fitted"], sub[FEATURE_SETS[fs]].to_numpy(float)[b["ite"]],
                                      b["yt"], b["cols"], cfg.rng_seed)
                    if imp:
                        res["importance"] = imp
                results.append(res)
                log(f"h={h:>3}s {fs:8s} {model:8s} valIC={val_metrics.get('spearman_ic', float('nan')):+.4f} "
                    f"testIC={test_metrics.get('spearman_ic', float('nan')):+.4f} ({time.time()-t0:.1f}s)")
                if collect_predictions:
                    long_frames.append(pd.DataFrame({
                        "horizon": np.full(len(b["ite"]), h, dtype=np.int16),
                        "feature_set": fs, "model": model,
                        "sec": sub["sec"].to_numpy(np.int64)[b["ite"]],
                        "period": sub["period"].astype(str).to_numpy()[b["ite"]],
                        "y": b["yt"].astype(np.float32), "pred": b["pt"].astype(np.float32),
                    }))
                if h == primary:
                    if primary_test_idx is None:
                        primary_test_idx = b["ite"]
                    assert np.array_equal(primary_test_idx, b["ite"])
                    if model_task == "regression" or True:
                        primary_preds[f"{fs}__{model}"] = b["pt"].astype(float)
        if h == primary:
            primary_split = masks.summary(ts)
            keep_cols = [c for c in (["sec", "datetime", "period", "mid", "bid", "ask", "bid_qty", "ask_qty",
                                      "spread", "rel_spread_bps", "microprice", "quote_age", "trade_vwap",
                                      "buy_qty", "sell_qty", "buy_notional", "sell_notional",
                                      "n_trades", "trade_qty", "trade_notional",
                                      "trade_low", "trade_high", "depth_age", "log_depth", "log_depth_1", "rv_60",
                                      "ofi_norm", "ofi_roll30", "tfi_roll30", "depth_imb_1", "qimb"]
                                     + FEATURE_SETS["trades"] + [f"fwd_ret_{primary}"])
                         if c in sub.columns]
            keep_cols = list(dict.fromkeys(keep_cols))
            primary_test = sub.iloc[primary_test_idx][keep_cols].reset_index(drop=True)
            primary_test = primary_test.rename(columns={f"fwd_ret_{primary}": "y"})
            for k, v in primary_preds.items():
                primary_test[f"pred__{k}"] = v

    return {"results": results, "primary_horizon": primary, "primary_split": primary_split,
            "splits_by_h": splits_by_h, "primary_test": primary_test,
            "long_predictions": pd.concat(long_frames, ignore_index=True) if long_frames else None}


def multiple_testing_table(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Benjamini-Hochberg q-values for all test IC p-values in the main grid."""
    p = np.array([r["test_ci"]["p_value"] if r["test_ci"]["p_value"] is not None else np.nan
                  for r in results], dtype=float)
    q = np.full_like(p, np.nan)
    m = np.isfinite(p)
    if m.sum() > 0:
        pv = p[m]
        order = np.argsort(pv)
        ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        qv = np.empty_like(ranked)
        qv[order] = np.minimum(ranked, 1.0)
        q[m] = qv
    out = []
    for r, pi, qi in zip(results, p, q):
        out.append({"id": r["id"], "horizon": r["horizon"], "feature_set": r["feature_set"],
                    "model": r["model"], "p_value": float(pi) if np.isfinite(pi) else None,
                    "q_value_bh": float(qi) if np.isfinite(qi) else None,
                    "significant_bh_05": bool(np.isfinite(qi) and qi < 0.05)})
    return out


def select_best(results: list[dict[str, Any]], horizon: int) -> dict[str, Any] | None:
    """Select the regression config with highest validation Spearman IC (test untouched)."""
    cands = [r for r in results if r["horizon"] == horizon and r["model"] in ("ols", "ridge", "lasso", "hgb_reg")
             and r.get("val", {}).get("spearman_ic") is not None]
    if not cands:
        return None
    return max(cands, key=lambda r: (r["val"]["spearman_ic"], -r["n_features"]))


def run_regimes(primary_test: pd.DataFrame, pred_col: str, cfg: LabConfig) -> dict[str, Any]:
    """Conditional performance by volatility, depth, period and OFI sign regimes."""
    df = primary_test.copy()
    y = df["y"].to_numpy(float)
    p = df[f"pred__{pred_col}"].to_numpy(float)
    out: dict[str, Any] = {"pred_col": pred_col, "by": {}}
    ts = df["sec"].to_numpy(float)

    def table_for(labels: np.ndarray, order: list[str]) -> list[dict[str, Any]]:
        rows = []
        for lab in order:
            m = (labels == lab) & np.isfinite(y) & np.isfinite(p)
            if m.sum() < 30:
                continue
            boot = block_bootstrap_ic(y[m], p[m], block_len=min(cfg.block_len_sec, max(10, m.sum() // 4)),
                                      reps=cfg.bootstrap_reps, seed=cfg.rng_seed, method="spearman")
            sm = summary_forecast(y[m], p[m])
            rows.append({"regime": lab, "n": int(m.sum()), "mean_target_bps": float(np.mean(y[m])),
                         "ic_spearman": sm["spearman_ic"], "ic_pearson": sm["pearson_ic"],
                         "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                         "p_value": boot["p_value"], "direction_accuracy": sm["direction_accuracy"],
                         "long_short_spread_bps": sm["long_short_spread_bps"]})
        return rows

    # volatility regimes (terciles of rv_60, computed on the test block)
    if "rv_60" in df.columns and df["rv_60"].notna().mean() > 0.9:
        q = pd.qcut(df["rv_60"].rank(method="first"), 3,
                    labels=["low_vol", "mid_vol", "high_vol"], duplicates="drop")
        out["by"]["volatility"] = table_for(q.astype(str).to_numpy(), ["low_vol", "mid_vol", "high_vol"])
    # depth regimes (terciles of log_depth_1; zeros -> unavailable)
    if "log_depth_1" in df.columns and (df["log_depth_1"] > 0).mean() > 0.5:
        sub = df["log_depth_1"].where(df["log_depth_1"] > 0).rank(method="first")
        q = pd.qcut(sub, 3, labels=["thin_book", "mid_depth", "deep_book"], duplicates="drop")
        out["by"]["depth"] = table_for(q.astype(str).to_numpy(), ["thin_book", "mid_depth", "deep_book"])
    # periods
    if "period" in df.columns:
        periods = sorted(df["period"].astype(str).unique().tolist())
        out["by"]["period"] = table_for(df["period"].astype(str).to_numpy(), periods)
    # spread regimes (terciles of relative spread)
    if "rel_spread_bps" in df.columns:
        q = pd.qcut(df["rel_spread_bps"].rank(method="first"), 3,
                    labels=["tight_spread", "mid_spread", "wide_spread"], duplicates="drop")
        out["by"]["spread"] = table_for(q.astype(str).to_numpy(), ["tight_spread", "mid_spread", "wide_spread"])
    return out


def run_persistence(pool: pd.DataFrame, cfg: LabConfig,
                    progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """H6: persistence within each trading day and across expanding historical periods."""
    log = progress or (lambda *_: None)
    h = cfg.primary_horizon_sec
    feature_sets = ["baseline", "ofi", "trades"]
    models = ["ridge", "hgb_reg"]
    within_rows = []
    for period in sorted(pool["period"].astype(str).unique()):
        day = pool.loc[(pool["period"].astype(str) == period) & np.isfinite(pool[f"fwd_ret_{h}"])].reset_index(drop=True)
        if len(day) < 500:
            continue
        try:
            m = purged_chronological_split(day["sec"].to_numpy(float), 0.60, 0.10, h, cfg.embargo_sec)
        except ValueError:
            continue
        for fs in feature_sets:
            for model in models:
                b = fit_score(day, m.train, m.val, m.test, h, fs, model, seed=cfg.rng_seed, tune=True)
                sm = summary_forecast(b["yt"], b["pt"])
                boot = block_bootstrap_ic(b["yt"], b["pt"], block_len=min(60, max(10, len(b["yt"]) // 10)),
                                          reps=min(cfg.bootstrap_reps, 300), seed=cfg.rng_seed)
                within_rows.append({"period": period, "feature_set": fs, "model": model,
                                    "n_train": int(len(b["itr"])), "n_test": int(len(b["ite"])),
                                    "ic_spearman": sm["spearman_ic"], "p_value": boot["p_value"],
                                    "direction_accuracy": sm["direction_accuracy"]})
                log(f"within {period} {fs:8s} {model:7s} testIC={sm['spearman_ic']:+.4f}")
    # expanding-period OOS
    cross_rows = []
    periods = sorted(pool["period"].astype(str).unique())
    # order periods by first timestamp
    periods = sorted(periods, key=lambda p: pool.loc[pool["period"].astype(str) == p, "sec"].min())
    for i in range(1, len(periods)):
        p = periods[i]
        test = pool["period"].astype(str) == p
        train = pool["period"].astype(str).isin(periods[:i])
        if train.sum() < 500 or test.sum() < 100:
            continue
        for fs in feature_sets:
            for model in models:
                b = fit_score(pool, train.to_numpy(), None, test.to_numpy(), h, fs, model,
                              seed=cfg.rng_seed, tune=False)
                sm = summary_forecast(b["yt"], b["pt"])
                boot = block_bootstrap_ic(b["yt"], b["pt"], block_len=min(60, max(10, len(b["yt"]) // 10)),
                                          reps=min(cfg.bootstrap_reps, 300), seed=cfg.rng_seed)
                cross_rows.append({"test_period": p, "train_periods": ",".join(periods[:i]),
                                   "feature_set": fs, "model": model, "n_train": int(len(b["itr"])),
                                   "n_test": int(len(b["ite"])), "ic_spearman": sm["spearman_ic"],
                                   "p_value": boot["p_value"], "direction_accuracy": sm["direction_accuracy"]})
                log(f"cross {periods[:i]} -> {p} {fs:8s} {model:7s} testIC={sm['spearman_ic']:+.4f}")
    # sign consistency summary
    summary_rows = []
    for fs in feature_sets:
        for model in models:
            vals = [r["ic_spearman"] for r in cross_rows if r["feature_set"] == fs and r["model"] == model
                    and r["ic_spearman"] is not None]
            wvals = [r["ic_spearman"] for r in within_rows if r["feature_set"] == fs and r["model"] == model
                     and r["ic_spearman"] is not None]
            summary_rows.append({
                "feature_set": fs, "model": model,
                "within_period_mean_ic": float(np.mean(wvals)) if wvals else None,
                "within_period_positive_share": float(np.mean(np.array(wvals) > 0)) if wvals else None,
                "within_period_n": len(wvals),
                "cross_period_mean_ic": float(np.mean(vals)) if vals else None,
                "cross_period_positive_share": float(np.mean(np.array(vals) > 0)) if vals else None,
                "cross_period_n": len(vals),
            })
    return {"horizon": h, "within_period": within_rows, "cross_period": cross_rows,
            "summary": summary_rows}


def run_walk_forward(pool: pd.DataFrame, cfg: LabConfig,
                     progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Expanding-window walk-forward validation on the pooled timeline."""
    log = progress or (lambda *_: None)
    h = cfg.primary_horizon_sec
    sub = pool.loc[np.isfinite(pool[f"fwd_ret_{h}"])].reset_index(drop=True)
    ts = sub["sec"].to_numpy(float)
    folds = walk_forward_splits(ts, n_folds=cfg.n_walk_forward_folds, horizon=h,
                                embargo=cfg.embargo_sec, initial_train_frac=0.4)
    rows = []
    for k, f in enumerate(folds, start=1):
        assert_no_leakage(ts[f.train], ts[f.test], h, cfg.embargo_sec)
        for fs in ["baseline", "ofi", "trades"]:
            for model in ["ridge", "hgb_reg"]:
                b = fit_score(sub, f.train, None, f.test, h, fs, model, seed=cfg.rng_seed, tune=False)
                sm = summary_forecast(b["yt"], b["pt"])
                boot = block_bootstrap_ic(b["yt"], b["pt"], block_len=min(60, max(10, len(b["yt"]) // 10)),
                                          reps=min(cfg.bootstrap_reps, 300), seed=cfg.rng_seed)
                rows.append({"fold": k, "train_end_sec": int(ts[f.train].max()),
                             "test_start_sec": int(ts[f.test].min()), "test_end_sec": int(ts[f.test].max()),
                             "n_train": int(f.train.sum()), "n_test": int(len(b["yt"])),
                             "feature_set": fs, "model": model, "ic_spearman": sm["spearman_ic"],
                             "direction_accuracy": sm["direction_accuracy"],
                             "p_value": boot["p_value"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"]})
                log(f"WF fold {k} {fs:8s} {model:7s} testIC={sm['spearman_ic']:+.4f}")
    summary = []
    for fs in ["baseline", "ofi", "trades"]:
        for model in ["ridge", "hgb_reg"]:
            v = [r["ic_spearman"] for r in rows if r["feature_set"] == fs and r["model"] == model
                 and r["ic_spearman"] is not None]
            summary.append({"feature_set": fs, "model": model, "mean_ic": float(np.mean(v)) if v else None,
                            "std_ic": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                            "positive_folds": int(np.sum(np.array(v) > 0)) if v else 0,
                            "n_folds": len(v)})
    return {"horizon": h, "folds": rows, "summary": summary}


def run_parameter_sensitivity(pool: pd.DataFrame, cfg: LabConfig,
                              progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """IC across prediction horizons and OFI aggregation windows (same purged protocol)."""
    log = progress or (lambda *_: None)
    horizon_rows = []
    for h in HORIZONS_ALL:
        sub = pool.loc[np.isfinite(pool[f"fwd_ret_{h}"])].reset_index(drop=True)
        if len(sub) < 500:
            continue
        m = purged_chronological_split(sub["sec"].to_numpy(float), cfg.train_frac, cfg.val_frac, h, cfg.embargo_sec)
        for fs in ["ofi", "trades"]:
            b = fit_score(sub, m.train, m.val, m.test, h, fs, "ridge", seed=cfg.rng_seed, tune=False)
            sm = summary_forecast(b["yt"], b["pt"])
            boot = block_bootstrap_ic(b["yt"], b["pt"], block_len=min(cfg.block_len_sec, max(10, len(b["yt"]) // 20)),
                                      reps=min(cfg.bootstrap_reps, 300), seed=cfg.rng_seed)
            horizon_rows.append({"horizon_sec": h, "feature_set": fs, "model": "ridge",
                                 "ic_spearman": sm["spearman_ic"], "ci_low": boot["ci_low"],
                                 "ci_high": boot["ci_high"], "p_value": boot["p_value"],
                                 "direction_accuracy": sm["direction_accuracy"],
                                 "long_short_spread_bps": sm["long_short_spread_bps"], "n_test": int(len(b["yt"]))})
            log(f"sensitivity h={h} {fs:6s} IC={sm['spearman_ic']:+.4f}")
    # OFI window sensitivity at the primary horizon
    h = cfg.primary_horizon_sec
    sub = pool.loc[np.isfinite(pool[f"fwd_ret_{h}"])].reset_index(drop=True)
    m = purged_chronological_split(sub["sec"].to_numpy(float), cfg.train_frac, cfg.val_frac, h, cfg.embargo_sec)
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    window_rows = []
    ofi = sub["ofi_norm"].groupby(sub["period"]).transform(lambda s: s.fillna(0.0))
    for w in [1, 5, 15, 30, 60]:
        Xw = ofi.groupby(sub["period"]).transform(lambda s: s.rolling(w, min_periods=1).sum()).to_numpy(float).reshape(-1, 1)
        y = sub[f"fwd_ret_{h}"].to_numpy(float)
        good = np.isfinite(y)
        tr = m.train & good
        te = m.test & good
        sc = StandardScaler().fit(Xw[tr])
        mdl = Ridge(alpha=1.0).fit(sc.transform(Xw[tr]), y[tr])
        pred = mdl.predict(sc.transform(Xw[te]))
        sm = summary_forecast(y[te], pred)
        boot = block_bootstrap_ic(y[te], pred, block_len=min(cfg.block_len_sec, max(10, te.sum() // 20)),
                                  reps=min(cfg.bootstrap_reps, 300), seed=cfg.rng_seed)
        window_rows.append({"ofi_window_sec": w, "ic_spearman": sm["spearman_ic"],
                            "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "p_value": boot["p_value"],
                            "direction_accuracy": sm["direction_accuracy"]})
    return {"horizon_sensitivity": horizon_rows, "ofi_window_sensitivity": window_rows}
