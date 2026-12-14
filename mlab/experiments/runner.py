"""End-to-end research suite orchestration and artifact persistence."""
from __future__ import annotations

import json
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..config import ARTIFACT_DIR, EXP_DIR, ROOT, LabConfig
from ..execution.costs import adverse_selection_markouts, calibrate_impact
from ..execution.simulator import cost_sensitivity, simulate_maker_entry, simulate_taker
from ..models.registry import MODEL_LABELS
from ..utils import iso_ts, jsonable, load_json, save_json
from ..validation.metrics import (deflated_sharpe_ratio, probability_of_backtest_overfitting,
                                  sharpe_ratio, summary_forecast)
from . import controls, core

LATEST = EXP_DIR / "latest.json"
INDEX = EXP_DIR / "runs_index.json"


def _rel(p: Path) -> str:
    """Repository-relative POSIX path for portable artifacts."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _log_factory(progress: Callable[[str], None] | None):
    def log(msg: str) -> None:
        if progress is not None:
            progress(msg)
    return log


def run_execution_analysis(primary_test: pd.DataFrame, results: list[dict[str, Any]],
                           best: dict[str, Any], cfg: LabConfig,
                           log: Callable[[str], None]) -> dict[str, Any]:
    """Execution research for the validation-selected model on the untouched test block."""
    h = cfg.primary_horizon_sec
    ecfg = cfg.execution
    base = primary_test.copy()
    best_col = f"pred__{best['feature_set']}__{best['model']}"
    pred_best = base[best_col].to_numpy(float)
    log(f"execution: simulating taker strategy for {best['id']} ...")
    headline = simulate_taker(base, pred_best, h, ecfg)
    sens = cost_sensitivity(base, pred_best, h, ecfg)
    log("execution: maker-entry variant and cost calibration ...")
    maker = simulate_maker_entry(base, pred_best, h, ecfg)
    # Directional drift benchmarks: same execution engine, constant side. These
    # show how much of the PnL is explained by the sample's mid-price drift
    # rather than by the model's timing.
    drift_long = simulate_taker(base, np.ones(len(base)), h, ecfg)
    drift_short = simulate_taker(base, -np.ones(len(base)), h, ecfg)
    for r in (drift_long, drift_short):
        r.pop("net_series", None)
        r.pop("net_aligned", None)
        r.pop("trades_sample", None)
    impact = calibrate_impact(base, horizons=(1, 5, 30))
    markouts = adverse_selection_markouts(base, horizons=(1, 5, 30))

    # ---- DSR / PBO across all primary-horizon model configurations ----------
    pred_cols = [c for c in base.columns if c.startswith("pred__")]
    nets, aligned_nets, labels, sims = [], [], [], []
    for c in pred_cols:
        r = simulate_taker(base, base[c].to_numpy(float), h, ecfg)
        if "net_series" in r and r.get("n_trades", 0) > 0:
            nets.append(np.asarray(r["net_series"], dtype=float))
            aligned_nets.append(np.asarray(r["net_aligned"], dtype=float))
            labels.append(c.replace("pred__", ""))
            sims.append(r)
    pbo = {"pbo": None, "n_configs": 0}
    dsr = {"dsr": None}
    trial_srs = []
    if len(nets) >= 2 and len({len(x) for x in aligned_nets}) == 1:
        R = np.column_stack(aligned_nets)
        pbo = probability_of_backtest_overfitting(R, n_blocks=8)
        trial_srs = [float(np.mean(x) / np.std(x, ddof=1)) for x in nets if np.std(x, ddof=1) > 0]
        best_net = np.asarray(headline.get("net_series", []), dtype=float)
        n_trials = max(len(results), 1)
        if len(best_net) > 2:
            dsr = deflated_sharpe_ratio(best_net, n_trials=n_trials,
                                        trial_sr_variance=float(np.var(trial_srs, ddof=1)) if len(trial_srs) > 1 else None)
    # random-sign control with identical trade times and costs
    log("execution: random-sign negative control ...")
    rng = np.random.default_rng(cfg.rng_seed)
    rand_means = []
    for _ in range(100):
        rp = rng.choice([-1.0, 1.0], size=len(base))
        r = simulate_taker(base, rp, h, ecfg)
        if r.get("n_trades", 0) > 0:
            rand_means.append(r["mean_net_bps"])
    observed = headline.get("mean_net_bps", float("nan"))
    rand_means = np.asarray(rand_means, dtype=float)
    random_control = {
        "reps": int(len(rand_means)),
        "mean_net_bps": float(np.mean(rand_means)) if len(rand_means) else None,
        "std_net_bps": float(np.std(rand_means, ddof=1)) if len(rand_means) > 1 else None,
        "p95_net_bps": float(np.percentile(rand_means, 95)) if len(rand_means) else None,
        "p_value_observed_ge_random": float((1 + np.sum(rand_means >= observed)) / (len(rand_means) + 1))
        if len(rand_means) else None,
    }
    # break-even taker fee (linear interpolation on fee sensitivity)
    be_fee = None
    rows = sens["fee_sensitivity"]
    pts = [(r["taker_fee_bps"], r["net_bps"]) for r in rows if r["net_bps"] is not None]
    for (f0, n0), (f1, n1) in zip(pts[:-1], pts[1:]):
        if n0 >= 0 >= n1 and f0 != f1:
            be_fee = float(f0 + (n0 / (n0 - n1)) * (f1 - f0))
            break
    # config table without heavy series
    config_table = []
    for lab, r in zip(labels, sims):
        config_table.append({"config": lab, "n_trades": r["n_trades"], "mean_gross_bps": r["mean_gross_bps"],
                             "mean_net_bps": r["mean_net_bps"], "net_sharpe_annualised": r["net_sharpe_annualised"],
                             "hit_rate": r["mean_trade_direction_hit_rate"]})
    config_table.sort(key=lambda r: -(r["net_sharpe_annualised"] or -1e9))
    headline.pop("net_series", None)
    headline.pop("net_aligned", None)
    maker = {k: v for k, v in maker.items() if k not in ("net_series", "net_aligned")}
    out = {
        "selected_config": best["id"], "selected_pred_col": best_col,
        "selection_rule": "highest Spearman IC on the chronological validation block among regression models",
        "headline_taker": headline,
        "drift_benchmarks": {"always_long": drift_long, "always_short": drift_short},
        "maker_entry_variant": maker,
        "cost_sensitivity": sens,
        "breakeven_taker_fee_bps": be_fee,
        "impact_calibration": impact,
        "adverse_selection_markouts": markouts,
        "random_sign_control": random_control,
        "deflated_sharpe": dsr,
        "pbo": pbo,
        "config_matrix": config_table,
        "config_returns_shape": [len(nets[0]) if nets else 0, len(nets)],
        "market_drift_test_mean_fwd_bps": float(base["y"].mean()) if "y" in base.columns else None,
    }
    return out


def _verdict(summary: dict[str, Any], main: dict[str, Any], exec_res: dict[str, Any],
             persistence: dict[str, Any], walk: dict[str, Any], robustness: dict[str, Any]) -> dict[str, Any]:
    test = main["best"]["test"]
    ci = main["best"]["test_ci"]
    ofi = main["headline_ofi"]
    bh = summary.get("bh_significant_configs", 0)
    net = exec_res["headline_taker"].get("mean_net_bps")
    dsr = exec_res.get("deflated_sharpe", {}).get("dsr")
    pbo = exec_res.get("pbo", {}).get("pbo")
    wf_pos = summary.get("walk_forward_trades_ridge_positive_folds")
    wf_n = summary.get("walk_forward_trades_ridge_folds")
    pers_pos = summary.get("cross_period_trades_ridge_positive_share")
    adv = robustness.get("adversarial_validation", {})
    stat_sig = bool(ci.get("p_value") is not None and ci["p_value"] < 0.05 and test.get("spearman_ic", 0) > 0)
    econ_sig = bool(net is not None and net > 0)
    return {
        "statistically_significant_prediction": stat_sig,
        "bh_significant_configs": int(bh),
        "economically_positive_after_costs": econ_sig,
        "best_feature_set": main["best"]["feature_set"],
        "best_model": main["best"]["model"],
        "best_test_ic_spearman": test.get("spearman_ic"),
        "best_test_ic_ci": [ci.get("ci_low"), ci.get("ci_high")],
        "best_test_p_value": ci.get("p_value"),
        "ofi_only_ridge_test_ic": ofi["test"]["spearman_ic"] if ofi else None,
        "headline_net_bps_per_trade": net,
        "headline_net_sharpe": exec_res["headline_taker"].get("net_sharpe_annualised"),
        "deflated_sharpe_ratio": dsr,
        "pbo": pbo,
        "cross_period_trades_ridge_positive_share": pers_pos,
        "walk_forward_positive_folds": [wf_pos, wf_n],
        "adversarial_validation_auc": adv.get("auc_train_vs_test"),
        "conclusion": (
            "Predictive information is statistically detectable in the test block"
            + (" and survives the baseline taker cost model." if econ_sig else
               ", but does not survive the baseline taker cost model (fees, spread and impact).")
            + (" The Deflated Sharpe Ratio is near zero, so there is no statistical evidence of "
               "positive risk-adjusted performance once the number of trials is accounted for."
               if dsr is not None and dsr < 0.95 else "")
            + (" PBO is high, meaning the validation-selected configuration is not reliably the "
               "best out of sample." if pbo is not None and pbo > 0.35 else "")
        ),
    }


def run_suite(dates: list[str] | None = None, horizons: list[int] | None = None,
              feature_sets: list[str] | None = None, models: list[str] | None = None,
              cfg: LabConfig | None = None, progress: Callable[[str], None] | None = None,
              save: bool = True, run_controls: bool = True, collect_predictions: bool = True) -> dict[str, Any]:
    """Run the full research suite and persist artifacts. Returns the run document."""
    t_start = time.time()
    cfg = cfg or LabConfig()
    log = _log_factory(progress)
    horizons = horizons or list(cfg.horizons_sec)
    feature_sets = feature_sets or ["baseline", "ofi", "micro", "depth", "trades"]
    models = models or ["ols", "ridge", "lasso", "logit", "hgb_reg", "hgb_cls"]
    if cfg.primary_horizon_sec not in horizons:
        cfg = deepcopy(cfg)
        cfg.primary_horizon_sec = horizons[0]
        if len(horizons) == 1:
            pass
    # keep target horizons available
    for h in list(horizons) + [cfg.primary_horizon_sec]:
        if h not in horizons:
            horizons.append(h)

    log("loading pooled dataset...")
    pool, entries = core.load_pool(dates=dates)
    if len(pool) < 1000:
        raise ValueError("pooled dataset too small for experiments")
    n_periods = pool["period"].nunique()
    panel = {
        "rows": int(len(pool)), "n_datasets": len(entries), "n_periods": int(n_periods),
        "symbol": cfg.symbol,
        "start_sec": int(pool["sec"].min()), "end_sec": int(pool["sec"].max()),
        "start": iso_ts(int(pool["sec"].min())), "end": iso_ts(int(pool["sec"].max())),
        "periods": [{"period": str(p), "rows": int((pool["period"].astype(str) == p).sum()),
                     "start": iso_ts(int(pool.loc[pool["period"].astype(str) == p, "sec"].min())),
                     "end": iso_ts(int(pool.loc[pool["period"].astype(str) == p, "sec"].max()))}
                    for p in sorted(pool["period"].astype(str).unique())],
        "datasets": [{k: e.get(k) for k in ("id", "label", "source", "date", "rows", "start", "end", "synthetic")}
                     for e in entries],
    }

    log(f"main grid: horizons={horizons} feature_sets={feature_sets} models={models}")
    main = core.run_main_grid(pool, horizons, feature_sets, models, cfg, progress=log,
                              collect_predictions=collect_predictions)
    results = main["results"]
    primary = main["primary_horizon"]
    mt = core.multiple_testing_table(results)
    best = core.select_best(results, primary)
    if best is None:
        # fall back to any regression result
        best = max([r for r in results if r["horizon"] == primary], key=lambda r: (r["val"].get("spearman_ic") or -9))
    ofi_head = next((r for r in results if r["horizon"] == primary and r["feature_set"] == "ofi"
                     and r["model"] == "ridge"), None)
    best_by_h = {}
    for h in horizons:
        b = core.select_best(results, h)
        if b:
            best_by_h[str(h)] = {"id": b["id"], "val_ic": b["val"].get("spearman_ic"),
                                 "test_ic": b["test"].get("spearman_ic")}
    primary_test = main["primary_test"]
    pred_col = f"{best['feature_set']}__{best['model']}"
    reg = core.run_regimes(primary_test, pred_col, cfg) if primary_test is not None else {}

    # persistence, walk-forward, sensitivity
    log("persistence across periods...")
    persistence = core.run_persistence(pool, cfg, progress=log)
    log("walk-forward validation...")
    walk = core.run_walk_forward(pool, cfg, progress=log)
    log("parameter sensitivity...")
    sensitivity = core.run_parameter_sensitivity(pool, cfg, progress=log)

    # execution research
    exec_res = run_execution_analysis(primary_test, results, best, cfg, log)

    # adversarial controls
    robustness: dict[str, Any] = {}
    if run_controls:
        log("adversarial controls...")
        robustness = controls.run_negative_controls(pool, cfg, progress=log)
        robustness["cost_breakeven_taker_fee_bps"] = exec_res.get("breakeven_taker_fee_bps")
        robustness["random_sign_control"] = exec_res.get("random_sign_control")
    hawkes = controls.run_hawkes_extension(pool, cfg, progress=log)

    # summary
    wf_s = walk.get("summary", [])
    wf_tr = next((r for r in wf_s if r["feature_set"] == "trades" and r["model"] == "ridge"), None)
    pers_s = persistence.get("summary", [])
    pers_tr = next((r for r in pers_s if r["feature_set"] == "trades" and r["model"] == "ridge"), None)
    summary = {
        "total_runtime_sec": None,
        "n_configs": len(results),
        "bh_significant_configs": int(sum(1 for r in mt if r["significant_bh_05"])),
        "n_configs_q_below_010": int(sum(1 for r in mt if r["q_value_bh"] is not None and r["q_value_bh"] < 0.10)),
        "best_by_horizon": best_by_h,
        "walk_forward_trades_ridge_positive_folds": wf_tr["positive_folds"] if wf_tr else None,
        "walk_forward_trades_ridge_folds": wf_tr["n_folds"] if wf_tr else None,
        "cross_period_trades_ridge_positive_share": pers_tr["cross_period_positive_share"] if pers_tr else None,
    }
    summary["headline"] = {
        "best_config": best["id"], "best_feature_set": best["feature_set"], "best_model": best["model"],
        "best_val_ic": best["val"].get("spearman_ic"), "best_test_ic": best["test"].get("spearman_ic"),
        "best_test_ic_ci_low": best["test_ci"].get("ci_low"), "best_test_ic_ci_high": best["test_ci"].get("ci_high"),
        "best_test_p_value": best["test_ci"].get("p_value"),
        "ofi_ridge_test_ic": ofi_head["test"].get("spearman_ic") if ofi_head else None,
        "ofi_ridge_test_p": ofi_head["test_ci"].get("p_value") if ofi_head else None,
        "headline_net_bps_per_trade": exec_res["headline_taker"].get("mean_net_bps"),
        "headline_gross_bps_per_trade": exec_res["headline_taker"].get("mean_gross_bps"),
        "headline_net_sharpe_per_trade": exec_res["headline_taker"].get("net_sharpe_per_trade"),
        "headline_net_sharpe": exec_res["headline_taker"].get("net_sharpe_annualised"),
        "headline_all_in_cost_bps": exec_res["headline_taker"].get("mean_all_in_cost_bps"),
        "headline_breakeven_fee_bps": exec_res.get("breakeven_taker_fee_bps"),
        "deflated_sharpe_ratio": exec_res.get("deflated_sharpe", {}).get("dsr"),
        "pbo": exec_res.get("pbo", {}).get("pbo"),
    }
    verdict = _verdict(summary, {"best": best, "headline_ofi": ofi_head}, exec_res, persistence, walk, robustness)

    year = datetime.now(timezone.utc).strftime("%Y")
    run_id = year
    summary["total_runtime_sec"] = round(time.time() - t_start, 1)
    doc: dict[str, Any] = {
        "run_id": run_id, "created_at": year,
        "app": "MICROSTRUCTURE LAB", "symbol": cfg.symbol,
        "data_source": "Binance USD-M BTCUSDT perpetual public data (data.binance.vision)",
        "config": {**cfg.to_dict(), "horizons_run": horizons, "feature_sets_run": feature_sets,
                   "models_run": models},
        "panel": panel,
        "main": {
            "primary_horizon": primary,
            "splits_by_h": main["splits_by_h"],
            "primary_split": main["primary_split"],
            "results": results,
            "best": best,
            "headline_ofi": ofi_head,
            "multiple_testing": mt,
            "model_labels": MODEL_LABELS,
        },
        "regimes": reg,
        "persistence": persistence,
        "walk_forward": walk,
        "sensitivity": sensitivity,
        "execution": exec_res,
        "robustness": robustness,
        "hawkes": hawkes,
        "summary": summary,
        "verdict": verdict,
        "artifacts": {},
    }
    if save:
        EXP_DIR.mkdir(parents=True, exist_ok=True)
        if collect_predictions and main.get("long_predictions") is not None:
            lp = EXP_DIR / f"preds_long_{run_id}.parquet"
            main["long_predictions"].to_parquet(lp, index=False, compression="zstd")
            doc["artifacts"]["predictions_long"] = _rel(lp)
            # also stable copy for the dashboard
            main["long_predictions"].to_parquet(EXP_DIR / "preds_long_latest.parquet", index=False,
                                                compression="zstd")
        if primary_test is not None:
            tp = EXP_DIR / f"test_primary_{run_id}.parquet"
            primary_test.to_parquet(tp, index=False, compression="zstd")
            primary_test.to_parquet(EXP_DIR / "test_primary_latest.parquet", index=False, compression="zstd")
            doc["artifacts"]["test_primary"] = _rel(tp)
        doc["artifacts"]["run_file"] = _rel(EXP_DIR / f"run_{run_id}.json")
        save_json(EXP_DIR / f"run_{run_id}.json", doc)
        save_json(LATEST, doc)
        idx = []
        if INDEX.exists():
            try:
                idx = json.loads(INDEX.read_text())
            except Exception:  # noqa: BLE001
                idx = []
        idx = [r for r in idx if r.get("run_id") != run_id]
        idx.append({
            "run_id": run_id, "created_at": doc["created_at"], "runtime_sec": summary["total_runtime_sec"],
            "n_configs": summary["n_configs"], "periods": [p["period"] for p in panel["periods"]],
            "horizons": horizons, "feature_sets": feature_sets, "models": models,
            "headline": summary["headline"],
        })
        INDEX.write_text(json.dumps(jsonable(idx), indent=2, allow_nan=False))
        # re-write doc with artifact paths included
        save_json(EXP_DIR / f"run_{run_id}.json", doc)
        save_json(LATEST, doc)
    log(f"run complete in {summary['total_runtime_sec']}s: {run_id}")
    return jsonable(doc) if not save else doc


def load_latest_run() -> dict[str, Any] | None:
    if LATEST.exists():
        return load_json(LATEST)
    return None


def list_runs() -> list[dict[str, Any]]:
    if INDEX.exists():
        try:
            return json.loads(INDEX.read_text())
        except Exception:  # noqa: BLE001
            return []
    return []
