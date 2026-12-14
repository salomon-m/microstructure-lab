"""Static figures (matplotlib) for the research report and dashboard exports."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import EXP_DIR, FIG_DIR, ROOT  # noqa: E402
from ..data.manifest import list_datasets, resolve_path  # noqa: E402

PALETTE = ["#6ea8fe", "#f4a261", "#5ec4a2", "#e76f51", "#b28dff", "#e9c46a", "#4cc9f0"]
BG = "#0f141b"
FG = "#d7e0ea"
GRID = "#263243"


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(BG)
    ax.set_title(title, color=FG, fontsize=11, loc="left", pad=8)
    ax.tick_params(colors=FG, labelsize=8)
    ax.set_xlabel(xlabel, color=FG, fontsize=9)
    ax.set_ylabel(ylabel, color=FG, fontsize=9)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(True, color=GRID, alpha=0.45, linewidth=0.6)


def _new(figsize=(9, 4.2)):
    fig, ax = plt.subplots(figsize=figsize, dpi=140)
    fig.patch.set_facecolor(BG)
    return fig, ax


def _save(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(p, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return p.resolve().relative_to(ROOT).as_posix()


def _f(v, default=np.nan):
    return float(v) if v is not None else default


def build_figures(doc: dict[str, Any]) -> list[dict[str, str]]:
    figures: list[dict[str, str]] = []
    primary = doc["main"]["primary_horizon"]
    results = doc["main"]["results"]
    split = doc["main"].get("primary_split") or {}

    # 1. price & spread (first dataset)
    try:
        entries = [e for e in list_datasets() if e.get("kind") == "bars" and not e.get("synthetic")]
        if entries:
            df = pd.read_parquet(resolve_path(entries[0]))
            x = (df["sec"] - df["sec"].iloc[0]) / 3600.0
            fig, ax = _new((9, 4.0))
            ax.plot(x, df["mid"], color=PALETTE[0], lw=1.0, label="mid-price")
            _style(ax, f"BTCUSDT perpetual mid-price and quoted spread — {entries[0].get('date')} (UTC)",
                   "hours since window start", "price (USDT)")
            ax2 = ax.twinx()
            ax2.plot(x, df["rel_spread_bps"], color=PALETTE[1], lw=0.6, alpha=0.55, label="relative spread")
            ax2.set_ylabel("relative spread (bps)", color=PALETTE[1], fontsize=9)
            ax2.tick_params(colors=PALETTE[1], labelsize=8)
            for s in ax2.spines.values():
                s.set_color(GRID)
            figures.append({"id": "price_spread", "title": "Mid-price and relative spread",
                            "path": _save(fig, "fig_price_spread.png"),
                            "caption": "1-second mid-price and quoted relative spread for the first real-data period."})
    except Exception:  # noqa: BLE001
        pass

    # 2. model comparison: test IC by feature set at primary horizon
    try:
        sub = [r for r in results if r["horizon"] == primary]
        fs_order = ["baseline", "ofi", "micro", "depth", "trades"]
        models = list(dict.fromkeys(r["model"] for r in sub))
        fs_present = [f for f in fs_order if any(r["feature_set"] == f for r in sub)]
        fig, ax = _new((9, 4.2))
        width = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            vals = []
            for f in fs_present:
                r = next((x for x in sub if x["feature_set"] == f and x["model"] == m), None)
                vals.append(_f(r["test"]["spearman_ic"]) if r else np.nan)
            ax.bar(np.arange(len(fs_present)) + (i - (len(models) - 1) / 2) * width, vals, width,
                   label=m, color=PALETTE[i % len(PALETTE)])
        ax.axhline(0, color=FG, lw=0.6)
        ax.set_xticks(np.arange(len(fs_present)))
        ax.set_xticklabels(fs_present)
        ax.legend(fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=FG, ncol=3)
        _style(ax, f"Out-of-sample Spearman IC by feature set and model (horizon {primary}s)",
               "feature set (cumulative)", "test IC (Spearman)")
        figures.append({"id": "model_comparison", "title": "Model and feature-set comparison",
                        "path": _save(fig, "fig_model_comparison.png"),
                        "caption": "Chronological test-block Spearman information coefficient across models."})
    except Exception:  # noqa: BLE001
        pass

    # 3. IC by horizon
    try:
        rows = doc["sensitivity"]["horizon_sensitivity"]
        fig, ax = _new((8, 4.0))
        for i, fs in enumerate(["ofi", "trades"]):
            rr = [r for r in rows if r["feature_set"] == fs and r["ic_spearman"] is not None]
            if not rr:
                continue
            xs = [r["horizon_sec"] for r in rr]
            ys = [r["ic_spearman"] for r in rr]
            lo = [_f(r["ci_low"], y) for r, y in zip(rr, ys)]
            hi = [_f(r["ci_high"], y) for r, y in zip(rr, ys)]
            ax.errorbar(xs, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)],
                        fmt="o-", color=PALETTE[i], capsize=3, lw=1.4, label=f"{fs} · Ridge")
        ax.axhline(0, color=FG, lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 15, 30, 60, 120])
        ax.set_xticklabels(["1", "5", "15", "30", "60", "120"])
        ax.legend(fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=FG)
        _style(ax, "Signal decay: OOS Spearman IC vs prediction horizon (95% block-bootstrap CI)",
               "horizon (seconds)", "test IC (Spearman)")
        figures.append({"id": "ic_horizon", "title": "Information decay across horizons",
                        "path": _save(fig, "fig_ic_horizon.png"),
                        "caption": "Out-of-sample IC with block-bootstrap confidence intervals by horizon."})
    except Exception:  # noqa: BLE001
        pass

    # 4. OFI deciles vs forward return (from primary test parquet)
    try:
        tp = doc["artifacts"].get("test_primary")
        tp_path = Path(tp) if tp else None
        if tp_path is not None and not tp_path.is_absolute():
            tp_path = ROOT / tp_path
        if tp_path is not None and tp_path.exists():
            tdf = pd.read_parquet(tp_path)
            fig, ax = _new((8, 4.0))
            if "ofi_norm" in tdf.columns:
                q = pd.qcut(tdf["ofi_norm"].rank(method="first"), 10, labels=False)
                g = tdf.groupby(q)["y"].agg(["mean", "count"])
                ax.bar(g.index, g["mean"], color=[PALETTE[2] if v > 0 else PALETTE[3] for v in g["mean"]])
                ax.axhline(0, color=FG, lw=0.6)
                _style(ax, f"Forward {primary}s mid return (bps) by current-second normalized OFI decile — test block",
                       "OFI decile (1 = most negative)", "mean forward return (bps)")
                figures.append({"id": "ofi_deciles", "title": "OFI deciles and forward returns",
                                "path": _save(fig, "fig_ofi_deciles.png"),
                                "caption": "Monotonicity check: average future mid-price change by OFI decile on the test block."})
    except Exception:  # noqa: BLE001
        pass

    # 5. equity curve
    try:
        ex = doc["execution"]["headline_taker"]
        eq = ex.get("equity_curve") or []
        if len(eq) > 2:
            fig, ax = _new((9, 4.0))
            ax.plot(np.arange(len(eq)) + 1, (np.array(eq) - 1.0) * 1e4, color=PALETTE[0], lw=1.4)
            ax.axhline(0, color=FG, lw=0.6)
            _style(ax, f"Simulated taker strategy equity, net of costs — test block (horizon {ex.get('horizon_sec')}s)",
                   "trade number (non-overlapping)", "cumulative net PnL (bps)")
            figures.append({"id": "equity_curve", "title": "Simulated net equity curve (taker costs)",
                            "path": _save(fig, "fig_equity_curve.png"),
                            "caption": ("Hypothetical simulated results after fees, spread, latency and impact; "
                                        "not actual trading results.")})
    except Exception:  # noqa: BLE001
        pass

    # 6. feature importance of selected model
    try:
        best = doc["main"]["best"]
        imp = best.get("importance") if best else None
        if imp and imp.get("values"):
            vals = imp["values"][:15][::-1]
            fig, ax = _new((8, 4.6))
            ax.barh([v["feature"] for v in vals], [v["value"] for v in vals], color=PALETTE[0])
            _style(ax, f"Feature importance — {best['id']} ({imp['kind']})", "importance", "")
            figures.append({"id": "feature_importance", "title": "Feature importance",
                            "path": _save(fig, "fig_feature_importance.png"),
                            "caption": f"Importance ranking for the validation-selected model ({best['id']})."})
    except Exception:  # noqa: BLE001
        pass

    # 7. regimes
    try:
        reg = doc.get("regimes", {}).get("by", {})
        rows = []
        for dim, lst in reg.items():
            for r in lst:
                if r.get("ic_spearman") is not None:
                    rows.append((f"{dim}:{r['regime']}", r["ic_spearman"], r.get("p_value")))
        if rows:
            fig, ax = _new((10, 4.2))
            ax.bar(range(len(rows)), [r[1] for r in rows],
                   color=[PALETTE[2] if (r[2] is not None and r[2] < 0.05 and r[1] > 0) else PALETTE[0] for r in rows])
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels([r[0] for r in rows], rotation=30, ha="right", fontsize=7.5)
            ax.axhline(0, color=FG, lw=0.6)
            _style(ax, "Conditional OOS IC by regime — validation-selected model", "", "test IC (Spearman)")
            figures.append({"id": "regimes", "title": "Regime analysis",
                            "path": _save(fig, "fig_regimes.png"),
                            "caption": "IC by volatility, depth, spread and historical period on the test block."})
    except Exception:  # noqa: BLE001
        pass

    # 8. walk-forward
    try:
        folds = doc["walk_forward"]["folds"]
        fig, ax = _new((8, 4.0))
        for i, (fs, model) in enumerate([("ofi", "ridge"), ("trades", "ridge"), ("trades", "hgb_reg")]):
            rr = [r for r in folds if r["feature_set"] == fs and r["model"] == model and r["ic_spearman"] is not None]
            if rr:
                ax.plot([r["fold"] for r in rr], [r["ic_spearman"] for r in rr], "o-", color=PALETTE[i],
                        label=f"{fs} · {model}")
        ax.axhline(0, color=FG, lw=0.6)
        ax.legend(fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=FG)
        _style(ax, f"Walk-forward validation: OOS IC per expanding fold (horizon {doc['walk_forward']['horizon']}s)",
               "fold", "test IC (Spearman)")
        figures.append({"id": "walk_forward", "title": "Walk-forward validation",
                        "path": _save(fig, "fig_walk_forward.png"),
                        "caption": "Each fold trains on all data before the test block (with purge gap) and tests on the next block."})
    except Exception:  # noqa: BLE001
        pass

    # 9. cost sensitivity
    try:
        sens = doc["execution"]["cost_sensitivity"]
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), dpi=140)
        fig.patch.set_facecolor(BG)
        for ax, key, xkey, title in [(axs[0], "fee_sensitivity", "taker_fee_bps", "Taker fee sensitivity (per side)"),
                                     (axs[1], "latency_sensitivity", "latency_sec", "Execution latency sensitivity")]:
            rows = [r for r in sens[key] if r.get("net_bps") is not None]
            ax.plot([r[xkey] for r in rows], [r["net_bps"] for r in rows], "o-", color=PALETTE[0], lw=1.4)
            ax.axhline(0, color=FG, lw=0.6)
            _style(ax, title, xkey.replace("_", " "), "mean net PnL per trade (bps)")
        figures.append({"id": "cost_sensitivity", "title": "Cost sensitivity",
                        "path": _save(fig, "fig_cost_sensitivity.png"),
                        "caption": "Mean net PnL per trade of the simulated taker strategy as fees and latency vary."})
    except Exception:  # noqa: BLE001
        pass

    # 10. negative controls
    try:
        rb = doc.get("robustness", {})
        perm = rb.get("permuted_train_target", {}).get("distribution") or []
        syn = rb.get("randomized_data", {}).get("synthetic_null", {}).get("distribution") or []
        alt = rb.get("randomized_data", {}).get("synthetic_alternative", {}).get("distribution") or []
        if perm or syn:
            fig, ax = _new((8, 4.0))
            bins = np.linspace(-0.15, 0.35, 40)
            if perm:
                ax.hist(perm, bins=bins, color=PALETTE[1], alpha=0.7, label="permuted training target (real data)")
            if syn:
                ax.hist(syn, bins=bins, color=PALETTE[4], alpha=0.55, label="synthetic null DGP (alpha=0)")
            if alt:
                ax.hist(alt, bins=bins, color=PALETTE[2], alpha=0.6, label="synthetic alternative (alpha=0.6 bps)")
            obs = rb.get("protocol", {}).get("observed_test_ic_spearman")
            if obs is not None:
                ax.axvline(obs, color=PALETTE[3], lw=2, label=f"observed real-data IC = {obs:.4f}")
            ax.legend(fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=FG)
            _style(ax, "Adversarial controls: observed IC vs placebo distributions", "test IC (Spearman)", "count")
            figures.append({"id": "negative_controls", "title": "Negative-control distributions",
                            "path": _save(fig, "fig_negative_controls.png"),
                            "caption": "Permuted targets and synthetic null data centre on zero; the synthetic alternative confirms power."})
    except Exception:  # noqa: BLE001
        pass

    return [{"id": f["id"], "title": f["title"], "path": f["path"], "caption": f["caption"]} for f in figures]
