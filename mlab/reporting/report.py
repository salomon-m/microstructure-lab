"""Research report generation: Markdown + PDF from artifacts actually produced."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from ..config import REPORT_DIR, ROOT
from ..utils import jsonable, save_json
from .figures import build_figures

DISCLAIMER = (
    "This report is an independent quantitative research exercise on public historical market data. "
    "All strategy results are hypothetical simulations after an explicit cost model; they are not "
    "actual trading results and do not constitute investment advice."
)


def _rel(p: Path | str) -> str:
    """Repository-relative path, so reports and metadata are portable."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _md_image(path: str) -> str:
    """Image link relative to reports/, for GitHub rendering."""
    if str(path).startswith(("http://", "https://", "/")):
        return str(path)
    return "../" + str(path)


def f(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x != x:
        return "—"
    if abs(x) >= 1000:
        return f"{x:,.1f}"
    return f"{x:+.{digits}f}" if abs(x) < 10 and digits >= 3 else f"{x:.{digits}f}"


def pct(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def breakeven_text(v: Any) -> str:
    """Break-even taker fee is undefined when executable gross PnL is <= 0."""
    if v is None:
        return "none (executable gross ≤ 0)"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x != x:
        return "none (executable gross ≤ 0)"
    return f"{x:.2f} bps"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _top_results(doc: dict[str, Any], n: int = 15) -> list[dict[str, Any]]:
    res = [r for r in doc["main"]["results"]
           if r["test"].get("spearman_ic") is not None and r.get("score_type") == "bps"]
    # Highest (most positive) test IC first: the table is "top test IC", not
    # "largest absolute IC", so strong negative/overfit cells are not promoted.
    return sorted(res, key=lambda r: -r["test"]["spearman_ic"])[:n]


def build_markdown(doc: dict[str, Any], figures: list[dict[str, str]]) -> str:
    s = doc["summary"]
    h = s["headline"]
    v = doc["verdict"]
    panel = doc["panel"]
    L: list[str] = []
    L.append("# MICROSTRUCTURE LAB — Research Report")
    L.append("")
    L.append("**Quantitative Research into Limit Order Book Dynamics, Order Flow, Price Formation "
             "and Short-Horizon Alpha Discovery**")
    L.append("")
    L.append(f"- Run ID: `{doc['run_id']}`")
    L.append(f"- Generated: {doc['created_at']}")
    L.append(f"- Instrument: **{doc['symbol']} USDT-M perpetual futures (Binance)**")
    L.append(f"- Data: {panel['n_datasets']} daily windows, {panel['rows']:,} one-second bars, "
             f"{panel['start']} → {panel['end']}")
    L.append(f"- Primary horizon: {doc['main']['primary_horizon']} seconds")
    L.append("")
    L.append(f"> **Disclaimer.** {DISCLAIMER}")
    L.append("")

    L.append("## 1. Executive summary")
    L.append("")
    L.append(f"The validation-selected model is **{h['best_config']}** "
             f"({h['best_feature_set']} features, {h['best_model']}). On the untouched chronological "
             f"test block its Spearman IC is **{f(h['best_test_ic'])}** "
             f"(95% block-bootstrap CI {f(h['best_test_ic_ci_low'])} to {f(h['best_test_ic_ci_high'])}, "
             f"p = {f(h['best_test_p_value'], 3)}).")
    L.append("")
    ofi = doc["main"].get("headline_ofi")
    if ofi:
        L.append(f"The parsimonious OFI-only Ridge model has test IC **{f(ofi['test']['spearman_ic'])}** "
                 f"(p = {f(ofi['test_ci']['p_value'], 3)}), versus baseline-feature IC "
                 f"**{f(next((r['test']['spearman_ic'] for r in doc['main']['results'] if r['horizon']==doc['main']['primary_horizon'] and r['feature_set']=='baseline' and r['model']=='ridge'), None))}**.")
    L.append("")
    L.append(f"Simulated taker execution of the selected signal yields **{f(h['headline_net_bps_per_trade'], 3)} bps "
             f"net per trade** (executable gross {f(h['headline_gross_bps_per_trade'], 3)} bps; all-in cost "
             f"{f(h.get('headline_all_in_cost_bps'), 3)} bps), a per-trade Sharpe of "
             f"**{f(h.get('headline_net_sharpe_per_trade'), 2)}**, and a break-even taker fee of "
             f"**{breakeven_text(h.get('headline_breakeven_fee_bps'))}** (baseline fee is 5 bps per side; "
             f"none means the strategy does not recover costs even at zero fee). "
             f"Deflated Sharpe Ratio = **{f(h['deflated_sharpe_ratio'], 3)}**; "
             f"PBO = **{pct(h['pbo'])}**. "
             f"{v['conclusion']}")
    L.append("")
    L.append(f"*Honest reading:* predictive structure can be statistically detectable while a naive "
             f"taker implementation still loses money. The economic verdict above is based only on the "
             f"explicit cost model, not on the statistical IC. The test block is roughly four hours long, so "
             f"the annualised Sharpe shown in the execution tables is a mechanical extrapolation; the mean "
             f"net PnL per trade and the per-trade Sharpe are the relevant economic statistics.")
    L.append("")

    L.append("## 2. Data and experimental design")
    L.append("")
    L.append(md_table(
        ["Period", "Rows (1s)", "Window start (UTC)", "Window end (UTC)"],
        [[p["period"], f"{p['rows']:,}", p["start"], p["end"]] for p in panel["periods"]]))
    L.append("")
    L.append("**Sources.** Binance USD-M public archives (`data.binance.vision`): `bookTicker` "
             "(every best bid/ask update), `aggTrades` (taker-aggressor trades), `bookDepth` "
             "(30-second aggregated depth in ±1..5% bands), 5-minute open-interest/long-short `metrics`, "
             "and 1-minute `klines` used only as a cross-check. No API key is required. To control "
             "bandwidth, bookTicker archives were downloaded as compressed ZIP prefixes; the resulting "
             "research window is the first hours of each selected UTC day (documented per dataset).")
    L.append("")
    L.append("**Protocol.** All features at time *t* use information up to the end of second *t*. "
             "Targets are future mid-price changes. Train/validation/test splits are strictly chronological, "
             "with a purge gap equal to the horizon plus 60 seconds; hyper-parameters are selected on the "
             "validation block only. Walk-forward folds expand the training window and test on the next "
             "contiguous block. The test block is never used for feature selection, model selection or "
             "hyper-parameter tuning.")
    L.append("")
    L.append("**Limitations of the data.** Full exchange event-level L2 diff feeds are not available in "
             "bulk for this sample. We therefore reconstruct best-bid/offer dynamics from bookTicker events, "
             "use banded depth snapshots for depth information, and implement a separate L2 reconstruction "
             "engine (with sequence-gap detection) for user-supplied snapshot/diff data. Trade-level "
             "cancellation inference is a proxy: at the top of book, size decreases cannot be perfectly "
             "separated into cancellations and executions. The maker-fill simulation ignores queue position.")
    L.append("")

    L.append("## 3. Main experiment results")
    L.append("")
    L.append(f"Primary horizon **{doc['main']['primary_horizon']}s**. "
             f"Train/validation/test sizes: {doc['main']['primary_split'].get('n_train'):,} / "
             f"{doc['main']['primary_split'].get('n_val'):,} / {doc['main']['primary_split'].get('n_test'):,} "
             f"one-second observations. IC confidence intervals use a circular block bootstrap "
             f"(block = {doc['config']['block_len_sec']}s, {doc['config']['bootstrap_reps']} replications).")
    L.append("")
    rows = []
    for r in _top_results(doc, 18):
        ci = r["test_ci"]
        rows.append([r["feature_set"], r["model"], r["horizon"], f(r["val"].get("spearman_ic")),
                     f(r["test"].get("spearman_ic")),
                     f"[{f(ci.get('ci_low'))}, {f(ci.get('ci_high'))}]",
                     f(ci.get("p_value"), 3), f(r["test"].get("r2_oos")),
                     f(r["test"].get("direction_accuracy"), 3)])
    L.append(md_table(["Features", "Model", "h (s)", "Val IC", "Test IC", "95% CI", "p", "OOS R²", "Dir. acc."], rows))
    L.append("")
    L.append(f"Across all {s['n_configs']} configurations in the main grid, "
             f"**{s['bh_significant_configs']}** have Benjamini–Hochberg q < 0.05 "
             f"({s['n_configs_q_below_010']} have q < 0.10). Multiple-testing adjustment is essential: "
             f"a large grid makes isolated 'significant' cells likely by chance.")
    L.append("")
    if figures:
        for fig in figures[:1]:
            L.append(f"![{fig['title']}]({_md_image(fig['path'])})")
            L.append(f"*{fig['caption']}*")
            L.append("")

    L.append("## 4. Does OFI predict future mid-price changes? (H1)")
    L.append("")
    if ofi:
        L.append(f"OFI is computed event-by-event with the Cont–Kukanov–Stoikov definition and summed "
                 f"within each second. Normalising by trailing median top-of-book depth makes the "
                 f"coefficient comparable across liquidity conditions. The OFI-only Ridge model's test IC "
                 f"is **{f(ofi['test']['spearman_ic'])}** with p = {f(ofi['test_ci']['p_value'], 3)}; "
                 f"adding microprice and queue imbalance changes test IC to "
                 f"**{f(next((r['test']['spearman_ic'] for r in doc['main']['results'] if r['horizon']==doc['main']['primary_horizon'] and r['feature_set']=='micro' and r['model']=='ridge'), None))}**, "
                 f"depth features to "
                 f"**{f(next((r['test']['spearman_ic'] for r in doc['main']['results'] if r['horizon']==doc['main']['primary_horizon'] and r['feature_set']=='depth' and r['model']=='ridge'), None))}**, "
                 f"and trade-flow features to "
                 f"**{f(next((r['test']['spearman_ic'] for r in doc['main']['results'] if r['horizon']==doc['main']['primary_horizon'] and r['feature_set']=='trades' and r['model']=='ridge'), None))}**.")
        L.append("")
        L.append("Interpretation: the incremental comparison is the relevant test. A higher IC for the "
                 "larger model is not evidence that the added block is useful unless it improves "
                 "out-of-sample IC and survives costs.")
    L.append("")
    if len(figures) > 3:
        fig = next((x for x in figures if x["id"] == "ofi_deciles"), None)
        if fig:
            L.append(f"![{fig['title']}]({_md_image(fig['path'])})")
            L.append(f"*{fig['caption']}*")
            L.append("")

    L.append("## 5. Regime and period dependence")
    L.append("")
    for dim, lst in doc.get("regimes", {}).get("by", {}).items():
        L.append(f"**{dim.replace('_', ' ').title()}**")
        L.append("")
        L.append(md_table(["Regime", "n", "IC", "95% CI", "p", "Dir. acc."],
                          [[r["regime"], f"{r['n']:,}", f(r["ic_spearman"]),
                            f"[{f(r['ci_low'])}, {f(r['ci_high'])}]", f(r["p_value"], 3),
                            f(r["direction_accuracy"], 3)] for r in lst]))
        L.append("")
    L.append("Persistence across periods is tested twice: (i) within each trading day, training on the "
             "first 60% of the day and testing on the last 30% (10% validation), and (ii) expanding across "
             "days, training on all earlier periods and testing on the next period.")
    L.append("")
    rows = []
    for r in doc["persistence"]["summary"]:
        rows.append([r["feature_set"], r["model"], f(r["within_period_mean_ic"]),
                     pct(r["within_period_positive_share"]), f(r["cross_period_mean_ic"]),
                     pct(r["cross_period_positive_share"]), r["within_period_n"]])
    L.append(md_table(["Features", "Model", "Within-day mean IC", "Positive share", "Cross-period mean IC",
                       "Positive share", "Days"], rows))
    L.append("")
    if any(f["id"] == "regimes" for f in figures):
        fig = next(f for f in figures if f["id"] == "regimes")
        L.append(f"![{fig['title']}]({_md_image(fig['path'])})")
        L.append(f"*{fig['caption']}*")
        L.append("")

    L.append("## 6. Walk-forward validation")
    L.append("")
    L.append(md_table(["Features", "Model", "Mean OOS IC", "Std", "Positive folds", "Folds"],
                      [[r["feature_set"], r["model"], f(r["mean_ic"]), f(r["std_ic"]),
                        r["positive_folds"], r["n_folds"]] for r in doc["walk_forward"]["summary"]]))
    L.append("")
    fig = next((f for f in figures if f["id"] == "walk_forward"), None)
    if fig:
        L.append(f"![{fig['title']}]({_md_image(fig['path'])})")
        L.append(f"*{fig['caption']}*")
        L.append("")

    L.append("## 7. Execution and economic significance")
    L.append("")
    ex = doc["execution"]["headline_taker"]
    L.append(f"Selected signal: `{doc['execution']['selected_config']}`. Execution assumes taker fees of "
             f"{doc['config']['execution']['fee']['taker_fee_bps']:.2f} bps per side, a one-second latency, "
             f"the full quoted spread, a square-root impact charge with coefficient "
             f"{doc['config']['execution']['impact_coef']:.2f} at a ${doc['config']['execution']['order_notional_usd']:,.0f} "
             f"order, and funding at {doc['config']['execution']['fee']['funding_rate_8h_bps']:.1f} bps / 8h.")
    L.append("")
    L.append(md_table(["Metric", "Value"], [
        ["Trades (non-overlapping)", str(ex.get("n_trades"))],
        ["Mean gross PnL / trade (executable, spread crossed)", f"{f(ex.get('mean_gross_bps'), 3)} bps"],
        ["Mean mid-price move in trade direction", f"{f(ex.get('mean_mid_move_bps'), 3)} bps"],
        ["All-in cost / trade", f"{f(ex.get('mean_all_in_cost_bps'), 3)} bps"],
        ["Mean net PnL / trade", f"{f(ex.get('mean_net_bps'), 3)} bps"],
        ["Net Sharpe per trade", f(ex.get("net_sharpe_per_trade"), 2)],
        ["Net Sharpe (annualised; mechanical extrapolation)", f(ex.get("net_sharpe_annualised"), 2)],
        ["Max drawdown", pct(ex.get("max_drawdown"), 2)],
        ["Fees (both sides)", f"{f(ex.get('mean_fee_bps'), 3)} bps"],
        ["Quoted spread crossed (both sides)", f"{f(ex.get('mean_spread_cost_bps'), 3)} bps"],
        ["Square-root impact (both sides)", f"{f(ex.get('mean_impact_bps'), 3)} bps"],
        ["Implementation shortfall (decision mid vs net)", f"{f(ex.get('mean_implementation_shortfall_bps'), 3)} bps"],
        ["Mean markout from entry at +5s", f"{f(ex.get('mean_markout_5s_bps'), 3)} bps"],
        ["Bootstrap 95% CI on net PnL", f"[{f(ex.get('bootstrap_net_bps', {}).get('ci_low'), 3)}, "
                                         f"{f(ex.get('bootstrap_net_bps', {}).get('ci_high'), 3)}] bps"],
        ["Break-even taker fee", breakeven_text(doc['execution'].get('breakeven_taker_fee_bps'))],
        ["Deflated Sharpe Ratio", f(doc['execution'].get('deflated_sharpe', {}).get('dsr'), 3)],
        ["PBO (CSCV, 8 blocks)", pct(doc['execution'].get('pbo', {}).get('pbo'))],
    ]))
    L.append("")
    L.append(f"The rank IC of **{f(h['best_test_ic'])}** is measured on the forecast target from *t* to *t+h*. "
             f"The execution engine can only enter one second later (at *t+1*, after the bar closes) and "
             f"exits at *t+1+h*. Because the predictive relation decays quickly, most of the executable "
             f"gross edge is lost to this one-second implementation delay: the direction accuracy against "
             f"the forecast target is higher than the executable hit rate. This gap is the implementation "
             f"shortfall, not a data inconsistency.")
    L.append("")
    drift = doc["execution"].get("drift_benchmarks", {})
    if drift:
        L.append("**Drift benchmarks (same execution engine, constant side).**")
        L.append("")
        L.append(md_table(["Strategy", "Trades", "Gross bps/trade", "Net bps/trade"],
                          [[lab.replace("_", " "), str(r.get("n_trades")),
                            f(r.get("mean_gross_bps"), 3), f(r.get("mean_net_bps"), 3)]
                           for lab, r in drift.items()]))
        L.append("")
        L.append("The test window had a non-zero mid-price drift, so a constant long or short position also "
                 "earns or loses gross PnL. A signal must be judged against these benchmarks, not against zero.")
        L.append("")
    L.append("**Cost sensitivity.**")
    L.append("")
    L.append(md_table(["Taker fee (bps/side)", "Mean net PnL (bps)", "Sharpe"],
                      [[f(r["taker_fee_bps"], 1), f(r["net_bps"], 3), f(r["sharpe"], 2)]
                       for r in doc["execution"]["cost_sensitivity"]["fee_sensitivity"]]))
    L.append("")
    L.append(md_table(["Latency (s)", "Mean net PnL (bps)", "Sharpe"],
                      [[r["latency_sec"], f(r["net_bps"], 3), f(r["sharpe"], 2)]
                       for r in doc["execution"]["cost_sensitivity"]["latency_sensitivity"]]))
    L.append("")
    maker = doc["execution"].get("maker_entry_variant", {})
    L.append(f"**Maker-entry variant (optimistic upper bound, no queue model).** Fill rate "
             f"{pct(maker.get('fill_rate'))}; mean net PnL {f(maker.get('mean_net_bps'), 3)} bps; "
             f"Sharpe {f(maker.get('net_sharpe_annualised'), 2)}. This variant assumes a passive fill "
             f"whenever a trade prints at/through the limit inside five seconds, ignoring queue position. "
             f"It is reported for execution research only and is not the headline result.")
    L.append("")
    L.append("**Market impact calibration (in-sample descriptive).**")
    L.append("")
    rows = []
    for hk, val in doc["execution"]["impact_calibration"].get("horizons", {}).items():
        rows.append([hk, f(val.get("lambda_bps_per_unit"), 3), f(val.get("lambda_se"), 3),
                     f(val.get("sqrt_coef_bps"), 3), f(val.get("r2"), 4), f"{val.get('n', 0):,}"])
    L.append(md_table(["Horizon", "λ (bps per unit signed flow / depth)", "SE", "sqrt coef", "R²", "n"], rows))
    L.append("")
    L.append("**Adverse selection.**")
    L.append("")
    rows = []
    for hk, val in doc["execution"]["adverse_selection_markouts"].get("horizons", {}).items():
        rows.append([hk, f(val.get("maker_markout_bps"), 3), f(val.get("taker_markout_bps"), 3),
                     f"{val.get('n_sec_with_trades', 0):,}"])
    L.append(md_table(["Horizon", "Maker markout (bps)", "Taker markout (bps)", "Trade seconds"], rows))
    L.append("")
    if any(x["id"] == "equity_curve" for x in figures):
        fig = next(x for x in figures if x["id"] == "equity_curve")
        L.append(f"![{fig['title']}]({_md_image(fig['path'])})")
        L.append(f"*{fig['caption']}*")
        L.append("")

    L.append("## 8. Adversarial robustness")
    L.append("")
    rb = doc.get("robustness", {})
    if rb:
        proto = rb.get("protocol", {})
        L.append(f"Reference OFI Ridge test IC = {f(proto.get('observed_test_ic_spearman'))}.")
        L.append("")
        rows = []
        for key, label in [("permuted_train_target", "Permuted training target"),
                           ("shuffled_features", "Row-shuffled features"),
                           ("placebo_random_feature", "Placebo random feature")]:
            d = rb.get(key, {})
            if not d:
                continue
            rows.append([label, f(d.get("mean_ic", d.get("test_ic_spearman"))),
                         f(d.get("p_value"), 3), d.get("reps", "—")])
        L.append(md_table(["Control", "Mean/null IC", "p", "Reps"], rows))
        L.append("")
        rd = rb.get("randomized_data", {})
        sn = rd.get("synthetic_null", {})
        sa = rd.get("synthetic_alternative", {})
        L.append(md_table(["Synthetic DGP", "Mean IC", "Std", "Share abs(IC) ≥ observed", "Seeds"], [
            ["Random walk, no OFI relation (null)", f(sn.get("mean_ic")), f(sn.get("std_ic")),
             pct(sn.get("share_abs_ge_observed")), sn.get("seeds")],
            ["Known OFI→return relation (power)", f(sa.get("mean_ic")), f(sa.get("std_ic")),
             pct(sa.get("power_share_ic_positive")), sa.get("seeds")],
        ]))
        L.append("")
        adv = rb.get("adversarial_validation", {})
        if adv:
            L.append(f"Adversarial validation (train-vs-test classifier) AUC = "
                     f"**{f(adv.get('auc_train_vs_test'), 3)}** — {adv.get('interpretation', '')}. "
                     f"Top shift drivers: " +
                     ", ".join(f"`{x['feature']}`" for x in adv.get("top_shift_features", [])[:5]) + ".")
            L.append("")
        rs = rb.get("random_sign_control", {})
        if rs:
            L.append(f"Random-sign execution control: {rs.get('reps')} random strategies produce mean net "
                     f"PnL {f(rs.get('mean_net_bps'), 3)} bps (95th percentile {f(rs.get('p95_net_bps'), 3)}); "
                     f"p-value for the observed strategy = {f(rs.get('p_value_observed_ge_random'), 3)}.")
            L.append("")
        if any(x["id"] == "negative_controls" for x in figures):
            fig = next(x for x in figures if x["id"] == "negative_controls")
            L.append(f"![{fig['title']}]({_md_image(fig['path'])})")
            L.append(f"*{fig['caption']}*")
            L.append("")

    L.append("## 9. Hawkes trade-arrival extension")
    L.append("")
    hk = doc.get("hawkes", {})
    if hk.get("available"):
        fit = hk["fit"]
        ev = hk["evaluation"]
        L.append(f"Discrete-time exponential-kernel Hawkes MLE on one-second trade counts "
                 f"({hk['period']}, {int(fit.get('n_events', 0)):,} aggTrade arrivals in "
                 f"{int(fit.get('n_bins') or 0):,} fit bins): "
                 f"μ = {f(fit['mu'], 3)} events/s, φ = {f(fit.get('phi'), 3)}, "
                 f"α = {f(fit['alpha'], 3)}, branching ratio **{f(fit['branching_ratio'], 3)}**, "
                 f"excitation half-life {f(fit['half_life_sec'], 2)}s. "
                 f"Log-likelihood improvement over a homogeneous Poisson model: {f(fit['lr_vs_poisson'], 1)}. "
                 f"An event-time MLE is also provided in <code>mlab/models/hawkes.py</code>, but millisecond "
                 f"timestamp ties make its decay parameter poorly identified; the binned likelihood is used here.")
        L.append("")
        L.append(f"Out-of-sample (post-fit window), the log Hawkes intensity has Spearman IC "
                 f"**{f(ev.get('ic_log_intensity_vs_absret_5s'))}** with next-5s absolute mid return and "
                 f"**{f(ev.get('ic_log_intensity_vs_absret_30s'))}** with next-30s absolute return. "
                 f"Baseline trailing trade intensity IC is {f(ev.get('ic_trade_intensity_vs_absret_5s'))}. "
                 f"This supports Hawkes as a volatility/arrival model; the extension is not used as a "
                 f"directional alpha signal.")
    else:
        L.append(f"Hawkes extension unavailable: {hk.get('error', 'insufficient event data')}.")
    L.append("")

    L.append("## 10. Conclusions and limitations")
    L.append("")
    L.append(f"- Best validation-selected model: **{h['best_config']}**, test IC "
             f"**{f(h['best_test_ic'])}** (p = {f(h['best_test_p_value'], 3)}).")
    L.append(f"- After taker fees, spread, latency and impact, simulated net PnL is "
             f"**{f(h['headline_net_bps_per_trade'], 3)} bps/trade** (Sharpe {f(h['headline_net_sharpe'], 2)}).")
    L.append(f"- DSR {f(h['deflated_sharpe_ratio'], 3)} and PBO {pct(h['pbo'])} summarise selection risk "
             f"across the model grid.")
    L.append(f"- Cross-period positive share (trades · Ridge): {pct(s.get('cross_period_trades_ridge_positive_share'))}; "
             f"walk-forward positive folds: {s.get('walk_forward_trades_ridge_positive_folds')} / "
             f"{s.get('walk_forward_trades_ridge_folds')}.")
    L.append("- The sample is limited to the first hours of four UTC days because of public archive size and "
             "bandwidth. This is enough to demonstrate the pipeline and measure short-horizon relations, but "
             "not to claim a universal, seasonality-free effect.")
    L.append("- bookTicker provides top-of-book only; bookDepth provides banded snapshots every 30 seconds. "
             "Full L2 event reconstruction is implemented but not exercised on a bulk exchange diff feed. "
             "Cancellation/replenishment measures are top-of-book proxies.")
    L.append("- The execution model is deliberately conservative but not a market simulator: no queue "
             "position, no partial fills, no exchange outages, and funding is approximated.")
    L.append("- Reported ICs use overlapping labels; inference relies on block bootstrap. The effective "
             "sample size is therefore much smaller than the raw row count.")
    L.append("")
    L.append("## 11. Reproduction")
    L.append("")
    L.append("```bash")
    L.append("cd microstructure_lab")
    L.append("./run.sh            # launches the local dashboard")
    L.append("# or, headless:")
    L.append(".venv/bin/python scripts/run_pipeline.py --dates 2023-11-09,2024-01-02,2024-02-13,2024-03-15")
    L.append(".venv/bin/pytest -q")
    L.append("```")
    L.append("")
    L.append(f"Artifacts: `{doc['artifacts'].get('run_file')}`, "
             f"`{doc['artifacts'].get('test_primary')}`, `{doc['artifacts'].get('predictions_long')}`.")
    L.append("")
    return "\n".join(L)


def build_pdf(doc: dict[str, Any], markdown: str, figures: list[dict[str, str]],
              out_path: Path) -> Path | None:
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfgen.canvas import Canvas
        from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                        Spacer, Table, TableStyle)

        class _YearCanvas(Canvas):
            """Canvas whose PDF metadata records only the year."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._doc.info._dateFormatter = (
                    lambda *a, **k: "D:" + datetime.now(timezone.utc).strftime("%Y")
                )
    except Exception:  # noqa: BLE001
        return None

    s = doc["summary"]
    h = s["headline"]
    panel = doc["panel"]
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9,
                          leading=13, textColor=colors.HexColor("#1d2733"), alignment=TA_LEFT,
                          spaceAfter=5)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17,
                        textColor=colors.HexColor("#102a43"), spaceAfter=8)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12,
                        textColor=colors.HexColor("#1f4e79"), spaceBefore=10, spaceAfter=5)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=10,
                           textColor=colors.HexColor("#52606d"))
    title = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22,
                           textColor=colors.HexColor("#0b1f33"), spaceAfter=6)

    pdf = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title="MICROSTRUCTURE LAB — Research Report",
                            author="MICROSTRUCTURE LAB")
    story: list[Any] = []

    def para(txt: str, style=body):
        story.append(Paragraph(escape(txt), style))

    para("MICROSTRUCTURE LAB", title)
    para("Quantitative Research into Limit Order Book Dynamics, Order Flow, Price Formation and "
         "Short-Horizon Alpha Discovery", h1)
    para(f"BTCUSDT USDT-M perpetual futures · Binance public historical data · run {doc['run_id']} · "
         f"generated {doc['created_at']}", small)
    para(DISCLAIMER, small)
    story.append(Spacer(1, 6 * mm))

    def table(headers, rows, widths=None):
        data = [[Paragraph(f"<b>{escape(str(c))}</b>", small) for c in headers]]
        for r in rows:
            data.append([Paragraph(escape(str(c)), small) for c in r])
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce7f3")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#102a43")),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c7d9")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f8fc")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(t)
        story.append(Spacer(1, 3 * mm))

    para("1. Executive summary", h2)
    para(f"Validation-selected model: {h['best_config']}. Test Spearman IC = {f(h['best_test_ic'])} "
         f"(95% CI {f(h['best_test_ic_ci_low'])} to {f(h['best_test_ic_ci_high'])}, p = "
         f"{f(h['best_test_p_value'], 3)}). Simulated net taker PnL = "
         f"{f(h['headline_net_bps_per_trade'], 3)} bps/trade (Sharpe {f(h['headline_net_sharpe'], 2)}), "
         f"DSR = {f(h['deflated_sharpe_ratio'], 3)}, PBO = {pct(h['pbo'])}. {doc['verdict']['conclusion']}")
    table(["Metric", "Value"], [
        ["Test IC (Spearman)", f(h["best_test_ic"])],
        ["Test IC 95% CI", f"[{f(h['best_test_ic_ci_low'])}, {f(h['best_test_ic_ci_high'])}]"],
        ["Bootstrap p-value", f(h["best_test_p_value"], 3)],
        ["Gross PnL / trade", f"{f(h['headline_gross_bps_per_trade'], 3)} bps"],
        ["Net PnL / trade", f"{f(h['headline_net_bps_per_trade'], 3)} bps"],
        ["Net Sharpe (annualised)", f(h["headline_net_sharpe"], 2)],
        ["Deflated Sharpe Ratio", f(h["deflated_sharpe_ratio"], 3)],
        ["PBO", pct(h["pbo"])],
        ["BH-significant configs", f"{s['bh_significant_configs']} / {s['n_configs']}"],
    ], widths=[55 * mm, 105 * mm])

    para("2. Data", h2)
    para(f"{panel['n_datasets']} real Binance BTCUSDT perpetual windows, {panel['rows']:,} one-second bars, "
         f"{panel['start']} to {panel['end']}. Sources: bookTicker, aggTrades, bookDepth, metrics and klines "
         f"from data.binance.vision. Splits are chronological with purge gaps; the test block is untouched.")
    table(["Period", "Bars", "Start", "End"],
          [[p["period"], f"{p['rows']:,}", p["start"][:19], p["end"][:19]] for p in panel["periods"]],
          widths=[30 * mm, 22 * mm, 53 * mm, 53 * mm])

    para("3. Main results (top test IC)", h2)
    rows = []
    for r in _top_results(doc, 10):
        rows.append([r["feature_set"], r["model"], str(r["horizon"]), f(r["val"].get("spearman_ic")),
                     f(r["test"].get("spearman_ic")), f(r["test_ci"].get("p_value"), 3)])
    table(["Features", "Model", "h", "Val IC", "Test IC", "p"], rows,
          widths=[24 * mm, 50 * mm, 11 * mm, 22 * mm, 22 * mm, 18 * mm])

    for fig in figures:
        p = Path(fig["path"])
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            try:
                from PIL import Image as PILImage
                with PILImage.open(p) as im:
                    w, hgt = im.size
                width = 170 * mm
                height = width * hgt / w
                if height > 120 * mm:
                    height = 120 * mm
                story.append(PageBreak())
                para(fig["title"], h2)
                story.append(Image(str(p), width=width, height=height))
                para(fig["caption"], small)
            except Exception:  # noqa: BLE001
                continue
        if fig["id"] in ("equity_curve", "negative_controls"):
            story.append(PageBreak())

    para("4. Execution and cost analysis", h2)
    ex = doc["execution"]["headline_taker"]
    table(["Metric", "Value"], [
        ["Trades", str(ex.get("n_trades"))],
        ["Mean gross / net PnL", f"{f(ex.get('mean_gross_bps'), 3)} / {f(ex.get('mean_net_bps'), 3)} bps"],
        ["Fees + spread + impact", f"{f(ex.get('mean_fee_bps'), 3)} + "
                                   f"{f(ex.get('mean_spread_cost_bps'), 3)} + "
                                   f"{f(ex.get('mean_impact_bps'), 3)} bps"],
        ["Implementation shortfall", f"{f(ex.get('mean_implementation_shortfall_bps'), 3)} bps"],
        ["Break-even taker fee", breakeven_text(doc['execution'].get('breakeven_taker_fee_bps'))],
        ["Max drawdown", pct(ex.get("max_drawdown"), 2)],
        ["Maker-entry variant (optimistic)", f"{f(doc['execution'].get('maker_entry_variant', {}).get('mean_net_bps'), 3)} bps"],
    ], widths=[60 * mm, 100 * mm])

    para("5. Robustness", h2)
    rb = doc.get("robustness", {})
    if rb:
        adv = rb.get("adversarial_validation", {})
        rd = rb.get("randomized_data", {})
        table(["Check", "Result"], [
            ["Permuted-target p-value", f(rb.get("permuted_train_target", {}).get("p_value"), 3)],
            ["Shuffled-features p-value", f(rb.get("shuffled_features", {}).get("p_value"), 3)],
            ["Synthetic null mean |IC|", f(abs(rd.get("synthetic_null", {}).get("mean_ic") or 0))],
            ["Synthetic alternative mean IC", f(rd.get("synthetic_alternative", {}).get("mean_ic"))],
            ["Adversarial validation AUC", f(adv.get("auc_train_vs_test"), 3)],
            ["Random-sign control p-value", f(rb.get("random_sign_control", {}).get("p_value_observed_ge_random"), 3)],
        ], widths=[75 * mm, 85 * mm])
    para(f"Walk-forward positive folds (trades · Ridge): "
         f"{s.get('walk_forward_trades_ridge_positive_folds')} / {s.get('walk_forward_trades_ridge_folds')}. "
         f"Cross-period positive share: {pct(s.get('cross_period_trades_ridge_positive_share'))}. "
         f"Hawkes branching ratio: "
         f"{f((doc.get('hawkes', {}).get('fit') or {}).get('branching_ratio'), 3)}.")

    para("6. Limitations", h2)
    para("Sample covers the first hours of four UTC days. bookTicker is top-of-book only; bookDepth is a "
         "30-second banded snapshot; full L2 reconstruction is implemented but not run on a bulk diff feed. "
         "Cancellation and replenishment are top-of-book proxies. Execution assumes no queue position, no "
         "partial fills and a parametric impact model; funding is approximate. Overlapping labels reduce the "
         "effective sample size. All performance figures are hypothetical simulations, not actual trading.")

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#7b8794"))
        canvas.drawString(18 * mm, 10 * mm, "MICROSTRUCTURE LAB · research report · simulated results, not investment advice")
        canvas.drawRightString(192 * mm, 10 * mm, f"page {doc_.page}")
        canvas.restoreState()

    pdf.build(story, onFirstPage=footer, onLaterPages=footer, canvasmaker=_YearCanvas)
    return out_path


def generate_report(doc: dict[str, Any], out_dir: Path = REPORT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = build_figures(doc)
    md = build_markdown(doc, figures)
    md_path = out_dir / "research_report.md"
    md_path.write_text(md)
    pdf_path = out_dir / "research_report.pdf"
    built = build_pdf(doc, md, figures, pdf_path)
    meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y"),
        "run_id": doc["run_id"],
        "markdown": _rel(md_path), "pdf": _rel(built) if built else None,
        "figures": figures,
        "summary": doc["summary"],
        "verdict": doc["verdict"],
    }
    save_json(out_dir / "report_meta.json", meta)
    return jsonable(meta)
