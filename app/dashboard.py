"""MICROSTRUCTURE LAB — local Streamlit research dashboard.

Run with:  streamlit run app/dashboard.py
All numbers are read from artifacts produced by the local experiment suite.
Nothing is fetched from a paid API and no result is fabricated here.
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlab.config import DATA_DIR, EXP_DIR, REPORT_DIR  # noqa: E402
from mlab.micro.features import FEATURE_DESCRIPTIONS, FEATURE_SETS, WARMUP_SEC  # noqa: E402

LATEST = EXP_DIR / "latest.json"
INDEX = EXP_DIR / "runs_index.json"
TESTS = ROOT / "artifacts" / "tests" / "test_summary.json"
REPORT_META = REPORT_DIR / "report_meta.json"
MANIFEST = ROOT / "artifacts" / "data" / "datasets.json"
QUALITY_DIR = ROOT / "artifacts" / "data"

BG = "#0b1017"
PANEL = "#111a24"
CARD = "#162331"
FG = "#e6edf5"
MUTED = "#93a4b8"
ACCENT = "#6ea8fe"
GREEN = "#5ec4a2"
RED = "#e76f51"
AMBER = "#e9c46a"
PURPLE = "#b28dff"
GRID = "#263243"
PLOT_BG = "#0f141b"

st.set_page_config(page_title="MICROSTRUCTURE LAB", page_icon="◈",
                   layout="wide", initial_sidebar_state="expanded")

CSS = f"""
<style>
:root {{ --bg:{BG}; --panel:{PANEL}; --card:{CARD}; --fg:{FG}; --muted:{MUTED};
        --accent:{ACCENT}; --green:{GREEN}; --red:{RED}; --amber:{AMBER}; }}
html, body, [class*="css"] {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 15% -10%, #17283b 0%, {BG} 45%, {BG} 100%); color:{FG}; }}
[data-testid="stHeader"] {{ background: {BG}ee; border-bottom: 1px solid transparent;
                            backdrop-filter: blur(6px); }}
[data-testid="stAppDeployButton"], #MainMenu, footer,
[data-testid="stSkillsNudgeAnchor"], [data-testid="stSkillsNudge"] {{ display:none !important; }}
[data-testid="stToolbar"] {{ background: transparent; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {{
    visibility: visible !important; opacity: 1 !important; }}
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapseButton"] button {{
    color:{FG} !important; }}
[data-testid="stSidebar"], [data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"] {{
    background: linear-gradient(180deg, #0d1520 0%, #0a1017 100%) !important;
    border-right: 1px solid {GRID}; }}
[data-testid="stSidebarHeader"] {{ position: sticky; top: 0; z-index: 10;
    background: #0d1520 !important; padding-bottom: 4px; }}
[data-testid="stSidebar"] * {{ color:{FG}; }}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div,
[data-testid="stSidebar"] [data-baseweb="base-input"] {{
    background-color:#0f1924 !important; border-color:{GRID} !important; color:{FG} !important; }}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [role="radiogroup"] label p {{ color:{FG} !important; }}
.block-container {{ padding-top: 4.5rem; padding-bottom: 2.5rem; max-width: 1500px; }}
@media (max-width: 900px) {{
    .block-container {{ padding-top: 4.25rem !important; padding-left: 1rem !important;
                        padding-right: 1rem !important; }}
    .mlab-hero {{ padding: 16px 16px; }}
    .mlab-title {{ font-size: 1.7rem; }}
    .mlab-sub {{ font-size: .9rem; }}
}}
.mlab-hero {{ border:1px solid {GRID}; background: linear-gradient(120deg, #12203180 0%, #0b101700 70%);
              border-radius:16px; padding:22px 26px; margin-bottom:14px; }}
.mlab-kicker {{ color:{ACCENT}; letter-spacing:.22em; font-size:.72rem; font-weight:700; text-transform:uppercase; }}
.mlab-title {{ font-size:2.25rem; font-weight:800; letter-spacing:-.02em; margin:.18rem 0 .1rem 0; color:{FG}; }}
.mlab-sub {{ color:{MUTED}; font-size:.98rem; max-width:1100px; line-height:1.55; }}
.mlab-card {{ border:1px solid {GRID}; background:{PANEL}cc; border-radius:14px; padding:16px 18px; }}
.mlab-callout {{ border-left:4px solid {ACCENT}; background:#0f1d2b; border-radius:10px;
                 padding:14px 18px; color:{FG}; line-height:1.55; }}
.mlab-callout.good {{ border-left-color:{GREEN}; background:#0f241f; }}
.mlab-callout.warn {{ border-left-color:{AMBER}; background:#251f10; }}
.mlab-callout.bad {{ border-left-color:{RED}; background:#251310; }}
.mlab-small {{ color:{MUTED}; font-size:.82rem; line-height:1.45; }}
.mlab-pill {{ display:inline-block; border:1px solid {GRID}; background:#0f1924; color:{MUTED};
              border-radius:999px; padding:3px 10px; font-size:.74rem; margin:2px 4px 2px 0; }}
.mlab-pill.ok {{ color:{GREEN}; border-color:#285746; }}
.mlab-pill.bad {{ color:{RED}; border-color:#6b3126; }}
[data-testid="stMetric"] {{ background:{PANEL}cc; border:1px solid {GRID}; border-radius:14px;
                            padding:12px 14px; }}
[data-testid="stMetricLabel"] {{ color:{MUTED}; }}
[data-testid="stMetricValue"] {{ color:{FG}; font-weight:750; font-size:1.55rem !important;
                                 line-height:1.2 !important; white-space:nowrap; }}
h1,h2,h3 {{ color:{FG}; letter-spacing:-.01em; }}
h2 {{ border-bottom:1px solid {GRID}; padding-bottom:.35rem; }}
.stTabs [data-baseweb="tab"] {{ color:{MUTED}; }}
.stTabs [aria-selected="true"] {{ color:{FG}; }}
code {{ color:#cfe1ff; }}
hr {{ border-color:{GRID}; }}
[data-testid="stDataFrame"] {{ border:1px solid {GRID}; border-radius:10px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# artifact helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=10, show_spinner=False)
def read_json(path: str) -> Any:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


@st.cache_data(ttl=20, show_spinner=False)
def read_parquet(path: str) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return pd.read_parquet(p)
    except Exception:
        return None


def resolve(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def inline_report_images(md: str) -> str:
    """Embed report figures as data URIs so the in-app preview shows them.

    The Markdown file itself uses repository-relative paths so it renders on
    GitHub; those paths are not valid URLs inside Streamlit.
    """
    def repl(match: re.Match[str]) -> str:
        alt, rel = match.group(1), match.group(2)
        if rel.startswith(("http://", "https://", "data:")):
            return match.group(0)
        p = (REPORT_DIR / rel).resolve() if not rel.startswith("/") else Path(rel)
        if not p.exists():
            return match.group(0)
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"![{alt}](data:{mime};base64,{b64})"

    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl, md)


def load_runs() -> list[dict[str, Any]]:
    idx = read_json(str(INDEX))
    return idx if isinstance(idx, list) else []


def load_current_run() -> dict[str, Any] | None:
    runs = load_runs()
    if runs:
        labels = [f"{r['run_id']}  ·  {r.get('n_configs', '?')} configs  ·  "
                  f"{r.get('runtime_sec', '?')}s" for r in runs]
        choice = st.sidebar.selectbox("Artifact run", labels, index=len(labels) - 1,
                                      help="Every entry is a completed local experiment run.")
        rid = runs[labels.index(choice)]["run_id"]
        doc = read_json(str(EXP_DIR / f"run_{rid}.json"))
        if doc:
            return doc
    return read_json(str(LATEST))


def load_tests() -> dict[str, Any] | None:
    return read_json(str(TESTS))


def manifest() -> list[dict[str, Any]]:
    items = read_json(str(MANIFEST))
    return items if isinstance(items, list) else []


def quality(date: str) -> dict[str, Any] | None:
    return read_json(str(QUALITY_DIR / f"quality_{date}.json"))


def fmt(v: Any, digits: int = 4, plus: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(x):
        return "—"
    if abs(x) >= 1000:
        return f"{x:,.1f}"
    return f"{x:+,.{digits}f}" if plus else f"{x:.{digits}f}"


def pct(v: Any, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def bps(v: Any, digits: int = 3) -> str:
    return f"{fmt(v, digits, plus=True)} bps"


def metric_card(col, label: str, value: str, help_text: str | None = None):
    with col:
        st.metric(label, value, help=help_text)


def callout(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="mlab-callout {kind}">{text}</div>', unsafe_allow_html=True)


def section_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"## {title}")
    if subtitle:
        st.markdown(f'<div class="mlab-small">{subtitle}</div>', unsafe_allow_html=True)


def plotly_style(fig: go.Figure, height: int = 350, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        font=dict(color=FG, size=11), title=title or "",
        margin=dict(l=10, r=10, t=38, b=10),
        legend=dict(bgcolor=PLOT_BG, bordercolor=GRID, borderwidth=1, font=dict(color=FG)),
        hoverlabel=dict(bgcolor=PANEL, font=dict(color=FG)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    return fig


def tests_banner() -> None:
    t = load_tests()
    if not t:
        st.markdown('<span class="mlab-pill bad">automated tests: not run yet</span>',
                    unsafe_allow_html=True)
        return
    tot = t.get("totals", {})
    failed = int(tot.get("failed", 0)) + int(tot.get("errors", 0))
    cls = "ok" if failed == 0 else "bad"
    st.markdown(
        f'<span class="mlab-pill {cls}">tests: {tot.get("passed", 0)} passed · '
        f'{failed} failed · {tot.get("skipped", 0)} skipped</span>'
        f'<span class="mlab-pill">last run {t.get("generated_at", "")}</span>',
        unsafe_allow_html=True)


def latest_tests_text() -> str:
    t = load_tests()
    if not t:
        return "not run yet"
    tot = t.get("totals", {})
    return (f"{tot.get('passed', 0)} passed / {tot.get('failed', 0)} failed / "
            f"{tot.get('skipped', 0)} skipped in {fmt(t.get('duration_sec'), 1)}s")


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------
def run_tests_action() -> None:
    with st.status("Running the pytest suite...", expanded=True) as status:
        try:
            cmd = [sys.executable, str(ROOT / "scripts" / "run_tests.py")]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
            status.write(proc.stdout[-4000:] or proc.stderr[-4000:])
            status.update(label="Test run finished", state="complete")
        except Exception as exc:  # noqa: BLE001
            status.update(label=f"Test runner failed: {exc}", state="error")
    st.cache_data.clear()
    st.rerun()


def run_suite_action(dates: list[str], horizons: list[int], primary: int,
                     features: list[str], models: list[str], controls: bool,
                     quick: bool = False) -> None:
    from mlab.config import LabConfig
    from mlab.experiments.runner import run_suite
    from mlab.reporting.report import generate_report

    cfg = LabConfig()
    cfg.primary_horizon_sec = int(primary)
    if quick:
        horizons = [primary]
        features = ["ofi", "micro"]
        models = ["ridge", "hgb_reg"]
        controls = False
    with st.status("Running the local research suite...", expanded=True) as status:
        try:
            def progress(msg: str) -> None:
                status.write(msg)

            doc = run_suite(dates=dates or None, horizons=horizons,
                            feature_sets=features, models=models, cfg=cfg,
                            progress=progress, save=True, run_controls=controls,
                            collect_predictions=True)
            status.write("generating Markdown + PDF report...")
            generate_report(doc)
            status.update(label="Research suite completed", state="complete")
        except Exception as exc:  # noqa: BLE001
            status.update(label=f"Suite failed: {exc}", state="error")
            st.code(traceback.format_exc(), language="text")
            return
    st.cache_data.clear()
    st.rerun()


def build_day_action(date: str, prefix_mb: float) -> None:
    from mlab.data.build import build_day
    with st.status(f"Building {date} (downloads if not cached)...", expanded=True) as status:
        try:
            r = build_day(date, bt_prefix_bytes=int(prefix_mb * 1024 * 1024), verbose=True)
            q = r.get("quality", {})
            status.write(f"{q.get('bars_rows', 0):,} one-second bars · "
                         f"{q.get('window_start')} → {q.get('window_end')} · "
                         f"quote coverage {q.get('quote_seconds_coverage')}")
            status.update(label="Dataset built", state="complete")
        except Exception as exc:  # noqa: BLE001
            status.update(label=f"Build failed: {exc}", state="error")
            st.code(traceback.format_exc(), language="text")
            return
    st.cache_data.clear()
    st.rerun()


def import_uploaded(file, date: str, label: str, synthetic: bool) -> None:
    from mlab.data.manifest import upsert_dataset
    from mlab.micro.features import add_targets, compute_features

    raw = file.getvalue()
    suffix = Path(file.name).suffix.lower()
    tmp = ROOT / "data" / "raw" / "uploads" / file.name
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(raw)
    if suffix == ".parquet":
        df = pd.read_parquet(tmp)
    elif suffix in (".csv", ".txt"):
        df = pd.read_csv(tmp)
    else:
        raise ValueError("only .parquet or .csv bars are supported")
    if df.empty:
        raise ValueError("uploaded file is empty")

    if "sec" not in df.columns:
        if "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
            df["sec"] = (dt.astype("datetime64[ns, UTC]").astype("int64") // 10**9)
        else:
            raise ValueError("bars need a `sec` (epoch seconds) or `datetime` column")
    df["sec"] = pd.to_numeric(df["sec"], errors="coerce")
    df = df.dropna(subset=["sec"]).copy()
    df["sec"] = df["sec"].astype(np.int64)
    for c in ["bid", "ask"]:
        if c not in df.columns:
            raise ValueError(f"bars need a `{c}` column (top-of-book price)")
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["bid", "ask"]).sort_values("sec").drop_duplicates("sec")
    if len(df) < 500:
        raise ValueError("need at least 500 one-second bars")
    if not (df["bid"] < df["ask"]).mean() > 0.95:
        raise ValueError("bid must be below ask for almost every row")
    if "mid" not in df.columns:
        df["mid"] = (df["bid"] + df["ask"]) / 2.0

    defaults = {
        "bid_qty": 1.0, "ask_qty": 1.0, "ofi_raw": 0.0,
        "bid_added": 0.0, "bid_removed": 0.0, "ask_added": 0.0, "ask_removed": 0.0,
        "buy_qty": 0.0, "sell_qty": 0.0, "buy_notional": 0.0, "sell_notional": 0.0,
        "n_trades": 0.0, "trade_qty": 0.0, "trade_notional": 0.0,
        "max_trade_notional": 0.0, "sum_sq_qty": 0.0, "trade_low": np.nan,
        "trade_high": np.nan, "trade_vwap": np.nan, "quote_age": 0.0,
    }
    for c, v in defaults.items():
        if c not in df.columns:
            df[c] = v
    missing_features = [c for c in FEATURE_SETS["trades"] if c not in df.columns]
    if missing_features:
        df = compute_features(df)
    if "fwd_ret_5" not in df.columns:
        df = add_targets(df)
        df = df.iloc[WARMUP_SEC:].reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["sec"], unit="s", utc=True)
    out = DATA_DIR / f"bars_BTCUSDT_{date}_upload.parquet"
    df.to_parquet(out, index=False)
    entry = {
        "id": f"upload_{date}_{int(datetime.now().timestamp())}",
        "label": label or f"Local upload · {date}",
        "source": "User-supplied local file", "exchange": "local", "symbol": "BTCUSDT",
        "date": date, "start": str(df["datetime"].min()), "end": str(df["datetime"].max()),
        "rows": int(len(df)), "path": str(out.relative_to(ROOT)), "synthetic": bool(synthetic),
        "origin": "upload", "kind": "bars",
        "description": ("User-imported one-second bars. " +
                        ("Marked SYNTHETIC and excluded from real-data experiments."
                         if synthetic else "Treated as real local data; verify provenance.")),
    }
    upsert_dataset(entry)
    st.success(f"Imported {len(df):,} bars. Synthetic flag: {synthetic}.")
    st.cache_data.clear()


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------
def section_overview(doc: dict[str, Any]) -> None:
    hero = (
        '<div class="mlab-hero">'
        '<div class="mlab-kicker">Local quantitative research platform</div>'
        '<div class="mlab-title">MICROSTRUCTURE LAB</div>'
        '<div class="mlab-sub">Limit-order-book dynamics, order flow, price formation and '
        'short-horizon alpha on Binance BTCUSDT USDT-M perpetual futures. Every number below '
        'is computed locally from public historical archives; all trading results are '
        'simulations after an explicit cost model.</div></div>'
    )
    st.markdown(hero, unsafe_allow_html=True)
    tests_banner()

    s = doc["summary"]
    h = s["headline"]
    v = doc["verdict"]
    ex = doc["execution"]["headline_taker"]
    panel = doc["panel"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    metric_card(c1, "Best test IC", fmt(h.get("best_test_ic"), 4),
                "Spearman rank IC on the untouched chronological test block.")
    metric_card(c2, "Bootstrap p", fmt(h.get("best_test_p_value"), 3),
                "Two-sided circular block-bootstrap p-value for IC = 0.")
    metric_card(c3, "Net bps / trade", fmt(h.get("headline_net_bps_per_trade"), 2),
                "Simulated taker execution after fees, spread, latency, impact and funding (bps per round-trip).")
    metric_card(c4, "DSR", fmt(h.get("deflated_sharpe_ratio"), 3),
                "Deflated Sharpe Ratio accounting for the number of trials.")
    metric_card(c5, "PBO", pct(h.get("pbo")), "Probability of backtest overfitting (CSCV).")
    metric_card(c6, "BH-significant", f"{s.get('bh_significant_configs', 0)} / {s.get('n_configs', 0)}",
                "Configurations with Benjamini–Hochberg q < 0.05.")

    kind = "good" if v.get("statistically_significant_prediction") else "warn"
    if v.get("economically_positive_after_costs"):
        kind = "good"
    elif v.get("statistically_significant_prediction"):
        kind = "warn"
    else:
        kind = "bad"
    callout(f"<b>Verdict.</b> {v.get('conclusion', '')}", kind)

    left, right = st.columns([1.35, 1.0])
    with left:
        section_header("Sample", "Four disjoint UTC windows covering different volatility regimes.")
        periods = panel.get("periods", [])
        if periods:
            p = pd.DataFrame(periods)
            fig = go.Figure(go.Bar(
                x=p["period"], y=p["rows"],
                text=[f"{int(r):,}" for r in p["rows"]], textposition="outside",
                marker_color=ACCENT, hovertemplate="%{x}<br>%{y:,} bars<extra></extra>",
            ))
            fig = plotly_style(fig, 300, "One-second bars per period")
            fig.update_yaxes(title="bars")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(p.rename(columns={"period": "period", "rows": "bars"}),
                         hide_index=True, width="stretch")
        st.markdown(
            f'<div class="mlab-small">Total: <b>{panel.get("rows", 0):,}</b> one-second bars · '
            f'{panel.get("n_datasets", 0)} real datasets · {panel.get("start", "")} → '
            f'{panel.get("end", "")}. Each dataset is a bookTicker prefix window, not a full '
            f'trading day; exact windows and archive caveats are in Market Microstructure.</div>',
            unsafe_allow_html=True)
    with right:
        section_header("Research protocol")
        st.markdown(
            f"""
<div class="mlab-card">
<b>Prediction target</b><br>
<span class="mlab-small">Forward mid-price return over the primary horizon
(<b>{doc['main']['primary_horizon']}s</b>), in basis points.</span><br><br>
<b>Validation</b><br>
<span class="mlab-small">Pooled chronological train / validation / test split
({doc['config']['train_frac']:.0%} / {doc['config']['val_frac']:.0%} /
{doc['config']['test_frac']:.0%}), purge gap = horizon + {doc['config']['embargo_sec']}s.
Hyper-parameters are selected on validation only; the test block is untouched.</span><br><br>
<b>Costs</b><br>
<span class="mlab-small">Taker both sides at {doc['config']['execution']['fee']['taker_fee_bps']:.1f} bps,
one-second latency, full quoted spread, square-root impact, funding.</span><br><br>
<b>Selection</b><br>
<span class="mlab-small">{doc['execution'].get('selection_rule', 'validation IC')}.</span>
</div>
""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="mlab-small"><b>Run</b> <code>{doc["run_id"]}</code><br>'
            f'<b>Created</b> {doc["created_at"]}<br>'
            f'<b>Runtime</b> {fmt(s.get("total_runtime_sec"), 1)} s · '
            f'<b>Configs</b> {s.get("n_configs")}</div>', unsafe_allow_html=True)

    st.markdown("---")
    section_header("Data integrity at a glance")
    rows = []
    for e in panel.get("datasets", []):
        q = quality(e.get("date", "")) or {}
        rows.append({
            "date": e.get("date"), "bars": e.get("rows"),
            "window (h)": q.get("window_hours"), "quote coverage": pct(q.get("quote_seconds_coverage")),
            "mean spread (bps)": fmt(q.get("mean_spread_bps"), 4),
            "updates/s": fmt(q.get("mean_updates_per_second"), 1),
            "archive segments": q.get("events", {}).get("bookTicker_archive_segments"),
            "discarded events": q.get("events", {}).get("bookTicker_discarded_events"),
            "kline corr": fmt((q.get("kline_cross_check") or {}).get("corr_mid_vs_close"), 6),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(
        '<div class="mlab-small">Kline correlation is an independent 1-minute close cross-check. '
        '“Discarded events” are disjoint archive fragments removed before feature construction; '
        'they are never used as separate observations.</div>', unsafe_allow_html=True)

    st.markdown("---")
    section_header("Artifact status")
    a, b, c = st.columns(3)
    with a:
        st.markdown(f"**Predictions**<br><span class='mlab-small'>{doc['artifacts'].get('predictions_long') or '—'}</span>",
                    unsafe_allow_html=True)
    with b:
        st.markdown(f"**Primary test block**<br><span class='mlab-small'>{doc['artifacts'].get('test_primary') or '—'}</span>",
                    unsafe_allow_html=True)
    with c:
        st.markdown(f"**Report**<br><span class='mlab-small'>{REPORT_DIR / 'research_report.pdf'}</span>",
                    unsafe_allow_html=True)


def section_microstructure(doc: dict[str, Any]) -> None:
    section_header("Market Microstructure",
                   "Real Binance BTCUSDT perpetual quotes, trades, depth snapshots and event-flow features.")
    entries = [e for e in manifest() if e.get("kind") == "bars" and not e.get("synthetic")]
    if not entries:
        st.warning("No real bar datasets registered. Build or import data in the sidebar.")
        return
    labels = [f"{e.get('date')} · {e.get('rows', 0):,} bars" for e in entries]
    choice = st.selectbox("Dataset", labels, index=0)
    entry = entries[labels.index(choice)]
    df = read_parquet(str(resolve(entry.get("path"))))
    if df is None or df.empty:
        st.error("Unable to read this dataset parquet.")
        return
    q = quality(entry.get("date", "")) or {}

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    metric_card(c1, "Bars", f"{len(df):,}")
    metric_card(c2, "Window", f"{fmt(q.get('window_hours'), 2)} h")
    metric_card(c3, "Quote coverage", pct(q.get("quote_seconds_coverage")))
    metric_card(c4, "Mean spread", f"{fmt(q.get('mean_spread_bps'), 4)} bps")
    metric_card(c5, "Median spread", f"{fmt(q.get('median_spread_bps'), 4)} bps")
    metric_card(c6, "Updates / s", fmt(q.get("mean_updates_per_second"), 1))

    tabs = st.tabs(["Quotes & spread", "Order flow", "Depth & liquidity", "Feature definitions", "Quality report"])
    with tabs[0]:
        step = max(1, len(df) // 12000)
        d = df.iloc[::step]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["mid"], name="mid-price",
                                 line=dict(color=ACCENT, width=1.2)), secondary_y=False)
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["rel_spread_bps"], name="relative spread (bps)",
                                 line=dict(color=AMBER, width=0.8), opacity=0.7), secondary_y=True)
        fig = plotly_style(fig, 420, "Mid-price and quoted relative spread (UTC)")
        fig.update_yaxes(title_text="price (USDT)", secondary_y=False)
        fig.update_yaxes(title_text="spread (bps)", secondary_y=True, showgrid=False)
        st.plotly_chart(fig, width="stretch")

        fig2 = make_subplots(rows=1, cols=2, subplot_titles=("Relative spread distribution",
                                                            "Top-of-book depth"))
        fig2.add_trace(go.Histogram(x=df["rel_spread_bps"], nbinsx=80, marker_color=AMBER,
                                    name="spread"), row=1, col=1)
        fig2.add_trace(go.Histogram(x=np.log1p(df["bid_qty"] + df["ask_qty"]), nbinsx=80,
                                    marker_color=GREEN, name="log depth"), row=1, col=2)
        fig2 = plotly_style(fig2, 300)
        fig2.update_xaxes(title_text="bps", row=1, col=1)
        fig2.update_xaxes(title_text="ln(1 + top-of-book qty)", row=1, col=2)
        st.plotly_chart(fig2, width="stretch")

    with tabs[1]:
        step = max(1, len(df) // 10000)
        d = df.iloc[::step]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Normalized OFI (1s)", "Queue imbalance and microprice deviation"))
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["ofi_norm"], name="OFI (normalized)",
                                 line=dict(color=PURPLE, width=0.7)), row=1, col=1)
        fig.add_hline(y=0, line_color=GRID, row=1, col=1)
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["qimb"], name="queue imbalance",
                                 line=dict(color=ACCENT, width=0.7)), row=2, col=1)
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["micro_dev_bps"], name="microprice dev (bps)",
                                 line=dict(color=AMBER, width=0.7)), row=2, col=1)
        fig = plotly_style(fig, 520)
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        metric_card(c1, "OFI std", fmt(df["ofi_norm"].std(), 3))
        metric_card(c2, "Mean |OFI|", fmt(df["ofi_norm"].abs().mean(), 4))
        metric_card(c3, "Trade seconds", pct((df["n_trades"] > 0).mean()))
        st.markdown(
            '<div class="mlab-small">OFI is the Cont–Kukanov–Stoikov top-of-book event sum, '
            'normalised by the trailing 300s median top-of-book depth. Positive OFI means net '
            'buy-side pressure at the touch. Queue imbalance and microprice deviation are '
            'instantaneous state variables, not forecasts.</div>', unsafe_allow_html=True)

    with tabs[2]:
        depth_cols = [c for c in ["depth_imb_1", "depth_imb_2", "depth_imb_5", "depth_slope"]
                      if c in df.columns]
        if depth_cols:
            step = max(1, len(df) // 9000)
            d = df.iloc[::step]
            fig = go.Figure()
            for i, c in enumerate(depth_cols):
                fig.add_trace(go.Scatter(x=d["datetime"], y=d[c], name=c,
                                         line=dict(width=0.8, color=[ACCENT, GREEN, PURPLE, AMBER][i % 4])))
            fig.add_hline(y=0, line_color=GRID)
            fig = plotly_style(fig, 380, "Banded depth imbalance from 30s bookDepth snapshots")
            st.plotly_chart(fig, width="stretch")
        c1, c2, c3, c4 = st.columns(4)
        metric_card(c1, "Depth snapshots", f"{q.get('depth_snapshot_seconds', 0):,}")
        metric_card(c2, "Depth max age", f"{fmt(q.get('depth_max_age_sec'), 0)} s")
        metric_card(c3, "Depth band coverage", pct(q.get("depth_band_coverage")))
        metric_card(c4, "Crossed events", f"{q.get('crossed_events', 0):,}")
        st.markdown(
            '<div class="mlab-small">bookDepth is a 30-second aggregated snapshot in ±1..5% '
            'notional bands, forward-filled between snapshots. It is not a full L2 diff stream; '
            'the separate <code>L2OrderBook</code> module supports gap-aware reconstruction from '
            'user-supplied snapshots/diffs.</div>', unsafe_allow_html=True)

    with tabs[3]:
        st.markdown("**Core formulas**")
        st.latex(r"\mathrm{mid}_t=\frac{b_t+a_t}{2},\qquad "
                 r"\mathrm{microprice}_t=\frac{b_t q^a_t+a_t q^b_t}{q^b_t+q^a_t}")
        st.latex(r"\mathrm{OFI}_t=\sum_{n\in t}\left["
                 r"\mathbf{1}_{b_n\ge b_{n-1}}q^b_n-\mathbf{1}_{b_n\le b_{n-1}}q^b_{n-1}"
                 r"-\mathbf{1}_{a_n\le a_{n-1}}q^a_n+\mathbf{1}_{a_n\ge a_{n-1}}q^a_{n-1}\right]")
        st.latex(r"y^{(h)}_t=\frac{\mathrm{mid}_{t+h}-\mathrm{mid}_t}{\mathrm{mid}_t}\times 10^4\ \mathrm{bps}")
        st.markdown(
            '<div class="mlab-small">Feature groups are nested: <code>ofi</code> → '
            '<code>micro</code> → <code>depth</code> → <code>trades</code>; '
            '<code>baseline</code> is a separate past-return/volatility benchmark. '
            'All features at <i>t</i> use information available by the end of second <i>t</i>; '
            'targets start strictly after <i>t</i>.</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(
            [{"feature": k, "definition": v} for k, v in FEATURE_DESCRIPTIONS.items()]),
            hide_index=True, width="stretch", height=430)

    with tabs[4]:
        if q:
            important = {
                "rows": q.get("bars_rows"), "window_start": q.get("window_start"),
                "window_end": q.get("window_end"), "window_hours": q.get("window_hours"),
                "quote_seconds_coverage": q.get("quote_seconds_coverage"),
                "mean_spread_bps": q.get("mean_spread_bps"),
                "p99_spread_bps": q.get("p99_spread_bps"),
                "stale_quote_frac_gt5s": q.get("stale_quote_frac_gt5s"),
                "zero_spread_frac": q.get("zero_spread_frac"),
                "trade_second_coverage": q.get("trade_second_coverage"),
                "volume_btc": q.get("volume_btc"),
                "notional_usd": q.get("notional_usd"),
                "buy_volume_frac": q.get("buy_volume_frac"),
                "archive_segments": q.get("events", {}).get("bookTicker_archive_segments"),
                "discarded_events": q.get("events", {}).get("bookTicker_discarded_events"),
                "kline_cross_check": q.get("kline_cross_check"),
            }
            st.json(important)
            st.markdown(f'<div class="mlab-small">{q.get("bookTicker_archive_note", "")}</div>',
                        unsafe_allow_html=True)
        else:
            st.info("No quality JSON for this dataset.")


def _results_frame(doc: dict[str, Any]) -> pd.DataFrame:
    qmap = {r["id"]: r for r in doc["main"].get("multiple_testing", [])}
    rows = []
    for r in doc["main"]["results"]:
        ci = r.get("test_ci", {}) or {}
        q = qmap.get(r["id"], {})
        rows.append({
            "id": r["id"], "horizon": r["horizon"], "features": r["feature_set"],
            "model": r["model"], "val_ic": (r.get("val") or {}).get("spearman_ic"),
            "test_ic": (r.get("test") or {}).get("spearman_ic"),
            "ci_low": ci.get("ci_low"), "ci_high": ci.get("ci_high"),
            "p_value": ci.get("p_value"), "q_value": q.get("q_value_bh"),
            "r2_oos": (r.get("test") or {}).get("r2_oos"),
            "dir_acc": (r.get("test") or {}).get("direction_accuracy"),
            "long_short_bps": (r.get("test") or {}).get("long_short_spread_bps"),
            "n_test": r.get("n_test"), "fit_s": r.get("fit_seconds"),
            "score_type": r.get("score_type"),
        })
    return pd.DataFrame(rows)


def section_experiments(doc: dict[str, Any]) -> None:
    section_header("Research Experiments",
                   "The full grid is stored in the run artifact. The test block is never used for selection.")
    df = _results_frame(doc)
    primary = doc["main"]["primary_horizon"]
    horizons = sorted(df["horizon"].unique().tolist())
    default_h = primary if primary in horizons else horizons[0]
    c1, c2, c3 = st.columns([1, 1.4, 1.4])
    with c1:
        h = st.selectbox("Horizon (s)", horizons, index=horizons.index(default_h))
    with c2:
        fs_all = [f for f in ["baseline", "ofi", "micro", "depth", "trades"] if f in set(df["features"])]
        fs_sel = st.multiselect("Feature sets", fs_all, default=fs_all)
    with c3:
        m_all = list(dict.fromkeys(df["model"]))
        m_sel = st.multiselect("Models", m_all, default=m_all)
    sub = df[(df["horizon"] == h) & df["features"].isin(fs_sel) & df["model"].isin(m_sel)].copy()
    if sub.empty:
        st.info("No configurations for this filter.")
        return

    s = doc["summary"]
    v = doc["verdict"]
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Configurations", f"{len(df):,}")
    metric_card(c2, "BH q < 0.05", f"{s.get('bh_significant_configs', 0)} / {s.get('n_configs', 0)}")
    metric_card(c3, "Selected config", str(s.get("headline", {}).get("best_config", "—")))
    metric_card(c4, "Selected test IC", fmt(s.get("headline", {}).get("best_test_ic"), 4))
    callout(
        f"Selection rule: <b>{doc['execution'].get('selection_rule', 'validation IC')}</b>. "
        f"The table below includes the untouched test IC for every configuration; the "
        f"validation-selected winner is highlighted. Multiple-testing q-values are "
        f"Benjamini–Hochberg across all {s.get('n_configs', len(df))} configurations.",
        "info")

    # heatmap
    fig = go.Figure(go.Heatmap(
        z=[sub[sub["features"] == f].set_index("model")["test_ic"].reindex(m_sel).tolist()
           for f in fs_sel],
        x=m_sel, y=fs_sel, colorscale="RdBu", zmid=0,
        text=[[fmt(x, 3) for x in row] for row in
              [sub[sub["features"] == f].set_index("model")["test_ic"].reindex(m_sel).tolist()
               for f in fs_sel]],
        texttemplate="%{text}", colorbar=dict(title="IC"),
        hovertemplate="features=%{y}<br>model=%{x}<br>test IC=%{z:.4f}<extra></extra>",
    ))
    fig = plotly_style(fig, 380, f"Test-block Spearman IC · horizon {h}s")
    st.plotly_chart(fig, width="stretch")

    show = sub.sort_values("test_ic", ascending=False).copy()
    show["selected"] = np.where(show["id"] == s.get("headline", {}).get("best_config"), "★", "")
    display = show[["selected", "features", "model", "val_ic", "test_ic", "ci_low", "ci_high",
                    "p_value", "q_value", "r2_oos", "dir_acc", "long_short_bps", "n_test", "fit_s"]]
    st.dataframe(
        display, hide_index=True, width="stretch", height=420,
        column_config={
            "val_ic": st.column_config.NumberColumn("val IC", format="%.4f"),
            "test_ic": st.column_config.NumberColumn("test IC", format="%.4f"),
            "ci_low": st.column_config.NumberColumn("CI low", format="%.4f"),
            "ci_high": st.column_config.NumberColumn("CI high", format="%.4f"),
            "p_value": st.column_config.NumberColumn("p", format="%.4f"),
            "q_value": st.column_config.NumberColumn("BH q", format="%.4f"),
            "r2_oos": st.column_config.NumberColumn("OOS R²", format="%.4f"),
            "dir_acc": st.column_config.NumberColumn("dir. acc.", format="%.3f"),
            "long_short_bps": st.column_config.NumberColumn("L/S bps", format="%.3f"),
            "fit_s": st.column_config.NumberColumn("fit (s)", format="%.2f"),
        })
    st.markdown(
        '<div class="mlab-small">A high test IC is not, by itself, economic alpha. '
        'The execution section applies explicit costs and shows whether the signal survives '
        'the one-second implementation delay.</div>', unsafe_allow_html=True)

    st.markdown("---")
    section_header("Persistence across periods")
    pers = doc.get("persistence", {})
    psum = pd.DataFrame(pers.get("summary", []))
    if not psum.empty:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.dataframe(psum, hide_index=True, width="stretch",
                         column_config={
                             "within_period_mean_ic": st.column_config.NumberColumn(format="%.4f"),
                             "cross_period_mean_ic": st.column_config.NumberColumn(format="%.4f"),
                             "within_period_positive_share": st.column_config.NumberColumn(format="%.2f"),
                             "cross_period_positive_share": st.column_config.NumberColumn(format="%.2f"),
                         })
        with c2:
            fig = go.Figure()
            for i, fs in enumerate(psum["feature_set"].unique()):
                d = psum[psum["feature_set"] == fs]
                fig.add_trace(go.Bar(x=d["model"], y=d["cross_period_mean_ic"], name=fs,
                                     marker_color=[ACCENT, GREEN, PURPLE][i % 3]))
            fig.add_hline(y=0, line_color=GRID)
            fig = plotly_style(fig, 300, "Cross-period mean IC (train earlier days → next day)")
            fig.update_yaxes(title="mean IC")
            st.plotly_chart(fig, width="stretch")
        st.markdown(
            '<div class="mlab-small">Within-period = train on the first 60% of a day, validate on '
            '10%, test on the last 30%. Cross-period = train on all earlier periods, test on the '
            'next period. A relation that only works in one regime is not a stable effect.</div>',
            unsafe_allow_html=True)

    st.markdown("---")
    section_header("Walk-forward validation")
    wf = doc.get("walk_forward", {})
    wsum = pd.DataFrame(wf.get("summary", []))
    folds = pd.DataFrame(wf.get("folds", []))
    if not folds.empty:
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.dataframe(wsum, hide_index=True, width="stretch",
                         column_config={
                             "mean_ic": st.column_config.NumberColumn(format="%.4f"),
                             "std_ic": st.column_config.NumberColumn(format="%.4f"),
                         })
        with c2:
            fig = go.Figure()
            for i, (fs, model) in enumerate([("ofi", "ridge"), ("trades", "ridge"),
                                             ("trades", "hgb_reg")]):
                d = folds[(folds["feature_set"] == fs) & (folds["model"] == model)]
                if not d.empty:
                    fig.add_trace(go.Scatter(x=d["fold"], y=d["ic_spearman"], mode="lines+markers",
                                             name=f"{fs} · {model}",
                                             line=dict(color=[ACCENT, GREEN, PURPLE][i])))
            fig.add_hline(y=0, line_color=GRID)
            fig = plotly_style(fig, 320, "Out-of-sample IC by expanding fold")
            fig.update_xaxes(title="fold")
            fig.update_yaxes(title="IC")
            st.plotly_chart(fig, width="stretch")
        st.markdown(
            f'<div class="mlab-small">Positive folds for trades · Ridge: '
            f'<b>{s.get("walk_forward_trades_ridge_positive_folds")} / '
            f'{s.get("walk_forward_trades_ridge_folds")}</b>. Each fold trains only on the past '
            f'(with purge gap) and tests on the next contiguous block.</div>',
            unsafe_allow_html=True)

    st.markdown("---")
    section_header("Parameter sensitivity")
    sens = doc.get("sensitivity", {})
    hs = pd.DataFrame(sens.get("horizon_sensitivity", []))
    ws = pd.DataFrame(sens.get("ofi_window_sensitivity", []))
    if not hs.empty:
        fig = go.Figure()
        for i, fs in enumerate(hs["feature_set"].unique()):
            d = hs[hs["feature_set"] == fs].sort_values("horizon_sec")
            fig.add_trace(go.Scatter(
                x=d["horizon_sec"], y=d["ic_spearman"], mode="lines+markers", name=f"{fs} · Ridge",
                error_y=dict(type="data", symmetric=False,
                             array=d["ci_high"] - d["ic_spearman"],
                             arrayminus=d["ic_spearman"] - d["ci_low"]),
                line=dict(color=[ACCENT, GREEN][i % 2])))
        fig.add_hline(y=0, line_color=GRID)
        fig = plotly_style(fig, 330, "IC decay across prediction horizons (95% block-bootstrap CI)")
        fig.update_xaxes(title="horizon (s)", type="log")
        fig.update_yaxes(title="test IC")
        st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        if not ws.empty:
            st.dataframe(ws, hide_index=True, width="stretch",
                         column_config={
                             "ic_spearman": st.column_config.NumberColumn(format="%.4f"),
                             "p_value": st.column_config.NumberColumn(format="%.4f"),
                         })
    with c2:
        st.markdown(
            '<div class="mlab-small">Sensitivity checks repeat the same purged protocol for '
            'horizons 1–120s and for OFI aggregation windows 1–60s. The conclusion should not '
            'depend on a single arbitrary horizon or window. Short horizons show the strongest '
            'rank IC, which is also where execution costs and latency bite hardest.</div>',
            unsafe_allow_html=True)


def section_model(doc: dict[str, Any]) -> None:
    section_header("Model Analysis", "What the selected model uses, how it behaves, and where it fails.")
    best = doc["main"]["best"]
    h = doc["summary"]["headline"]
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Selected model", str(best.get("id", "—")))
    metric_card(c2, "Validation IC", fmt((best.get("val") or {}).get("spearman_ic"), 4))
    metric_card(c3, "Test IC", fmt((best.get("test") or {}).get("spearman_ic"), 4))
    metric_card(c4, "Bootstrap p", fmt((best.get("test_ci") or {}).get("p_value"), 3))
    st.markdown(
        f'<div class="mlab-small">Best parameters: <code>{json.dumps(best.get("best_params", {}))}</code> · '
        f'{best.get("n_features")} features · trained on {best.get("n_train", 0):,} rows · '
        f'validation {best.get("n_val", 0):,} · test {best.get("n_test", 0):,}.</div>',
        unsafe_allow_html=True)

    left, right = st.columns([1, 1.25])
    with left:
        section_header("Feature information")
        fs = best.get("feature_set", "micro")
        tp = read_parquet(str(resolve((doc.get("artifacts") or {}).get("test_primary"))))
        if tp is not None and "y" in tp.columns:
            cols = [c for c in FEATURE_SETS.get(fs, []) if c in tp.columns]
            vals = []
            for c in cols:
                x = pd.to_numeric(tp[c], errors="coerce")
                ok = x.notna() & tp["y"].notna()
                if ok.sum() > 50 and x[ok].std() > 1e-12:
                    vals.append((c, float(x[ok].corr(tp.loc[ok, "y"], method="spearman"))))
            vals.sort(key=lambda z: -abs(z[1]))
            if vals:
                fig = go.Figure(go.Bar(
                    x=[v[1] for v in vals], y=[v[0] for v in vals], orientation="h",
                    marker_color=[GREEN if v[1] > 0 else RED for v in vals]))
                fig = plotly_style(fig, max(300, 26 * len(vals)),
                                   f"Univariate test-block IC · {fs} features")
                fig.update_xaxes(title="Spearman IC vs forward return")
                st.plotly_chart(fig, width="stretch")
        imp = best.get("importance")
        if imp and imp.get("values"):
            st.markdown(f"**Stored model importance** ({imp.get('kind')})")
            st.dataframe(pd.DataFrame(imp["values"]), hide_index=True, width="stretch")
        st.markdown(
            '<div class="mlab-small">Univariate IC is descriptive: it ignores correlations among '
            'features. The model can still use a feature with a small marginal IC through an '
            'interaction. Coefficients for linear models are standardised because features are '
            'scaled on the training block.</div>', unsafe_allow_html=True)

    with right:
        section_header("Forecast diagnostics")
        if tp is not None and "y" in tp.columns:
            pred_col = f"pred__{best.get('feature_set')}__{best.get('model')}"
            if pred_col in tp.columns:
                d = tp[[pred_col, "y"]].dropna().rename(columns={pred_col: "pred"})
                if len(d) > 50:
                    step = max(1, len(d) // 6000)
                    dd = d.iloc[::step]
                    fig = go.Figure(go.Scattergl(
                        x=dd["pred"], y=dd["y"], mode="markers",
                        marker=dict(size=3, color=ACCENT, opacity=0.35),
                        hovertemplate="pred=%{x:.3f} bps<br>realised=%{y:.3f} bps<extra></extra>"))
                    fig.add_hline(y=0, line_color=GRID)
                    fig.add_vline(x=0, line_color=GRID)
                    fig = plotly_style(fig, 300, "Prediction vs realised forward return (test block)")
                    fig.update_xaxes(title="prediction")
                    fig.update_yaxes(title="realised (bps)")
                    st.plotly_chart(fig, width="stretch")

                    q = pd.qcut(d["pred"].rank(method="first"), 10, labels=False)
                    dec = d.groupby(q).agg(mean_pred=("pred", "mean"), mean_y=("y", "mean"),
                                           n=("y", "size")).reset_index()
                    fig2 = go.Figure(go.Bar(x=dec["mean_pred"], y=dec["mean_y"],
                                            marker_color=[GREEN if v > 0 else RED for v in dec["mean_y"]]))
                    fig2.add_hline(y=0, line_color=GRID)
                    fig2 = plotly_style(fig2, 280, "Realised return by predicted-return decile")
                    fig2.update_xaxes(title="mean prediction in decile (bps)")
                    fig2.update_yaxes(title="mean realised (bps)")
                    st.plotly_chart(fig2, width="stretch")
                    c1, c2, c3 = st.columns(3)
                    metric_card(c1, "Calibration slope", fmt((best.get("test") or {}).get("calibration_slope"), 3))
                    metric_card(c2, "Direction acc.", pct((best.get("test") or {}).get("direction_accuracy")))
                    metric_card(c3, "OOS R²", fmt((best.get("test") or {}).get("r2_oos"), 4))
        else:
            st.info("Primary test parquet not available for this run.")

    st.markdown("---")
    section_header("Incremental information by feature block")
    d = _results_frame(doc)
    h = doc["main"]["primary_horizon"]
    d = d[(d["horizon"] == h) & d["model"].isin(["ridge", "hgb_reg"])]
    if not d.empty:
        fig = go.Figure()
        for i, model in enumerate(["ridge", "hgb_reg"]):
            dd = d[d["model"] == model]
            order = [f for f in ["baseline", "ofi", "micro", "depth", "trades"] if f in set(dd["features"])]
            dd = dd.set_index("features").reindex(order).reset_index()
            fig.add_trace(go.Scatter(x=dd["features"], y=dd["test_ic"], mode="lines+markers",
                                     name=model, line=dict(color=[ACCENT, GREEN][i])))
        fig.add_hline(y=0, line_color=GRID)
        fig = plotly_style(fig, 300, f"Test IC by cumulative feature block · horizon {h}s")
        fig.update_yaxes(title="test IC")
        st.plotly_chart(fig, width="stretch")
    st.markdown(
        '<div class="mlab-small">The nested design measures the incremental value of each block. '
        'A larger block is only useful if it improves out-of-sample IC; the chart also shows '
        'that the depth and trade-flow proxies are noisy and do not automatically add value.</div>',
        unsafe_allow_html=True)

    st.markdown("---")
    section_header("Conditional performance by regime")
    reg = doc.get("regimes", {}).get("by", {})
    if reg:
        dims = list(reg.keys())
        dim = st.selectbox("Regime dimension", dims)
        rdf = pd.DataFrame(reg.get(dim, []))
        if not rdf.empty:
            c1, c2 = st.columns([1.1, 1])
            with c1:
                st.dataframe(rdf, hide_index=True, width="stretch",
                             column_config={
                                 "ic_spearman": st.column_config.NumberColumn(format="%.4f"),
                                 "ci_low": st.column_config.NumberColumn(format="%.4f"),
                                 "ci_high": st.column_config.NumberColumn(format="%.4f"),
                                 "p_value": st.column_config.NumberColumn(format="%.3f"),
                                 "direction_accuracy": st.column_config.NumberColumn(format="%.3f"),
                                 "long_short_spread_bps": st.column_config.NumberColumn(format="%.2f"),
                             })
            with c2:
                fig = go.Figure(go.Bar(
                    x=rdf["regime"], y=rdf["ic_spearman"],
                    marker_color=[GREEN if v > 0 else RED for v in rdf["ic_spearman"]],
                    error_y=dict(type="data", symmetric=False,
                                 array=rdf["ci_high"] - rdf["ic_spearman"],
                                 arrayminus=rdf["ic_spearman"] - rdf["ci_low"])))
                fig.add_hline(y=0, line_color=GRID)
                fig = plotly_style(fig, 320, f"Conditional IC · {dim}")
                fig.update_yaxes(title="IC")
                st.plotly_chart(fig, width="stretch")
    else:
        st.info("No regime table in this run.")


def section_execution(doc: dict[str, Any]) -> None:
    section_header("Execution Analysis",
                   "Prediction is separated from simulated trading. Costs, latency and selection risk are explicit.")
    ex = doc["execution"]["headline_taker"]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    metric_card(c1, "Trades", f"{ex.get('n_trades', 0):,}")
    metric_card(c2, "Gross bps", fmt(ex.get("mean_gross_bps"), 3),
                "Executable gross PnL per round-trip, in basis points.")
    metric_card(c3, "Net bps", fmt(ex.get("mean_net_bps"), 3),
                "Net PnL per round-trip after fees, spread, latency, impact and funding.")
    metric_card(c4, "All-in bps", fmt(ex.get("mean_all_in_cost_bps"), 3),
                "Total wedge between the mid-price move and realised net PnL.")
    metric_card(c5, "Per-trade Sharpe", fmt(ex.get("net_sharpe_per_trade"), 2))
    _be = doc["execution"].get("breakeven_taker_fee_bps")
    metric_card(c6, "Break-even fee",
                f"{fmt(_be, 2)} bps/side" if _be is not None else "none")
    callout(
        f"<b>Simulated taker execution.</b> Signal <code>{doc['execution'].get('selected_config')}</code>. "
        f"Fees are charged on both sides; the quoted spread is crossed; impact uses a square-root "
        f"model at ${doc['config']['execution']['order_notional_usd']:,.0f} order size; latency is "
        f"{doc['config']['execution']['latency_sec']:.0f}s. These are hypothetical results, not "
        f"actual trading. The annualised Sharpe in the table is a mechanical extrapolation from a "
        f"short test window; use net bps/trade and per-trade Sharpe for economic interpretation.",
        "warn")

    left, right = st.columns([1.1, 1])
    with left:
        section_header("Cost bridge")
        fees = ex.get("mean_fee_bps") or 0.0
        impact = ex.get("mean_impact_bps") or 0.0
        funding = ex.get("mean_funding_bps") or 0.0
        gross = ex.get("mean_gross_bps") or 0.0
        net = ex.get("mean_net_bps") or 0.0
        fig = go.Figure(go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "total"],
            x=["Executable gross", "Fees", "Impact", "Funding", "Net"],
            y=[gross, -fees, -impact, -funding, None],
            text=[f"{gross:+.2f}", f"{-fees:+.2f}", f"{-impact:+.2f}",
                  f"{-funding:+.2f}", f"{net:+.2f}"],
            textposition="outside",
            connector=dict(line=dict(color=GRID)),
            increasing=dict(marker_color=GREEN), decreasing=dict(marker_color=RED),
            totals=dict(marker_color=ACCENT),
        ))
        fig = plotly_style(fig, 340, "Mean PnL per trade: gross to net (bps)")
        fig.update_yaxes(title="bps per trade")
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            f'<div class="mlab-small">The quoted spread is already embedded in executable gross '
            f'(entry at ask/bid, exit at bid/ask), so the descriptive half-spread component '
            f'({fmt(ex.get("mean_spread_cost_bps"), 3)} bps) is not deducted a second time. '
            f"Bootstrap 95% CI on net PnL: "
            f'[{fmt((ex.get("bootstrap_net_bps") or {}).get("ci_low"), 3)}, '
            f'{fmt((ex.get("bootstrap_net_bps") or {}).get("ci_high"), 3)}] bps.</div>',
            unsafe_allow_html=True)
    with right:
        section_header("Implementation gap")
        st.markdown(
            f"""
<div class="mlab-card">
<b>Forecast target:</b> t → t+h<br>
<b>Executable entry:</b> t+1 (after the bar closes)<br>
<b>Exit:</b> t+1+h<br><br>
<span class="mlab-small">The rank IC is measured on the forecast target. The execution engine
can only act one second later, so a fast-decaying signal loses part of its edge before the
first fill. The observed gap between forecast hit rate and executable hit rate is an
implementation shortfall, not a data inconsistency.</span><br><br>
<b>Mid move in trade direction:</b> {bps(ex.get("mean_mid_move_bps"))}<br>
<b>Executable hit rate:</b> {pct(ex.get("mean_trade_direction_hit_rate"))}<br>
<b>Direction accuracy vs target:</b> {pct((doc["main"]["best"].get("test") or {}).get("direction_accuracy"))}<br>
<b>Long share:</b> {pct(ex.get("long_share"))}
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    section_header("Cost and latency sensitivity")
    sens = doc["execution"]["cost_sensitivity"]
    c1, c2 = st.columns(2)
    with c1:
        rows = [r for r in sens.get("fee_sensitivity", []) if r.get("net_bps") is not None]
        fig = go.Figure(go.Scatter(x=[r["taker_fee_bps"] for r in rows],
                                   y=[r["net_bps"] for r in rows], mode="lines+markers",
                                   line=dict(color=ACCENT, width=2)))
        fig.add_hline(y=0, line_color=GRID)
        be = doc["execution"].get("breakeven_taker_fee_bps")
        if be is not None:
            fig.add_vline(x=be, line_dash="dash", line_color=GREEN,
                          annotation_text=f"break-even {be:.2f} bps")
        fig = plotly_style(fig, 320, "Net PnL vs taker fee (per side)")
        fig.update_xaxes(title="taker fee (bps/side)")
        fig.update_yaxes(title="mean net bps/trade")
        st.plotly_chart(fig, width="stretch")
    with c2:
        rows = [r for r in sens.get("latency_sensitivity", []) if r.get("net_bps") is not None]
        fig = go.Figure(go.Scatter(x=[r["latency_sec"] for r in rows],
                                   y=[r["net_bps"] for r in rows], mode="lines+markers",
                                   line=dict(color=AMBER, width=2)))
        fig.add_hline(y=0, line_color=GRID)
        fig = plotly_style(fig, 320, "Net PnL vs execution latency")
        fig.update_xaxes(title="latency (s)")
        fig.update_yaxes(title="mean net bps/trade")
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    section_header("Robustness of the execution conclusion")
    c1, c2, c3 = st.columns(3)
    drift = doc["execution"].get("drift_benchmarks", {})
    with c1:
        st.markdown("**Constant-side drift benchmarks**")
        rows = []
        for lab, r in drift.items():
            rows.append({"strategy": lab, "trades": r.get("n_trades"),
                         "gross bps": r.get("mean_gross_bps"), "net bps": r.get("mean_net_bps")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"gross bps": st.column_config.NumberColumn(format="%.3f"),
                                    "net bps": st.column_config.NumberColumn(format="%.3f")})
        st.markdown('<div class="mlab-small">The test window had a non-zero mid-price drift. '
                    'A constant long or short position is the correct null benchmark.</div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown("**Random-sign control**")
        rs = doc["execution"].get("random_sign_control", {})
        st.markdown(
            f'<div class="mlab-small">Reps: {rs.get("reps")}<br>'
            f'Random mean net: {bps(rs.get("mean_net_bps"))}<br>'
            f'Random 95th percentile: {bps(rs.get("p95_net_bps"))}<br>'
            f'p(observed ≥ random): {fmt(rs.get("p_value_observed_ge_random"), 3)}</div>',
            unsafe_allow_html=True)
    with c3:
        st.markdown("**Selection risk**")
        dsr = doc["execution"].get("deflated_sharpe", {})
        pbo = doc["execution"].get("pbo", {})
        st.markdown(
            f'<div class="mlab-small">Deflated Sharpe: <b>{fmt(dsr.get("dsr"), 3)}</b><br>'
            f'PBO: <b>{pct(pbo.get("pbo"))}</b> over {pbo.get("n_configs", 0)} configs '
            f'({pbo.get("n_combos", 0)} CSCV splits)<br>'
            f'Trial Sharpe variance: {fmt(dsr.get("sr0"), 3)} (SR0)</div>',
            unsafe_allow_html=True)
        st.markdown('<div class="mlab-small">DSR near zero means the observed Sharpe is not '
                    'distinguishable from the best of many trials. PBO high means the '
                    'validation-selected config often underperforms out of sample.</div>',
                    unsafe_allow_html=True)

    eq = ex.get("equity_curve") or []
    if len(eq) > 2:
        st.markdown("---")
        section_header("Simulated net equity")
        fig = go.Figure(go.Scatter(x=np.arange(1, len(eq) + 1), y=(np.array(eq) - 1) * 1e4,
                                   mode="lines", line=dict(color=RED if net < 0 else GREEN, width=1.6)))
        fig.add_hline(y=0, line_color=GRID)
        fig = plotly_style(fig, 330, "Cumulative net PnL (bps), non-overlapping trades")
        fig.update_xaxes(title="trade number")
        fig.update_yaxes(title="cumulative net bps")
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            '<div class="mlab-small">Hypothetical simulation after fees, spread, latency, impact '
            'and funding. No queue position, no partial fills, no exchange outages. '
            'Not investment advice and not an actual track record.</div>',
            unsafe_allow_html=True)

    cm = pd.DataFrame(doc["execution"].get("config_matrix", []))
    if not cm.empty:
        st.markdown("---")
        section_header("Configuration matrix")
        st.dataframe(cm.head(20), hide_index=True, width="stretch",
                     column_config={
                         "mean_gross_bps": st.column_config.NumberColumn(format="%.3f"),
                         "mean_net_bps": st.column_config.NumberColumn(format="%.3f"),
                         "hit_rate": st.column_config.NumberColumn(format="%.3f"),
                         "net_sharpe_annualised": st.column_config.NumberColumn(format="%.2f"),
                     })


def section_robustness(doc: dict[str, Any]) -> None:
    section_header("Robustness Laboratory",
                   "Negative controls, randomized data, adversarial validation, Hawkes extension and automated tests.")
    rb = doc.get("robustness", {})
    proto = rb.get("protocol", {})
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Reference OFI IC", fmt(proto.get("observed_test_ic_spearman"), 4))
    metric_card(c2, "Permuted-target p", fmt(rb.get("permuted_train_target", {}).get("p_value"), 3))
    metric_card(c3, "Synthetic null |IC|", fmt(abs(rb.get("randomized_data", {}).get("synthetic_null", {}).get("mean_ic") or 0), 4))
    metric_card(c4, "Adversarial AUC", fmt(rb.get("adversarial_validation", {}).get("auc_train_vs_test"), 3))

    tabs = st.tabs(["Negative controls", "Synthetic power", "Distribution shift", "Hawkes arrivals", "Automated tests"])
    with tabs[0]:
        rows = []
        for key, label in [("permuted_train_target", "Permuted training target"),
                           ("shuffled_features", "Row-shuffled features")]:
            d = rb.get(key, {})
            rows.append({"control": label, "reps": d.get("reps"),
                         "mean IC": d.get("mean_ic"), "std IC": d.get("std_ic"),
                         "min IC": d.get("min_ic"), "max IC": d.get("max_ic"),
                         "p-value": d.get("p_value")})
        pl = rb.get("placebo_random_feature", {})
        rows.append({"control": "Placebo random feature", "reps": 1,
                     "mean IC": pl.get("test_ic_spearman"), "std IC": None,
                     "min IC": None, "max IC": None,
                     "p-value": None})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"mean IC": st.column_config.NumberColumn(format="%.4f"),
                                    "std IC": st.column_config.NumberColumn(format="%.4f"),
                                    "min IC": st.column_config.NumberColumn(format="%.4f"),
                                    "max IC": st.column_config.NumberColumn(format="%.4f"),
                                    "p-value": st.column_config.NumberColumn(format="%.4f")})
        perm = rb.get("permuted_train_target", {}).get("distribution") or []
        syn = rb.get("randomized_data", {}).get("synthetic_null", {}).get("distribution") or []
        alt = rb.get("randomized_data", {}).get("synthetic_alternative", {}).get("distribution") or []
        if perm or syn:
            fig = go.Figure()
            if perm:
                fig.add_trace(go.Histogram(x=perm, nbinsx=35, name="permuted target (real data)",
                                           marker_color=AMBER, opacity=0.7))
            if syn:
                fig.add_trace(go.Histogram(x=syn, nbinsx=35, name="synthetic null (α=0)",
                                           marker_color=PURPLE, opacity=0.55))
            if alt:
                fig.add_trace(go.Histogram(x=alt, nbinsx=35, name="synthetic alternative (α=0.6 bps)",
                                           marker_color=GREEN, opacity=0.6))
            obs = proto.get("observed_test_ic_spearman")
            if obs is not None:
                fig.add_vline(x=obs, line_color=RED, line_width=2,
                              annotation_text=f"observed {obs:.4f}")
            fig.add_vline(x=0, line_color=GRID)
            fig = plotly_style(fig, 340, "Observed IC against placebo distributions")
            fig.update_xaxes(title="test IC (Spearman)")
            fig.update_yaxes(title="count")
            st.plotly_chart(fig, width="stretch")
        st.markdown(
            '<div class="mlab-small">A valid pipeline must produce IC near zero when the training '
            'target or feature rows are permuted. The observed real-data IC should sit far in the '
            'tail of these null distributions; otherwise the result is likely an artifact.</div>',
            unsafe_allow_html=True)

    with tabs[1]:
        rd = rb.get("randomized_data", {})
        sn = rd.get("synthetic_null", {})
        sa = rd.get("synthetic_alternative", {})
        st.dataframe(pd.DataFrame([
            {"DGP": "Random walk, no OFI relation (null)", "mean IC": sn.get("mean_ic"),
             "std IC": sn.get("std_ic"), "p95 |IC|": sn.get("p95_abs_ic"),
             "max |IC|": sn.get("max_abs_ic"), "seeds": sn.get("seeds"),
             "share |IC| ≥ observed": sn.get("share_abs_ge_observed")},
            {"DGP": "Known OFI→return relation (power)", "mean IC": sa.get("mean_ic"),
             "std IC": sa.get("std_ic"), "p95 |IC|": None,
             "max |IC|": None, "seeds": sa.get("seeds"),
             "share |IC| ≥ observed": sa.get("power_share_ic_positive")},
        ]), hide_index=True, width="stretch",
            column_config={"mean IC": st.column_config.NumberColumn(format="%.4f"),
                           "std IC": st.column_config.NumberColumn(format="%.4f"),
                           "p95 |IC|": st.column_config.NumberColumn(format="%.4f"),
                           "max |IC|": st.column_config.NumberColumn(format="%.4f"),
                           "share |IC| ≥ observed": st.column_config.NumberColumn(format="%.3f")})
        callout(
            "Synthetic data are used <b>only</b> as negative/positive controls and are explicitly "
            "labelled. The null checks calibration (IC ≈ 0); the alternative checks power. "
            "Neither is mixed into the real Binance sample.", "info")

    with tabs[2]:
        adv = rb.get("adversarial_validation", {})
        if adv:
            c1, c2, c3 = st.columns(3)
            metric_card(c1, "AUC train vs test", fmt(adv.get("auc_train_vs_test"), 3))
            metric_card(c2, "Train sample", f"{adv.get('n_train_sample', 0):,}")
            metric_card(c3, "Test sample", f"{adv.get('n_test_sample', 0):,}")
            st.markdown(f"**Interpretation:** {adv.get('interpretation', '—')}")
            shifts = pd.DataFrame(adv.get("top_shift_features", []))
            if not shifts.empty:
                fig = go.Figure(go.Bar(x=shifts["importance_auc"], y=shifts["feature"],
                                       orientation="h", marker_color=AMBER))
                fig = plotly_style(fig, 320, "Top distribution-shift drivers")
                fig.update_xaxes(title="permutation importance (AUC)")
                st.plotly_chart(fig, width="stretch")
            st.markdown(
                '<div class="mlab-small">A classifier that can tell train from test rows means the '
                'feature distribution shifted. Low AUC is necessary but not sufficient for a stable '
                'relation; it does not prove the signal will persist.</div>',
                unsafe_allow_html=True)
        else:
            st.info("No adversarial validation block.")
        rs = rb.get("random_sign_control", {})
        if rs:
            st.markdown(
                f"**Random-sign execution control:** {rs.get('reps')} random strategies produce "
                f"mean net {bps(rs.get('mean_net_bps'))} (95th percentile "
                f"{bps(rs.get('p95_net_bps'))}); observed p = "
                f"{fmt(rs.get('p_value_observed_ge_random'), 3)}.")

    with tabs[3]:
        hk = doc.get("hawkes", {})
        if hk.get("available"):
            fit = hk.get("fit", {})
            ev = hk.get("evaluation", {})
            c1, c2, c3, c4, c5 = st.columns(5)
            metric_card(c1, "Branching ratio", fmt(fit.get("branching_ratio"), 3))
            metric_card(c2, "μ (events/s)", fmt(fit.get("mu"), 3))
            metric_card(c3, "Half-life", f"{fmt(fit.get('half_life_sec'), 1)} s")
            metric_card(c4, "IC intensity → |r| 5s", fmt(ev.get("ic_log_intensity_vs_absret_5s"), 4))
            metric_card(c5, "OOS R² (vol)", fmt(ev.get("oos_r2_next5s_absret_hawkes_plus_count"), 3))
            st.markdown(
                f'<div class="mlab-small">Discrete-time exponential-kernel MLE on one-second trade '
                f'counts ({hk.get("period")}, {int(fit.get("n_events") or 0):,} arrivals in '
                f'{int(fit.get("n_bins") or 0):,} fit bins; φ = {fmt(fit.get("phi"), 3)}). '
                f'Log-likelihood improvement over a homogeneous Poisson model: '
                f'{fmt(fit.get("lr_vs_poisson"), 1)}. Branching ratio &lt; 1 is required for '
                f'stationarity; a value near 1 means the sample is close to critical.</div>',
                unsafe_allow_html=True)
            sample = hk.get("intensity_sample", {})
            if sample.get("sec"):
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=sample["sec"], y=sample["lambda"], mode="lines",
                                         name="Hawkes intensity", line=dict(color=PURPLE, width=1)))
                fig.add_trace(go.Scatter(x=sample["sec"], y=sample["realized_trades_per_sec"],
                                         mode="lines", name="realised trades/s",
                                         line=dict(color=GREEN, width=0.8), opacity=0.7,
                                         yaxis="y2"))
                fig.update_layout(yaxis2=dict(title="trades/s", overlaying="y", side="right",
                                              showgrid=False, color=MUTED))
                fig = plotly_style(fig, 360, "Out-of-sample Hawkes intensity and realised arrivals")
                fig.update_xaxes(title="epoch seconds")
                fig.update_yaxes(title="intensity (events/s)")
                st.plotly_chart(fig, width="stretch")
            st.markdown(
                '<div class="mlab-small">The Hawkes extension is a volatility/arrival model, not a '
                'directional alpha signal. It is reported because trade clustering matters for '
                'execution timing, risk and capacity.</div>', unsafe_allow_html=True)
        else:
            st.info(f"Hawkes extension unavailable: {hk.get('error', 'not run')}")

    with tabs[4]:
        t = load_tests()
        if not t:
            st.warning("The pytest suite has not been run yet.")
        else:
            tot = t.get("totals", {})
            c1, c2, c3, c4 = st.columns(4)
            metric_card(c1, "Passed", str(tot.get("passed", 0)))
            metric_card(c2, "Failed", str(tot.get("failed", 0)))
            metric_card(c3, "Skipped", str(tot.get("skipped", 0)))
            metric_card(c4, "Duration", f"{fmt(t.get('duration_sec'), 1)} s")
            st.markdown(f"**Command:** `{t.get('command', '')}` · **exit code:** {t.get('exit_code')}")
            tests = pd.DataFrame(t.get("tests", []))
            if not tests.empty:
                st.dataframe(tests, hide_index=True, width="stretch",
                             column_config={"time_sec": st.column_config.NumberColumn(format="%.3f")})
            if t.get("output_tail"):
                with st.expander("Raw pytest output (tail)"):
                    st.code(t["output_tail"], language="text")
        if st.button("Run pytest suite now", type="primary"):
            run_tests_action()


def section_reports(doc: dict[str, Any]) -> None:
    section_header("Research Reports",
                   "Markdown and PDF generated only from the artifacts of this run.")
    md_path = REPORT_DIR / "research_report.md"
    pdf_path = REPORT_DIR / "research_report.pdf"
    meta = read_json(str(REPORT_META)) or {}
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Report run", str(meta.get("run_id", doc.get("run_id", "—"))))
    metric_card(c2, "Generated", str(meta.get("generated_at", "—")))
    metric_card(c3, "Figures", str(len(meta.get("figures", []))))
    metric_card(c4, "PDF", "ready" if pdf_path.exists() else "missing")

    if md_path.exists():
        md = md_path.read_text()
        c1, c2 = st.columns([1, 1])
        with c1:
            st.download_button("Download Markdown report", md, file_name="research_report.md",
                               mime="text/markdown", width="stretch")
        with c2:
            if pdf_path.exists():
                st.download_button("Download PDF report", pdf_path.read_bytes(),
                                   file_name="research_report.pdf", mime="application/pdf",
                                   width="stretch")
        st.markdown("---")
        with st.container():
            st.markdown(inline_report_images(md))
    else:
        st.warning("No Markdown report yet. Run the experiment suite or regenerate the report.")

    figures = meta.get("figures", [])
    if figures:
        st.markdown("---")
        section_header("Report figures")
        for i in range(0, len(figures), 2):
            cols = st.columns(2)
            for col, fig in zip(cols, figures[i:i + 2]):
                p = resolve(fig.get("path"))
                if p and p.exists():
                    with col:
                        st.image(str(p), caption=f"{fig.get('title')} — {fig.get('caption')}",
                                 width="stretch")

    st.markdown("---")
    section_header("Regenerate")
    st.markdown(
        '<div class="mlab-small">The report is rebuilt from the current run artifact and the '
        'figures are recomputed from the same parquet/JSON files. No number is typed manually.</div>',
        unsafe_allow_html=True)
    if st.button("Regenerate Markdown + PDF from this run", type="primary"):
        try:
            from mlab.reporting.report import generate_report
            with st.status("Building report...", expanded=True) as status:
                meta2 = generate_report(doc)
                status.write(f"Markdown: {meta2.get('markdown')}")
                status.write(f"PDF: {meta2.get('pdf')}")
                status.update(label="Report regenerated", state="complete")
            st.cache_data.clear()
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Report generation failed: {exc}")
            st.code(traceback.format_exc(), language="text")


# ---------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------
def sidebar_brand() -> None:
    st.sidebar.markdown(
        '<div class="mlab-kicker">MICROSTRUCTURE</div>'
        '<div style="font-size:1.6rem;font-weight:800;letter-spacing:-.02em;margin-bottom:2px;">LAB</div>'
        '<div class="mlab-small">BTCUSDT perpetual · local research</div>',
        unsafe_allow_html=True)


def sidebar(doc: dict[str, Any] | None) -> str:
    st.sidebar.markdown("---")
    section = st.sidebar.radio(
        "Section",
        ["Overview", "Market Microstructure", "Research Experiments", "Model Analysis",
         "Execution Analysis", "Robustness Laboratory", "Research Reports"],
        index=1)
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Tests: {latest_tests_text()}")
    if st.sidebar.button("Run / refresh pytest suite", width="stretch"):
        run_tests_action()

    st.sidebar.markdown("---")
    with st.sidebar.expander("Run research suite", expanded=False):
        entries = [e for e in manifest() if e.get("kind") == "bars" and not e.get("synthetic")]
        date_opts = [e.get("date") for e in entries if e.get("date")]
        dates = st.multiselect("Dates", date_opts, default=date_opts)
        horizons = st.multiselect("Horizons (s)", [1, 5, 15, 30, 60, 120],
                                  default=[1, 5, 30, 60])
        primary = st.selectbox("Primary horizon (s)", horizons or [5],
                               index=(horizons.index(5) if 5 in horizons else 0))
        features = st.multiselect("Feature sets",
                                  ["baseline", "ofi", "micro", "depth", "trades"],
                                  default=["baseline", "ofi", "micro", "depth", "trades"])
        models = st.multiselect("Models",
                                ["ols", "ridge", "lasso", "logit", "hgb_reg", "hgb_cls"],
                                default=["ols", "ridge", "lasso", "logit", "hgb_reg", "hgb_cls"])
        controls = st.checkbox("Run adversarial controls", value=True)
        st.caption("Full grid can take many minutes. A quick run uses one horizon, "
                   "ofi+micro and ridge+GBT.")
        if st.button("Run quick suite", width="stretch"):
            run_suite_action(dates, horizons, int(primary), features, models, False, quick=True)
        if st.button("Run selected suite", type="primary", width="stretch"):
            run_suite_action(dates, horizons, int(primary), features, models, controls, quick=False)

    with st.sidebar.expander("Build a Binance day", expanded=False):
        date = st.text_input("UTC date (YYYY-MM-DD)", value="2024-03-15")
        mb = st.number_input("bookTicker ZIP prefix (MB)", min_value=10, max_value=400,
                             value=50, step=10)
        st.caption("Downloads public archives if missing. A prefix is the first hours of the day. "
                   "This is bandwidth-heavy; cached files are reused.")
        if st.button("Build / rebuild day", width="stretch"):
            build_day_action(date, float(mb))

    with st.sidebar.expander("Import local bars", expanded=False):
        up = st.file_uploader("Parquet or CSV with `sec`, `bid`, `ask`", type=["parquet", "csv"])
        date = st.text_input("Dataset date label", value="2024-01-01", key="upload_date")
        label = st.text_input("Label", value="Local import", key="upload_label")
        synthetic = st.checkbox("Mark as synthetic (excluded from real-data runs)", value=False)
        if up is not None and st.button("Import", width="stretch"):
            try:
                import_uploaded(up, date, label, synthetic)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Import failed: {exc}")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<div class="mlab-small">Independent research on public historical data. '
        'Simulated results after costs; not investment advice. '
        'No API keys, cloud services or paid data are used.</div>',
        unsafe_allow_html=True)
    return section


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    sidebar_brand()
    doc = load_current_run()
    section = sidebar(doc)
    if doc is None:
        st.markdown(
            '<div class="mlab-hero"><div class="mlab-kicker">MICROSTRUCTURE LAB</div>'
            '<div class="mlab-title">No experiment artifacts yet</div>'
            '<div class="mlab-sub">Build a Binance day and run the suite from the sidebar. '
            'The dashboard will then read only real computed artifacts.</div></div>',
            unsafe_allow_html=True)
        st.info("Recommended: `./run.sh` after `python scripts/build_dataset.py` and "
                "`python scripts/run_pipeline.py`.")
        return

    if section == "Overview":
        section_overview(doc)
    elif section == "Market Microstructure":
        section_microstructure(doc)
    elif section == "Research Experiments":
        section_experiments(doc)
    elif section == "Model Analysis":
        section_model(doc)
    elif section == "Execution Analysis":
        section_execution(doc)
    elif section == "Robustness Laboratory":
        section_robustness(doc)
    elif section == "Research Reports":
        section_reports(doc)


if __name__ == "__main__":
    main()
