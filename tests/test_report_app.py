"""Report formatting, artifact schema and dashboard source integrity."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlab.config import EXP_DIR, ROOT
from mlab.reporting.report import f, md_table, pct

LATEST = EXP_DIR / "latest.json"


def test_format_helpers():
    assert f(None) == "—"
    assert f(float("nan")) == "—"
    assert f(1.2345, 4) == "+1.2345"
    assert pct(0.1234, 1) == "12.3%"
    table = md_table(["a", "b"], [[1, 2], [3, 4]])
    assert table.splitlines()[0] == "| a | b |"
    assert "| 3 | 4 |" in table


def test_dashboard_source_compiles():
    src = (ROOT / "app" / "dashboard.py").read_text()
    compile(src, "app/dashboard.py", "exec")
    for section in ["Overview", "Market Microstructure", "Research Experiments",
                    "Model Analysis", "Execution Analysis", "Robustness Laboratory",
                    "Research Reports"]:
        assert section in src


def test_required_paths_and_launchers_exist():
    for rel in ["run.sh", "run.bat", "configs/default.yaml", "README.md",
                "LICENSE", ".streamlit/config.toml",
                "scripts/build_dataset.py", "scripts/run_pipeline.py",
                "scripts/run_tests.py", "app/dashboard.py"]:
        assert (ROOT / rel).exists(), rel


def test_dark_theme_and_portable_paths():
    theme = (ROOT / ".streamlit" / "config.toml").read_text()
    assert 'base = "dark"' in theme
    src = (ROOT / "app" / "dashboard.py").read_text()
    assert "inline_report_images" in src
    assert '[data-testid="stToolbar"], #MainMenu' not in src
    if LATEST.exists():
        doc = json.loads(LATEST.read_text())
        for key, val in (doc.get("artifacts") or {}).items():
            assert not Path(str(val)).is_absolute(), f"{key} path is not portable"


@pytest.mark.skipif(not LATEST.exists(), reason="no experiment run artifact yet")
def test_latest_run_artifact_has_required_sections():
    doc = json.loads(LATEST.read_text())
    assert doc["app"] == "MICROSTRUCTURE LAB"
    for key in ["panel", "main", "regimes", "persistence", "walk_forward",
                "sensitivity", "execution", "robustness", "hawkes", "summary", "verdict"]:
        assert key in doc
    assert doc["execution"]["headline_taker"]["n_trades"] > 0
    assert doc["robustness"].get("protocol")
    # key scientific guardrails recorded in the artifact
    assert doc["execution"]["headline_taker"]["mean_fee_bps"] >= 0
    assert doc["verdict"]["conclusion"]


@pytest.mark.skipif(not LATEST.exists(), reason="no experiment run artifact yet")
def test_markdown_report_builds_from_real_artifact():
    from mlab.reporting.report import build_markdown
    doc = json.loads(LATEST.read_text())
    md = build_markdown(doc, [])
    assert "# MICROSTRUCTURE LAB" in md
    assert "Disclaimer" in md
    assert "Execution and economic significance" in md
    assert "Hawkes" in md
