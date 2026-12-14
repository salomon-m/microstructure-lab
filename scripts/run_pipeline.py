#!/usr/bin/env python3
"""Run the MICROSTRUCTURE LAB experiment suite and build the report.

Examples:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --quick
    python scripts/run_pipeline.py --dates 2024-03-15 --horizons 1,5,30 \
        --features ofi,micro,trades --models ridge,hgb_reg
    python scripts/run_pipeline.py --config configs/default.yaml --no-report

Artifacts are written to artifacts/experiments/ and the Markdown/PDF report to
reports/.  A run with --quick is useful for a first launch; the default full
grid takes a few minutes on a laptop.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlab.config import ensure_dirs, load_config  # noqa: E402
from mlab.experiments.runner import run_suite  # noqa: E402
from mlab.reporting.report import generate_report  # noqa: E402


def _csv(value: str | None, cast=str):
    if not value:
        return None
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    ap.add_argument("--dates", default=None, help="comma-separated dataset dates")
    ap.add_argument("--horizons", default=None, help="comma-separated horizons in seconds")
    ap.add_argument("--features", default=None,
                    help="comma-separated feature sets: baseline,ofi,micro,depth,trades")
    ap.add_argument("--models", default=None,
                    help="comma-separated models: ols,ridge,lasso,logit,hgb_reg,hgb_cls")
    ap.add_argument("--quick", action="store_true",
                    help="one horizon, ofi+micro, ridge+hgb_reg, no adversarial controls")
    ap.add_argument("--no-controls", action="store_true", help="skip adversarial/negative controls")
    ap.add_argument("--no-report", action="store_true", help="do not build Markdown/PDF report")
    args = ap.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    dates = _csv(args.dates)
    horizons = _csv(args.horizons, int)
    features = _csv(args.features)
    models = _csv(args.models)
    controls = not (args.no_controls or args.quick)
    if args.quick:
        horizons = [cfg.primary_horizon_sec]
        features = ["ofi", "micro"]
        models = ["ridge", "hgb_reg"]

    print("MICROSTRUCTURE LAB — experiment pipeline", flush=True)
    print(f"  config   : {args.config or 'configs/default.yaml'}", flush=True)
    print(f"  dates    : {dates or 'all registered real datasets'}", flush=True)
    print(f"  horizons : {horizons or cfg.horizons_sec}", flush=True)
    print(f"  features : {features or 'all five sets'}", flush=True)
    print(f"  models   : {models or 'all six estimators'}", flush=True)
    print(f"  controls : {controls}", flush=True)
    print("", flush=True)

    t0 = time.time()
    try:
        doc = run_suite(dates=dates, horizons=horizons, feature_sets=features,
                        models=models, cfg=cfg, save=True, run_controls=controls,
                        collect_predictions=True,
                        progress=lambda m: print(m, flush=True))
    except KeyboardInterrupt:
        print("\nInterrupted; no report was generated.", flush=True)
        return 130
    except Exception:  # noqa: BLE001
        print("\nExperiment suite failed:\n", flush=True)
        traceback.print_exc()
        return 1

    s = doc["summary"]
    h = s["headline"]
    ex = doc["execution"]["headline_taker"]
    v = doc["verdict"]
    print("", flush=True)
    print(f"Run id            : {doc['run_id']}", flush=True)
    print(f"Configurations    : {s['n_configs']}", flush=True)
    print(f"BH q<0.05         : {s['bh_significant_configs']} / {s['n_configs']}", flush=True)
    print(f"Selected model    : {h.get('best_config')}", flush=True)
    print(f"Test IC           : {h.get('best_test_ic'):+.4f}", flush=True)
    print(f"Net bps / trade   : {ex.get('mean_net_bps'):+.3f}", flush=True)
    print(f"DSR / PBO         : {h.get('deflated_sharpe_ratio'):.3f} / "
          f"{h.get('pbo'):.1%}", flush=True)
    print(f"Verdict           : {v.get('conclusion')}", flush=True)

    if not args.no_report:
        print("\nBuilding Markdown + PDF report...", flush=True)
        meta = generate_report(doc)
        print(f"  Markdown: {meta.get('markdown')}", flush=True)
        print(f"  PDF     : {meta.get('pdf')}", flush=True)
    print(f"\nTotal {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
