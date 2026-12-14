#!/usr/bin/env python3
"""Run the pytest suite and persist a machine-readable summary.

The dashboard reads artifacts/tests/test_summary.json to display the visible
test summary.  All tests are offline and use synthetic or temporary data only.

Usage:
    python scripts/run_tests.py
    python scripts/run_tests.py tests/test_orderbook.py -q --tb=short
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "tests"


def _parse_junit(path: Path) -> tuple[dict, list[dict]]:
    if not path.exists():
        return ({"collected": 0, "passed": 0, "failed": 0, "skipped": 0, "errors": 0}, [])
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = []
    n_fail = n_err = n_skip = 0
    total = 0
    for suite in suites:
        total += int(suite.get("tests", 0))
        for tc in suite.findall("testcase"):
            cls = tc.get("classname", "")
            name = tc.get("name", "")
            time_sec = float(tc.get("time", 0.0) or 0.0)
            failure = tc.find("failure")
            error = tc.find("error")
            skipped = tc.find("skipped")
            if failure is not None:
                outcome = "failed"
                n_fail += 1
                message = (failure.get("message") or "").splitlines()[0][:300]
            elif error is not None:
                outcome = "error"
                n_err += 1
                message = (error.get("message") or "").splitlines()[0][:300]
            elif skipped is not None:
                outcome = "skipped"
                n_skip += 1
                message = (skipped.get("message") or "")[:300]
            else:
                outcome = "passed"
                message = ""
            tests.append({
                "id": f"{cls}.{name}" if cls else name,
                "name": name,
                "module": cls,
                "outcome": outcome,
                "time_sec": round(time_sec, 4),
                "message": message,
            })
    passed = total - n_fail - n_err - n_skip
    totals = {"collected": total, "passed": passed, "failed": n_fail,
              "skipped": n_skip, "errors": n_err}
    return totals, tests


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    argv = sys.argv[1:]
    junit_path = Path(tempfile.gettempdir()) / f"mlab_pytest_{int(time.time())}.xml"
    if junit_path.exists():
        junit_path.unlink()

    cmd = [sys.executable, "-m", "pytest", "tests", "-q", "--tb=short",
           "--disable-warnings", f"--junitxml={junit_path}", *argv]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
        output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        output = f"pytest timed out after {exc.timeout}s"
        exit_code = 124
    duration = time.time() - t0
    totals, tests = _parse_junit(junit_path)
    if exit_code != 0 and totals["collected"] == 0:
        # collection error / pytest missing: surface the raw output instead of zeros
        totals = {"collected": 0, "passed": 0, "failed": max(1, exit_code), "skipped": 0, "errors": 0}

    shown_cmd = ["python", *cmd[1:]]
    shown_cmd = [c.replace(str(junit_path), f"<tmp>/{junit_path.name}") for c in shown_cmd]
    doc = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y"),
        "command": " ".join(shown_cmd),
        "exit_code": int(exit_code),
        "duration_sec": round(duration, 2),
        "totals": totals,
        "tests": tests,
        "output_tail": output[-8000:],
    }
    (OUT_DIR / "test_summary.json").write_text(json.dumps(doc, indent=2))
    # convenience copy for scripts that look at artifacts/test_summary.json
    (ROOT / "artifacts" / "test_summary.json").write_text(json.dumps(doc, indent=2))

    t = totals
    print(output.strip()[-3000:] if output.strip() else "(no pytest output)")
    print(f"\nTest summary: {t['passed']} passed, {t['failed']} failed, "
          f"{t['errors']} errors, {t['skipped']} skipped "
          f"({t['collected']} collected) in {duration:.2f}s")
    print(f"Saved {OUT_DIR / 'test_summary.json'}")
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
