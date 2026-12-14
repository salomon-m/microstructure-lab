#!/usr/bin/env python3
"""Capture portfolio screenshots from the local dashboard via Chrome CDP."""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT = 9223
PROFILE = Path("/tmp/mlab_chrome_shot")
OUT = Path("docs/assets")
OUT.mkdir(parents=True, exist_ok=True)

shutil.rmtree(PROFILE, ignore_errors=True)
proc = subprocess.Popen([
    CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
    f"--remote-debugging-port={PORT}", f"--user-data-dir={PROFILE}",
    "--window-size=1600,1250", "--force-device-scale-factor=1", "about:blank",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

try:
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=1)
            break
        except Exception:
            time.sleep(0.25)

    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/json/new?http://127.0.0.1:8501", method="PUT")
    with urllib.request.urlopen(req, timeout=5) as r:
        target = json.load(r)
    ws = connect(target["webSocketDebuggerUrl"], max_size=50_000_000, legacy=True)
    msg_id = [0]

    def call(method: str, params: dict | None = None):
        msg_id[0] += 1
        ws.send(json.dumps({"id": msg_id[0], "method": method, "params": params or {}}))
        while True:
            raw = json.loads(ws.recv())
            if raw.get("id") == msg_id[0]:
                if "error" in raw:
                    raise RuntimeError(raw["error"])
                return raw.get("result", {})

    def evaluate(script: str):
        return call("Runtime.evaluate", {"expression": script, "awaitPromise": True,
                                         "returnByValue": True}).get("result", {}).get("value")

    call("Page.enable")
    call("Runtime.enable")
    time.sleep(7)
    evaluate("window.scrollTo(0,0); 'ok'")

    def shot(name: str):
        time.sleep(1.0)
        data = call("Page.captureScreenshot", {"format": "png", "fromSurface": True,
                                               "captureBeyondViewport": False})["data"]
        (OUT / name).write_bytes(base64.b64decode(data))
        print("wrote", OUT / name, (OUT / name).stat().st_size)

    evaluate(
        "(() => {const el=[...document.querySelectorAll('[data-testid=\"stSidebar\"] label')]"
        ".find(e=>e.innerText.trim()==='Overview'); if(!el) return false; el.click(); return true;})()")
    time.sleep(2.2)
    evaluate("window.scrollTo(0,0); 'ok'")
    shot("dashboard_overview.png")
    sections = [
        ("Market Microstructure", "dashboard_microstructure.png"),
        ("Research Experiments", "dashboard_experiments.png"),
        ("Model Analysis", "dashboard_models.png"),
        ("Execution Analysis", "dashboard_execution.png"),
        ("Robustness Laboratory", "dashboard_robustness.png"),
        ("Research Reports", "dashboard_reports.png"),
    ]
    for label, name in sections:
        ok = evaluate(
            "(() => {const el=[...document.querySelectorAll('[data-testid=\"stSidebar\"] label')]"
            f".find(e=>e.innerText.trim()==={json.dumps(label)}); if(!el) return false;"
            "el.click(); window.scrollTo(0,0); return true;})()")
        if not ok:
            print("section not found:", label)
            continue
        time.sleep(2.4)
        evaluate("window.scrollTo(0,0); 'ok'")
        shot(name)
    ws.close()
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
