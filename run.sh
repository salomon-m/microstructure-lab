#!/usr/bin/env bash
# MICROSTRUCTURE LAB — launch the local Streamlit dashboard.
# No cloud services, API keys or paid data are used.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${MLAB_PORT:-8501}"

if [ ! -x ".venv/bin/python" ]; then
  echo "[MICROSTRUCTURE LAB] Creating local virtualenv (.venv)..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
fi

if [ ! -f "artifacts/experiments/latest.json" ]; then
  echo "[MICROSTRUCTURE LAB] No experiment artifact found yet."
  echo "  Quick run : .venv/bin/python scripts/run_pipeline.py --quick"
  echo "  Full run  : .venv/bin/python scripts/run_pipeline.py"
  echo "  (Or use the sidebar in the dashboard once it opens.)"
fi

if [ ! -f "artifacts/tests/test_summary.json" ]; then
  echo "[MICROSTRUCTURE LAB] No test summary yet; running the offline pytest suite once..."
  .venv/bin/python scripts/run_tests.py || true
fi

echo "[MICROSTRUCTURE LAB] Starting dashboard at http://127.0.0.1:${PORT}"
echo "Press Ctrl+C to stop."
exec .venv/bin/python -m streamlit run app/dashboard.py \
  --server.address 127.0.0.1 \
  --server.port "${PORT}" \
  --browser.gatherUsageStats false
