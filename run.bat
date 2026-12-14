@echo off
REM MICROSTRUCTURE LAB - launch the local Streamlit dashboard on Windows.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [MICROSTRUCTURE LAB] Creating local virtualenv ^(.venv^)...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if not exist "artifacts\experiments\latest.json" (
  echo [MICROSTRUCTURE LAB] No experiment artifact found yet.
  echo   Quick run : .venv\Scripts\python.exe scripts\run_pipeline.py --quick
  echo   Full run  : .venv\Scripts\python.exe scripts\run_pipeline.py
)

if not exist "artifacts\tests\test_summary.json" (
  echo [MICROSTRUCTURE LAB] Running the offline pytest suite once...
  ".venv\Scripts\python.exe" scripts\run_tests.py
)

set PORT=%MLAB_PORT%
if "%PORT%"=="" set PORT=8501

echo [MICROSTRUCTURE LAB] Starting dashboard at http://127.0.0.1:%PORT%
".venv\Scripts\python.exe" -m streamlit run app\dashboard.py --server.address 127.0.0.1 --server.port %PORT% --browser.gatherUsageStats false

endlocal
