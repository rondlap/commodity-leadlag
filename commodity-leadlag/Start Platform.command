#!/bin/bash
# Double-click this file to set up and open the Commodity Lead-Lag Diagnostic Platform.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
exec > >(tee logs/launcher.log) 2>&1
echo "== Commodity Lead-Lag Diagnostic Platform =="
date
echo "stage: start" > logs/status.txt

PY=""
for cand in "$HOME/anaconda3/bin/python" /opt/anaconda3/bin/python python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] else 1)' 2>/dev/null; then PY="$cand"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo "No Python 3.10+ found. Install Python from python.org, then run this file again."
  echo "stage: failed-no-python" > logs/status.txt
  read -r -p "Press Return to close."; exit 1
fi
echo "Using $PY ($("$PY" --version 2>&1))"

if [ ! -x .venv/bin/python ]; then
  echo "Creating a private Python environment (.venv)..."
  "$PY" -m venv .venv || { echo "stage: failed-venv" > logs/status.txt; read -r -p "Could not create the environment. Press Return."; exit 1; }
fi
echo "stage: installing" > logs/status.txt
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt || { echo "stage: failed-install" > logs/status.txt; read -r -p "Package install failed (see above). Press Return."; exit 1; }
.venv/bin/python -m pip freeze > logs/installed-packages.txt

if [ ! -f data/leadlag.db ] || [ "$1" = "--refresh" ]; then
  echo "stage: building" > logs/status.txt
  echo "Downloading market data and running the full scan (a few minutes)..."
  .venv/bin/python -m leadlag.build 2>&1 | tee logs/build.log
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "stage: build-failed" > logs/status.txt
    echo "The data build failed. The app will open on its setup screen, where you can retry or use demo data."
  fi
fi
echo "stage: updating-data" > logs/status.txt
echo "Checking for newer market data (built automatically after each trading day)..."
.venv/bin/python -c "
from leadlag import updater as U
s = U.ensure_latest(force=True, timeout=60)
print('  ' + (('Data through ' + s['last_date'] + ', ' + U.describe(s)) if s.get('last_date') else 'Using the copy on this computer.'))
if s.get('last_error'): print('  (kept the current data: ' + s['last_error'] + ')')
" 2>&1 | tee logs/update.log || echo "  Could not check; using the data already on this computer."

echo "stage: selftest" > logs/status.txt
.venv/bin/python -m leadlag.selftest 2>&1 | tee logs/selftest.log

echo "stage: running" > logs/status.txt
echo "Opening http://localhost:8501 (leave this window open; press Control-C to stop)"
(sleep 5; open "http://localhost:8501") &
.venv/bin/python -m streamlit run app.py --server.port 8501 --server.headless true 2>&1 | tee logs/streamlit.log
echo "stage: stopped" > logs/status.txt
