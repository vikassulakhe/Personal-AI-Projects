#!/usr/bin/env bash
# run.sh — start the Document Navigator Streamlit app

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Activate virtual environment
if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
else
  echo "ERROR: .venv not found. Run: python3.13 -m venv .venv && pip install -r requirements.txt"
  exit 1
fi

echo "Starting Document Navigator..."
streamlit run app.py
