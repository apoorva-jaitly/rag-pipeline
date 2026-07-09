#!/usr/bin/env bash
# One-shot setup: virtual environment, core install, tests.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

echo
echo "Running tests..."
pytest -q

echo
echo "Setup complete. Activate the environment with: source .venv/bin/activate"
echo "Try the demo:   make demo"
