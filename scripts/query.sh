#!/usr/bin/env bash
# Ask one question. Usage: scripts/query.sh "your question"
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then
  echo "Usage: scripts/query.sh \"your question\"" >&2
  exit 1
fi
python -m rag_pipeline.cli query "$1"
