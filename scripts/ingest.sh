#!/usr/bin/env bash
# Index a file or directory. Usage: scripts/ingest.sh [path]
set -euo pipefail
cd "$(dirname "$0")/.."
PATH_TO_INGEST="${1:-data/sample_docs}"
python -m rag_pipeline.cli ingest "$PATH_TO_INGEST"
