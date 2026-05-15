#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$REPO_ROOT/.venv/bin/python"

cd "$REPO_ROOT"

"$PYTHON_BIN" scripts/ingest.py --path MMLongBench/documents --collection mmlongbench_qwen3e06b --config config/experiments/qwen3e06b.yaml --force -v
"$PYTHON_BIN" scripts/ingest.py --path MMLongBench/documents --collection mmlongbench_qwen3e4b --config config/experiments/qwen3e4b.yaml --force -v
"$PYTHON_BIN" scripts/ingest.py --path MMLongBench/documents --collection mmlongbench_qwen3e8b --config config/experiments/qwen3e8b.yaml --force -v
