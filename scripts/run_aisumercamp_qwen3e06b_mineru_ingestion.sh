#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
COLLECTION="${COLLECTION:-aisumercamp_qwen3e06b_mineru}"
CONFIG_PATH="${CONFIG_PATH:-config/experiments/aisumercamp_qwen3e06b_mineru.yaml}"
DATA_PATH="${DATA_PATH:-AISumerCamp_multiModal_RAG/datas/财报数据库}"
MINERU_OUTPUT_DIR="${MINERU_OUTPUT_DIR:-data/mineru/$COLLECTION}"

export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"
export no_proxy="${no_proxy:-localhost,127.0.0.1}"

echo "[INFO] Collection: $COLLECTION"
echo "[INFO] Config: $CONFIG_PATH"
echo "[INFO] Source data: $DATA_PATH"
echo "[INFO] MinerU cache: $MINERU_OUTPUT_DIR"
echo "[INFO] Chroma DB: data/db/chroma/$COLLECTION"
echo "[INFO] BM25 DB: data/db/bm25/$COLLECTION"

"$PYTHON_BIN" scripts/preparse_mineru.py \
  --path "$DATA_PATH" \
  --output-dir "$MINERU_OUTPUT_DIR"

"$PYTHON_BIN" scripts/ingest.py \
  --path "$DATA_PATH" \
  --collection "$COLLECTION" \
  --config "$CONFIG_PATH" \
  --force \
  -v
