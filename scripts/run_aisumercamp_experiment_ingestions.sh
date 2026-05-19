#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-data/mineru/aisumercamp_qwen3e06b_mineru}"
FORCE_FLAG="${FORCE_FLAG:---force}"
VERBOSE_FLAG="${VERBOSE_FLAG:---verbose}"

EXPERIMENT_NAMES=(
  "aisumercamp_e5large_hybrid_main"
  "aisumercamp_e5large_semantic_1400"
  "aisumercamp_qwen3e06b_recursive_512"
  "aisumercamp_e5large_hier_meta_union"
  "aisumercamp_e5large_contextual_main"
)

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_aisumercamp_experiment_ingestions.sh
  bash scripts/run_aisumercamp_experiment_ingestions.sh aisumercamp_e5large_hybrid_main
  bash scripts/run_aisumercamp_experiment_ingestions.sh aisumercamp_e5large_hybrid_main aisumercamp_e5large_contextual_main

Environment overrides:
  PYTHON_BIN    Python executable, default: .venv/bin/python
  DATA_ROOT     MinerU cache root, default: data/mineru/aisumercamp_qwen3e06b_mineru
  FORCE_FLAG    --force or empty string, default: --force
  VERBOSE_FLAG  --verbose or empty string, default: --verbose

Available experiments:
  aisumercamp_e5large_hybrid_main
  aisumercamp_e5large_semantic_1400
  aisumercamp_qwen3e06b_recursive_512
  aisumercamp_e5large_hier_meta_union
  aisumercamp_e5large_contextual_main
EOF
}

contains_experiment() {
  local candidate="$1"
  local item
  for item in "${EXPERIMENT_NAMES[@]}"; do
    if [[ "$item" == "$candidate" ]]; then
      return 0
    fi
  done
  return 1
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

SELECTED_EXPERIMENTS=()
if [[ "$#" -eq 0 ]]; then
  SELECTED_EXPERIMENTS=("${EXPERIMENT_NAMES[@]}")
else
  for experiment in "$@"; do
    if ! contains_experiment "$experiment"; then
      echo "[ERROR] Unknown experiment: $experiment" >&2
      usage >&2
      exit 1
    fi
    SELECTED_EXPERIMENTS+=("$experiment")
  done
fi

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "[ERROR] DATA_ROOT does not exist: $DATA_ROOT" >&2
  exit 1
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[ERROR] PYTHON_BIN is not executable: $PYTHON_BIN" >&2
  exit 1
fi

mapfile -d '' CACHE_FILES < <(find "$DATA_ROOT" -name '*_content_list_v2.json' -print0 | sort -z)

if [[ "${#CACHE_FILES[@]}" -eq 0 ]]; then
  echo "[ERROR] No *_content_list_v2.json files found under: $DATA_ROOT" >&2
  exit 1
fi

echo "[INFO] Repo root: $REPO_ROOT"
echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] Data root: $DATA_ROOT"
echo "[INFO] Cache files: ${#CACHE_FILES[@]}"
echo "[INFO] Experiments: ${SELECTED_EXPERIMENTS[*]}"

for experiment in "${SELECTED_EXPERIMENTS[@]}"; do
  config_path="config/experiments/${experiment}.yaml"
  collection="$experiment"

  if [[ ! -f "$config_path" ]]; then
    echo "[ERROR] Missing config: $config_path" >&2
    exit 1
  fi

  echo
  echo "============================================================"
  echo "[INFO] Starting experiment: $experiment"
  echo "[INFO] Collection: $collection"
  echo "[INFO] Config: $config_path"
  echo "============================================================"

  for cache_file in "${CACHE_FILES[@]}"; do
    echo "[INFO] Ingesting: $cache_file"
    cmd=(
      env
      -u HTTP_PROXY
      -u HTTPS_PROXY
      -u ALL_PROXY
      -u http_proxy
      -u https_proxy
      -u all_proxy
      "NO_PROXY=${NO_PROXY:-localhost,127.0.0.1}"
      "no_proxy=${no_proxy:-localhost,127.0.0.1}"
      "$PYTHON_BIN"
      scripts/ingest.py
      --path "$cache_file"
      --collection "$collection"
      --config "$config_path"
    )

    if [[ -n "$FORCE_FLAG" ]]; then
      cmd+=("$FORCE_FLAG")
    fi

    if [[ -n "$VERBOSE_FLAG" ]]; then
      cmd+=("$VERBOSE_FLAG")
    fi

    "${cmd[@]}"
  done
done
