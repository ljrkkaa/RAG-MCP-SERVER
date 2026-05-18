uv run python scripts/ingest.py --path MMLongBench/documents --collection mmlongbench --config config/settings.yaml --force

uv run python scripts/ingest.py \
  --path data/mineru/aisumercamp_qwen3e06b_mineru \
  --collection aisumercamp_hierarchical_20260517 \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --force

.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_qwen3e4b_mineru \
  --config config/experiments/aisumercamp_qwen3e4b_mineru.yaml \
  --force \
  -v

.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_e5large_mineru \
  --config config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml \
  --force \
  -v


# Ollama local service layout.
# One service for embedding, one service for qcwind/qwen3-8b-instruct-Q4-K-M.
#
# Embedding: http://localhost:11434
CUDA_VISIBLE_DEVICES=0,1 \
OLLAMA_HOST=127.0.0.1:11434 \
OLLAMA_KEEP_ALIVE=24h \
OLLAMA_NUM_PARALLEL=32 \
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_CONTEXT_LENGTH=32768 \
OLLAMA_GPU_OVERHEAD=0 \
OLLAMA_MAX_LOADED_MODELS=1 \
OLLAMA_LOAD_TIMEOUT=10m \
nohup ollama serve > ~/ollama-embedding.log 2>&1 &

# Document profile LLM: http://localhost:11436
CUDA_VISIBLE_DEVICES=2,3 \
OLLAMA_HOST=127.0.0.1:11436 \
OLLAMA_KEEP_ALIVE=24h \
OLLAMA_NUM_PARALLEL=2 \
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_CONTEXT_LENGTH=32768 \
OLLAMA_GPU_OVERHEAD=0 \
OLLAMA_MAX_LOADED_MODELS=1 \
OLLAMA_LOAD_TIMEOUT=10m \
nohup ollama serve > ~/ollama-qcwind.log 2>&1 &

# Health checks
curl -s http://localhost:11434/api/ps
curl -s http://localhost:11436/api/ps

# Test the Qwen3 8B LLM endpoint.
curl -s http://localhost:11436/api/generate \
  -d '{"model":"qcwind/qwen3-8b-instruct-Q4-K-M","prompt":"test","stream":false,"options":{"num_predict":8}}'
