# Findings: Qwen3 Embedding Model Comparison

## Experiment Constraints
- The experiment must start from existing ingestion results.
- Do not run `scripts/ingest.py`, do not use `--force`, and do not delete or overwrite `data/db/chroma`, `data/db/bm25`, or `data/images`.
- Use the uv environment via `.venv/bin/python`.
- Experiment outputs are allowed under `results/qwen3_embedding_model_comparison/`.

## Known Index Mapping
- E06B: `config/experiments/qwen3e06b.yaml`, Chroma `data/db/chroma/qwen3e06b`, BM25 `data/db/bm25/mmlongbench_qwen3e06b`, collection `mmlongbench_qwen3e06b`.
- E4B: `config/experiments/qwen3e4b.yaml`, Chroma `data/db/chroma/qwen3e4b`, BM25 `data/db/bm25/mmlongbench_qwen3e4b`, collection `mmlongbench_qwen3e4b`.
- E8B: `config/experiments/qwen3e8b.yaml`, Chroma `data/db/chroma/qwen3e8b`, BM25 `data/db/bm25/mmlongbench_qwen3e8b`, collection `mmlongbench_qwen3e8b`.

## Code Findings
- `scripts/query.py` supports `--config` and routes Chroma via config plus `--collection`.
- `scripts/query.py` routes BM25 via `data/db/bm25/<collection>`.
- `scripts/evaluate.py` currently lacks `--config`, so it is not safe for model-specific dense evaluation without adaptation.
- Chroma metadata includes `source_path`, `chunk_index`, `text`, `chunk_id`, but sampled records did not include `page_num`.
- MMLongBench parquet has 1091 rows and 135 unique `doc_id`; all 135 match PDF basenames under `MMLongBench/documents`.
- Sampled E06B Chroma embeddings have dimension 1024 and collection count 18799.

## Evaluation Approach
- Generate or reuse a fixed split at `results/qwen3_embedding_model_comparison/split_manifest.json`.
- Evaluate `pilot_test` with one hybrid-detail call per sample/model, then derive dense-only metrics from `dense_results` and hybrid metrics from fused results.
- Mark rerank groups as skipped if reranking is disabled or provider is `none`.
