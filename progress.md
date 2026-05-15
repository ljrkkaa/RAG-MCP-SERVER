# Progress: Qwen3 Embedding Model Comparison

## Session Log
- Created planning files for the end-to-end experiment.
- Confirmed initial safety posture: no ingestion, no database deletion, no writes under existing index directories.
- Completed initial code/data discovery.
- Found that `scripts/evaluate.py` cannot safely run this experiment as-is because it lacks a `--config` parameter.
- Decided to add a dedicated read-only experiment runner under `scripts/`.
- First smoke run failed during validation because raw Chroma client settings differed from the project ChromaStore settings for the same path.
- Patched validation to use project-compatible Chroma client settings and direct collection reads for the BM25-to-Chroma join sample.
- Smoke run with `--max-queries 1` completed across all three models.
- Full run completed across E06B/E4B/E8B with 60 `pilot_test` queries each.
- Output verification passed: required files exist, all three indexes are valid, retrieval rows = 540, latency rows = 360, badcase lines = 271.
