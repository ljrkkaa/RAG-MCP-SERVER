# Task Plan: Qwen3 Embedding Model Comparison

## Goal
Run the experiment described in `docs/qwen3-embedding-model-comparison-experiment.md` end-to-end without modifying existing ingestion databases.

## Current Phase
Phase 5

## Phases

### Phase 1: Requirements & Safety Check
- [x] Confirm read-only constraints from the experiment doc.
- [x] Confirm current code can route retrieval to the matching model-specific index.
- [x] Record findings in `findings.md`.
- **Status:** complete

### Phase 2: Evaluation Entry Point
- [x] Add or adapt evaluation support so each run can load its matching config.
- [x] Verify the change with focused tests or smoke checks.
- [x] Avoid any writes to `data/db`, `data/images`, or ingestion history.
- **Status:** complete

### Phase 3: Read-Only Index Validation
- [x] Validate Chroma count and dimensions for all three collections.
- [x] Validate BM25 presence and document counts for all three collections.
- [x] Write validation output under `results/qwen3_embedding_model_comparison/`.
- **Status:** complete

### Phase 4: Retrieval Evaluation
- [x] Build or reuse a fixed pilot split.
- [x] Run dense-only, hybrid, and hybrid+rerank retrieval evaluation for all three models where supported.
- [x] Write metrics, latency data, and bad cases under `results/qwen3_embedding_model_comparison/`.
- **Status:** complete

### Phase 5: Report & Handoff
- [x] Generate a concise report summarizing validity, metrics, and recommendations.
- [x] Run final verification checks.
- [ ] Summarize outputs and any residual risks for the user.
- **Status:** in_progress

## Key Questions
1. Can every retrieval run load the correct embedding model and Chroma persist directory from config?
2. Are all three Chroma/BM25 indexes valid enough for fair comparison?
3. Which model and retrieval mode gives the best effect/cost tradeoff?

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Use `.venv/bin/python` for all project commands | Matches the experiment doc's uv environment requirement. |
| Treat `data/db`, `data/images`, and ingestion history as read-only | User explicitly wants no database modification after ingestion. |
| Add a dedicated read-only experiment runner instead of using `scripts/evaluate.py` directly | `scripts/evaluate.py` lacks `--config`; a dedicated runner can safely pair each config with its collection. |
| Compute metrics at document level using `basename(source_path) == doc_id` | MMLongBench labels evidence by PDF, while chunks lack stable page metadata in the current index. |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| Sandbox missing bubblewrap for ordinary commands | 1 | Use approved escalated read-only commands; avoid destructive operations. |
| Chroma client conflict during smoke run: existing client path had different settings | 1 | Use the same ChromaSettings as project ChromaStore and avoid creating a second VectorStore during validation. |
