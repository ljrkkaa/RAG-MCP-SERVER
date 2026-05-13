# Semantic Chunking Design

**Date:** 2026-05-13

**Goal**

Replace the current heuristic `semantic` splitter with an embedding-driven semantic chunker that reuses the project's configured embedding provider (`openai`, `azure`, or `ollama`) and splits text at semantic topic shifts rather than at fixed structural boundaries alone.

**Current State**

- The existing `semantic` splitter is a heuristic paragraph/sentence-aware splitter.
- It does not compute embeddings, semantic distances, or statistical breakpoints.
- The project already has a pluggable embedding abstraction at `src/libs/embedding/` with batch embedding support through `EmbeddingFactory`.

**Requirements**

1. Keep the public splitter selection as `ingestion.splitter: semantic`.
2. Reuse the existing embedding provider configured under `settings.embedding`.
3. Implement the semantic chunking pipeline described by the user:
   - sentence splitting
   - context-aware sentence window construction (`buffer_size`)
   - batch embedding of windows
   - adjacent semantic distance calculation
   - statistical breakpoint detection
   - sentence merge into final chunks
4. Support these breakpoint strategies:
   - `percentile`
   - `standard_deviation`
   - `interquartile`
   - `gradient`
5. Preserve current `BaseSplitter` and `SplitterFactory` integration.
6. Keep `chunk_size` and `chunk_overlap` behavior as safety controls, not the primary segmentation rule.
7. Cover the new behavior with deterministic unit tests that do not depend on external APIs.

**Non-Goals**

- Do not add a dedicated Hugging Face dependency just for semantic chunking.
- Do not require `langchain_experimental`.
- Do not change the retrieval or ingestion pipeline contracts outside what is needed to configure and instantiate the splitter.
- Do not remove support for the existing `recursive` splitter.

## Architecture

### 1. Splitter Algorithm

The new `SemanticSplitter` will live at `src/libs/splitter/semantic_splitter.py` and will perform these steps:

1. Validate input text using `BaseSplitter.validate_text`.
2. Split the text into ordered sentences using a sentence regex that supports English and Chinese punctuation.
3. Build a context window for each sentence:
   - for sentence `i`, concatenate sentences from `i - buffer_size` through `i + buffer_size`
   - preserve original sentence order
4. Create an embedding client by calling `EmbeddingFactory.create(settings)`.
5. Batch-embed all context windows through the existing `embed(texts)` interface.
6. Compute cosine distance between each adjacent pair of window embeddings.
7. Detect breakpoints according to the configured statistical method.
8. Split the original sentence sequence at those breakpoints.
9. Merge sentence groups into chunk strings.
10. If any merged chunk exceeds `chunk_size`, perform a second pass inside that chunk using sentence boundaries first and raw character fallback only if a single sentence is oversized.
11. If `chunk_overlap > 0`, prefix each chunk after the first with a tail excerpt from the previous final chunk, matching current splitter semantics.

### 2. Breakpoint Detection

Breakpoint calculation will be implemented inside the splitter without third-party semantic chunking wrappers.

Supported modes:

- `percentile`
  - Compute the requested percentile over adjacent cosine distances.
  - Mark indices with distances strictly greater than the threshold.
- `standard_deviation`
  - Threshold = `mean + amount * stddev`.
  - Mark indices above the threshold.
- `interquartile`
  - Threshold = `Q3 + amount * IQR`.
  - Mark indices above the threshold.
- `gradient`
  - Compute first differences over the adjacent distance sequence.
  - Apply percentile thresholding to the gradient sequence.
  - Convert flagged gradient positions back into sentence breakpoints.

Behavior rules:

- If there are fewer than two sentences, return the whole text as one chunk.
- If there are too few distance points for a robust statistical method, return a single semantic segment and rely only on `chunk_size` overflow splitting.
- Always enforce monotonic, in-range breakpoint indices.
- Always keep at least `min_chunk_sentences` sentences per semantic chunk by suppressing too-dense breakpoints.

### 3. Configuration

The existing `ingestion` section will be extended with an optional nested block:

```yaml
ingestion:
  chunk_size: 2000
  chunk_overlap: 200
  splitter: semantic
  batch_size: 100
  semantic_chunking:
    buffer_size: 1
    breakpoint_threshold_type: percentile
    breakpoint_threshold_amount: 95
    min_chunk_sentences: 1
```

Defaults:

- `buffer_size = 1`
- `breakpoint_threshold_type = "percentile"`
- `breakpoint_threshold_amount = 95`
- `min_chunk_sentences = 1`

Validation rules:

- `buffer_size >= 0`
- `breakpoint_threshold_type` must be one of the four supported values
- `breakpoint_threshold_amount` must be numeric
- `min_chunk_sentences >= 1`

Settings changes:

- Add a `semantic_chunking: Optional[Dict[str, Any]]` field to `IngestionSettings`
- Parse the optional block in `Settings.from_dict`
- Leave existing configs valid when the block is absent

### 4. Embedding Reuse

The splitter will reuse the project embedding abstraction exactly as configured in `settings.embedding`.

Implications:

- Changing the embedding model or provider in settings automatically changes semantic chunking behavior.
- `semantic` splitting will work with OpenAI, Azure, and Ollama as long as the configured provider can batch-embed the generated windows.
- Tests must stub the embedding client instead of calling external services.

### 5. File Changes

Files to modify:

- `src/libs/splitter/semantic_splitter.py`
  - replace the heuristic implementation with embedding-driven semantic chunking
- `src/libs/splitter/splitter_factory.py`
  - keep `semantic` registration intact
- `src/core/settings.py`
  - add parsing support for `ingestion.semantic_chunking`
- `tests/unit/test_semantic_splitter.py`
  - replace heuristic-focused tests with semantic algorithm tests
- `tests/unit/test_config_loading.py`
  - add config parsing coverage for `semantic_chunking`

Files not expected to require changes:

- `src/ingestion/chunking/document_chunker.py`
- `src/ingestion/pipeline.py`
- embedding provider implementations under `src/libs/embedding/`

## Error Handling

- Invalid text input should continue to raise `ValueError` through `BaseSplitter`.
- Invalid semantic chunking config should raise `ValueError` during splitter initialization with a clear message naming the field.
- Embedding provider failures should be wrapped as `RuntimeError` with chunking context while preserving the root cause.
- If embedding output count does not match the number of windows, the splitter should raise `RuntimeError`.

## Testing Strategy

Unit tests will use a fake embedding provider with deterministic vectors so semantic boundaries can be asserted without network calls.

Required tests:

1. Factory creates the semantic splitter.
2. Config parsing loads the optional `semantic_chunking` block.
3. Sentence windows are built with the configured `buffer_size`.
4. `percentile` breakpoint detection splits two different topics.
5. `standard_deviation` breakpoint detection marks an outlier jump.
6. `interquartile` breakpoint detection marks an outlier jump.
7. `gradient` detection finds a semantic turning point.
8. Oversized semantic chunks are split by sentence boundaries before raw character fallback.
9. `chunk_overlap` carries context into later chunks.
10. Invalid `breakpoint_threshold_type` is rejected.
11. Empty text is rejected.
12. Embedding client usage is batch-oriented and reuses `EmbeddingFactory.create(settings)`.

## Git Strategy

- Do not destructively reset the branch.
- Replace the implementation introduced by commit `ba15083` with the new embedding-driven version in a new commit.
- Preserve the user's uncommitted `config/settings.yaml` change to `chunk_size`.

## Success Criteria

- `semantic` splitting uses embedding-based semantic breakpoints instead of heuristic sentence packing.
- The implementation works with any existing project embedding provider.
- Unit tests pass locally for the new splitter and config handling.
- No unrelated files are changed except the design/plan docs and the semantic chunking implementation/testing files.
