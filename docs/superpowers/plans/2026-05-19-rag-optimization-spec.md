# RAG Optimization Spec Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the code and config changes from `docs/rag_optimization_spec.md` so the repository supports E5-mainline experiments, BM25 performance fixes, metadata-aware hierarchical retrieval, contextual `index_text`, and generation/judge evaluation plumbing without case-specific logic.

**Architecture:** Keep all retrieval, rerank, query-planning, and prompt-adjacent behavior config-driven. Add new generalized settings for BM25 and hierarchical chunk-stage behavior, keep raw chunk text unchanged for generation/citation, and route indexing-only context through dedicated metadata fields (`index_text`, profile metadata, diagnostics). Evaluation scripts remain thin wrappers over reusable evaluator classes.

**Tech Stack:** Python 3.10+, dataclasses settings loader, Chroma vector store, BM25 JSON index, pytest, Ruff, existing AISumerCamp evaluation scripts.

---

### Task 1: Add Generalized Retrieval Settings and BM25 Performance Controls

**Files:**
- Modify: `src/core/settings.py`
- Modify: `config/settings.yaml`
- Modify: `src/core/query_engine/sparse_retriever.py`
- Modify: `src/ingestion/storage/bm25_indexer.py`
- Modify: `tests/unit/test_sparse_retriever.py`
- Modify: `tests/unit/test_bm25_indexer_roundtrip.py`
- Modify: `tests/integration/test_hybrid_search.py`
- Modify: `tests/integration/test_query_trace.py`

- [ ] **Step 1: Write the failing tests for BM25 cache and bounded over-fetch**

```python
def test_retrieve_reuses_loaded_bm25_index_when_file_unchanged():
    bm25 = MockBM25Indexer()
    retriever = SparseRetriever(
        settings=MockSettings(),
        bm25_indexer=bm25,
        vector_store=MockVectorStore(),
    )

    retriever.retrieve(["alpha"], top_k=3)
    retriever.retrieve(["beta"], top_k=3)

    assert bm25.load_call_count == 1


def test_retrieve_reloads_bm25_index_when_mtime_changes(tmp_path):
    index_file = tmp_path / "demo_bm25.json"
    index_file.write_text("{}", encoding="utf-8")
    bm25 = MockBM25Indexer(index_dir=str(tmp_path))
    retriever = SparseRetriever(
        settings=MockSettings(),
        bm25_indexer=bm25,
        vector_store=MockVectorStore(),
    )

    retriever.retrieve(["alpha"], collection="demo")
    index_file.write_text("{\"changed\": true}", encoding="utf-8")
    retriever.retrieve(["alpha"], collection="demo")

    assert bm25.load_call_count == 2


def test_filtered_queries_cap_bm25_requested_top_k():
    settings = MockSettings(sparse_top_k=10)
    settings.retrieval.filter_overfetch_multiplier = 4
    settings.retrieval.filter_overfetch_max = 30
    bm25 = MockBM25Indexer()
    retriever = SparseRetriever(settings=settings, bm25_indexer=bm25, vector_store=MockVectorStore())

    retriever.retrieve(["alpha"], top_k=10, filters={"doc_id": {"$in": ["doc_a"]}})

    assert bm25.last_query_top_k == 30
```

- [ ] **Step 2: Run the focused tests to verify they fail for the intended reasons**

Run: `pytest tests/unit/test_sparse_retriever.py tests/unit/test_bm25_indexer_roundtrip.py -q`
Expected: FAIL because the retriever always reloads and filtered queries still over-fetch using the old behavior.

- [ ] **Step 3: Extend settings with retrieval-level BM25 controls**

```python
@dataclass(frozen=True)
class RetrievalSettings:
    dense_top_k: int
    sparse_top_k: int
    fusion_top_k: int
    rrf_k: int
    filter_overfetch_multiplier: int = 4
    filter_overfetch_max: int = 300
    filter_second_pass_multiplier: int = 2
    bm25_reload_policy: str = "mtime"
```

```yaml
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60
  filter_overfetch_multiplier: 4
  filter_overfetch_max: 300
  filter_second_pass_multiplier: 2
  bm25_reload_policy: "mtime"
```

- [ ] **Step 4: Implement mtime-aware BM25 cache and bounded filter over-fetch**

```python
class SparseRetriever:
    def __init__(...):
        self._loaded_collection = None
        self._loaded_index_path = None
        self._loaded_index_signature = None

    def _ensure_index_loaded(self, collection: str) -> tuple[bool, dict[str, Any]]:
        index_path = self.bm25_indexer.get_index_path(collection)
        signature = self._stat_signature(index_path)
        if self._can_reuse_loaded_index(collection, index_path, signature):
            return True, {"bm25_loaded_from_cache": True, "bm25_load_ms": 0.0}

        started = time.perf_counter()
        loaded = self.bm25_indexer.load(collection=collection)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if loaded:
            self._remember_loaded_index(collection, index_path, signature)
        return loaded, {"bm25_loaded_from_cache": False, "bm25_load_ms": elapsed_ms}

    def _bm25_top_k_for_filters(self, effective_top_k: int, filters: dict[str, Any] | None) -> int:
        if not filters:
            return effective_top_k
        requested = max(effective_top_k, effective_top_k * self.filter_overfetch_multiplier)
        return min(requested, self.filter_overfetch_max)
```

```python
class BM25Indexer:
    def get_index_path(self, collection: str = "default") -> Path:
        return self._get_index_path(collection)
```

- [ ] **Step 5: Add trace diagnostics and regression coverage**

```python
trace.record_stage("sparse_retrieval", {
    "method": "bm25",
    "bm25_loaded_from_cache": cache_info["bm25_loaded_from_cache"],
    "bm25_load_ms": cache_info["bm25_load_ms"],
    "bm25_requested_top_k": bm25_top_k,
    "bm25_filter_input_count": len(bm25_results),
    "bm25_filter_kept_count": len(filtered_results),
    "bm25_filter_overfetch_multiplier": self.filter_overfetch_multiplier,
    "bm25_filter_overfetch_max": self.filter_overfetch_max,
}, elapsed_ms=_elapsed)
```

- [ ] **Step 6: Run retrieval-path verification**

Run: `pytest tests/unit/test_sparse_retriever.py tests/unit/test_bm25_indexer_roundtrip.py tests/integration/test_hybrid_search.py tests/integration/test_query_trace.py -q`
Expected: PASS with coverage for cache reuse, reload-on-change, bounded over-fetch, and trace fields.


### Task 2: Implement Metadata-Aware Hierarchical Candidate Union

**Files:**
- Modify: `src/core/settings.py`
- Modify: `src/core/query_engine/hierarchical_search.py`
- Modify: `src/core/query_engine/hybrid_search.py`
- Modify: `src/observability/evaluation/aisumercamp_hierarchical_eval.py`
- Modify: `tests/unit/test_hierarchical_search.py`
- Modify: `tests/unit/test_aisumercamp_hierarchical_eval.py`
- Modify: `tests/unit/test_config_loading.py`

- [ ] **Step 1: Write failing tests for candidate-union behavior**

```python
def test_candidate_union_keeps_global_hits_outside_doc_candidates():
    search = HierarchicalSearch(
        document_retriever=FakeDocumentRetriever([...]),
        hybrid_search=FakeHybridSearch(
            restricted_results=[restricted_hit],
            global_results=[rescued_hit],
        ),
        config=HierarchicalSearchConfig(
            enabled=True,
            chunk_stage_mode="candidate_union",
            global_fallback_top_k=2,
            doc_candidate_boost=0.05,
        ),
    )

    results = search.search("query", top_k=3)

    assert any(result.chunk_id == rescued_hit.chunk_id for result in results)
    assert next(r for r in results if r.chunk_id == restricted_hit.chunk_id).metadata["candidate_source"] in {"doc_restricted", "both"}
```

- [ ] **Step 2: Run the hierarchical tests to confirm the new mode is missing**

Run: `pytest tests/unit/test_hierarchical_search.py tests/unit/test_aisumercamp_hierarchical_eval.py -q`
Expected: FAIL because only hard-filter behavior exists.

- [ ] **Step 3: Extend hierarchical settings with generalized chunk-stage controls**

```python
@dataclass(frozen=True)
class HierarchicalRetrievalChunkStageSettings:
    use_existing_hybrid_search: bool = True
    restrict_to_candidate_docs: bool = True
    mode: str = "hard_filter"
    global_fallback_top_k: int = 10
    doc_candidate_boost: float = 0.05
    per_doc_cap: int = 2
```

- [ ] **Step 4: Implement restricted-plus-global union and source labeling**

```python
def search(...):
    doc_results = self.document_retriever.retrieve(...)
    filter_key, candidate_doc_ids = self._candidate_filter_values(doc_results)
    if self.config.chunk_stage_mode == "candidate_union":
        restricted = self.hybrid_search.search(..., filters=restricted_filters, return_details=True)
        global_hits = self.hybrid_search.search(..., top_k=self.config.global_fallback_top_k, return_details=True)
        merged = self._merge_candidate_sets(
            restricted.results,
            global_hits.results,
            candidate_doc_ids,
        )
        return self._finalize_union_results(merged, top_k, return_details)
```

```python
def _merge_candidate_sets(...):
    # dedupe by chunk_id
    # label source: doc_restricted/global_flat/both
    # apply small configurable score boost when chunk doc_id/doc_hash is in candidate_doc_ids
    # enforce per_doc_cap only after fusion ordering
```

- [ ] **Step 5: Wire diagnostics into evaluation outputs**

```python
diagnostic = {
    "sample_id": sample.sample_id,
    "candidate_source_counts": Counter(hit.metadata.get("candidate_source", "unknown") for hit in hits),
    "doc_stage_hit": doc_hit_rank is not None,
    "chunk_stage_hit": chunk_hit_rank is not None,
    "doc_to_chunk_drop": doc_hit_rank is not None and chunk_hit_rank is None,
    "filter_damage": error_type == "filter_damage",
    "global_candidate_rescued": any(hit.metadata.get("candidate_source") == "global_flat" and hit.source_filename == sample.filename for hit in hits),
}
```

- [ ] **Step 6: Run hierarchical verification**

Run: `pytest tests/unit/test_hierarchical_search.py tests/unit/test_aisumercamp_hierarchical_eval.py tests/unit/test_config_loading.py -q`
Expected: PASS with hard-filter backward compatibility plus candidate-union coverage.


### Task 3: Add Metadata-Rich Document Profiles and Contextual `index_text`

**Files:**
- Modify: `src/ingestion/transform/document_profiler.py`
- Modify: `src/ingestion/storage/document_vector_upserter.py`
- Modify: `src/ingestion/chunking/document_chunker.py`
- Modify: `src/ingestion/embedding/dense_encoder.py`
- Modify: `src/ingestion/embedding/sparse_encoder.py`
- Modify: `src/ingestion/storage/vector_upserter.py`
- Modify: `src/libs/loader/mineru_cached_loader.py`
- Create: `src/ingestion/transform/contextual_index_text.py`
- Modify: `tests/unit/test_document_profiler.py`
- Modify: `tests/unit/test_dense_encoder.py`
- Modify: `tests/unit/test_sparse_encoder.py`
- Modify: `tests/unit/test_document_chunker.py`
- Modify: `tests/unit/test_vector_upserter_idempotency.py`

- [ ] **Step 1: Write failing tests for profile metadata and `index_text` routing**

```python
def test_document_profiler_extracts_company_and_report_type_from_filename_metadata():
    profile = DocumentProfiler().build(document)
    assert profile.metadata["company_name"] == "传音控股"
    assert profile.metadata["document_title"]
    assert profile.metadata["profile_version"] == "filename_ollama_v2"


def test_dense_encoder_prefers_index_text_when_present():
    chunk = Chunk(id="1", text="raw body", metadata={"index_text": "company: 传音控股\\nbody: raw body"})
    encoder.encode([chunk])
    assert embedding.call_history[0] == ["company: 传音控股\\nbody: raw body"]


def test_sparse_encoder_prefers_index_text_when_present():
    chunk = Chunk(id="1", text="raw body", metadata={"index_text": "title company raw body"})
    stats = encoder.encode([chunk])
    assert "title" in stats[0]["term_frequencies"]
```

- [ ] **Step 2: Run the focused ingestion tests to verify the new behavior is absent**

Run: `pytest tests/unit/test_document_profiler.py tests/unit/test_dense_encoder.py tests/unit/test_sparse_encoder.py tests/unit/test_document_chunker.py tests/unit/test_vector_upserter_idempotency.py -q`
Expected: FAIL because profiles do not include the richer metadata and encoders only read `chunk.text`.

- [ ] **Step 3: Add a dedicated contextual-index transform and richer profile metadata**

```python
class ContextualIndexTextBuilder:
    def build_for_chunk(self, chunk: Chunk) -> Chunk:
        prefix_fields = [
            ("company", chunk.metadata.get("company_name")),
            ("title", chunk.metadata.get("document_title")),
            ("date", chunk.metadata.get("report_date")),
            ("section", chunk.metadata.get("section_title")),
            ("page", chunk.metadata.get("page") or chunk.metadata.get("page_num")),
            ("table", self._bounded_table_context(chunk.metadata)),
            ("figure", self._bounded_figure_context(chunk.metadata)),
        ]
        prefix = self._bounded_prefix(prefix_fields, max_chars=600)
        index_text = prefix + "\n\n" + chunk.text if prefix else chunk.text
        chunk.metadata["index_text"] = index_text
        chunk.metadata["index_text_version"] = "contextual_v1"
        return chunk
```

```python
metadata.update({
    "company_name": extracted_company_name,
    "report_year": extracted_report_year,
    "report_type": extracted_report_type,
    "stock_code": extracted_stock_code,
    "broker_name": extracted_broker_name,
    "profile_version": "filename_ollama_v2",
})
```

- [ ] **Step 4: Route encoders and storage through `index_text` without changing generation text**

```python
texts = [chunk.metadata.get("index_text") or chunk.text for chunk in chunks]
```

```python
record = {
    "id": chunk_id,
    "vector": vector,
    "metadata": {
        **chunk.metadata,
        "text": chunk.text,
        "chunk_id": chunk_id,
    },
}
```

- [ ] **Step 5: Preserve page/section/table/figure hints only when present**

```python
metadata["page"] = existing_page_value
metadata["section_title"] = extracted_section_title_if_available
metadata["table_caption"] = existing_table_caption[:200] if existing_table_caption else None
metadata["figure_caption"] = existing_figure_caption[:200] if existing_figure_caption else None
```

- [ ] **Step 6: Run ingestion verification**

Run: `pytest tests/unit/test_document_profiler.py tests/unit/test_dense_encoder.py tests/unit/test_sparse_encoder.py tests/unit/test_document_chunker.py tests/unit/test_vector_upserter_idempotency.py -q`
Expected: PASS with `index_text`-aware encoding and raw `text` still preserved for retrieval output/generation.


### Task 4: Add Experiment Configs and Generation/Judge Evaluation Plumbing

**Files:**
- Create: `config/experiments/aisumercamp_e5large_hybrid_main.yaml`
- Create: `config/experiments/aisumercamp_e5large_semantic_1400.yaml`
- Create: `config/experiments/aisumercamp_qwen3e06b_recursive_512.yaml`
- Create: `config/experiments/aisumercamp_e5large_hier_meta_union.yaml`
- Create: `config/experiments/aisumercamp_e5large_contextual_main.yaml`
- Modify: `scripts/run_aisumercamp_qwen3e06b_eval.py`
- Modify: `scripts/run_aisumercamp_hierarchical_eval.py`
- Modify: `src/observability/evaluation/aisumercamp_eval.py`
- Modify: `src/observability/evaluation/aisumercamp_hierarchical_eval.py`
- Modify: `tests/unit/test_aisumercamp_eval.py`
- Modify: `tests/unit/test_aisumercamp_hierarchical_eval.py`
- Modify: `tests/unit/test_config_loading.py`

- [ ] **Step 1: Write failing tests for new configs and hierarchical generation mode**

```python
def test_load_e5large_hier_meta_union_config():
    settings = load_settings("config/experiments/aisumercamp_e5large_hier_meta_union.yaml")
    assert settings.hierarchical_retrieval.chunk_stage.mode == "candidate_union"


def test_hierarchical_eval_writes_generation_metrics_when_generate_enabled(tmp_path):
    evaluator = AISumerCampHierarchicalEvaluator(..., output_dir=tmp_path)
    result = evaluator.run(mode="hierarchical-generate", ...)
    assert (tmp_path / "generation_metrics.csv").exists()
```

- [ ] **Step 2: Run evaluator/config tests and confirm the new experiment surface is missing**

Run: `pytest tests/unit/test_aisumercamp_eval.py tests/unit/test_aisumercamp_hierarchical_eval.py tests/unit/test_config_loading.py -q`
Expected: FAIL because the new experiment configs and hierarchical generation output path do not exist.

- [ ] **Step 3: Add the experiment configs with isolated collections and results**

```yaml
vector_store:
  collection_name: aisumercamp_e5large_hybrid_main
embedding:
  provider: ollama
  model: jeffh/intfloat-multilingual-e5-large-instruct:f16
  dimensions: 1024
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60
  filter_overfetch_multiplier: 4
  filter_overfetch_max: 300
ingestion:
  splitter: recursive
  chunk_size: 512
  chunk_overlap: 80
  loader: mineru_cached
```

- [ ] **Step 4: Generalize evaluator script naming and generation/judge toggles**

```python
parser = argparse.ArgumentParser(
    description="Evaluate AISumerCamp retrieval/generation for any configured experiment."
)
```

```python
if mode == "hierarchical-generate":
    retrieval_payload = self._run_hierarchical_retrieval(...)
    generation_payload = self._run_generation_and_judge(retrieval_payload, judge=judge)
```

- [ ] **Step 5: Ensure generation always uses raw retrieved `text`, not `index_text`**

```python
context = "\n\n".join(
    f"[{chunk.source_filename}] {chunk.text}"
    for chunk in retrieved_chunks[:top_k]
)
```

- [ ] **Step 6: Run evaluator/config verification**

Run: `pytest tests/unit/test_aisumercamp_eval.py tests/unit/test_aisumercamp_hierarchical_eval.py tests/unit/test_config_loading.py -q`
Expected: PASS with config loading, non-skipped generation artifact writing, and hierarchical generate mode coverage.


### Task 5: Final Verification Sweep

**Files:**
- Modify: `docs/rag_optimization_spec.md` (only if a brief implementation status note is needed)

- [ ] **Step 1: Run the consolidated test suite for touched areas**

Run: `pytest tests/unit/test_sparse_retriever.py tests/unit/test_bm25_indexer_roundtrip.py tests/unit/test_hierarchical_search.py tests/unit/test_document_profiler.py tests/unit/test_dense_encoder.py tests/unit/test_sparse_encoder.py tests/unit/test_aisumercamp_eval.py tests/unit/test_aisumercamp_hierarchical_eval.py tests/unit/test_config_loading.py tests/integration/test_hybrid_search.py tests/integration/test_query_trace.py -q`
Expected: PASS

- [ ] **Step 2: Run static checks for touched modules**

Run: `ruff check src tests config`
Expected: PASS

Run: `mypy src`
Expected: PASS or only pre-existing unrelated issues.

- [ ] **Step 3: Record execution limits**

```text
If AISumerCamp data, BM25 artifacts, or external LLM services are unavailable in the local environment,
do not claim end-to-end benchmark completion. Report code/test verification status separately from runtime dataset evaluation status.
```
