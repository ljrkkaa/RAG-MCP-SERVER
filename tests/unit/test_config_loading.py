"""Tests for settings loading and validation."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from src.core.settings import SettingsError, load_settings


def _write_yaml(path: Path, content: str) -> None:
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def _base_settings_yaml(semantic_chunking_block: str = "") -> str:
    return f"""
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      provider: openai
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
        - mrr
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    ingestion:
      chunk_size: 1000
      chunk_overlap: 200
      splitter: recursive
      batch_size: 100
{textwrap.indent(textwrap.dedent(semantic_chunking_block).strip(), "      ") if semantic_chunking_block else ""}
    """


def test_load_settings_success(tmp_path: Path) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      provider: openai
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
        - mrr
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    ingestion:
      chunk_size: 1000
      chunk_overlap: 200
      splitter: recursive
      batch_size: 100
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    settings = load_settings(settings_path)

    assert settings.llm.provider == "openai"
    assert settings.embedding.dimensions == 1536
    assert settings.vector_store.collection_name == "knowledge_hub"
    assert settings.retrieval.rrf_k == 60
    assert settings.rerank.provider == "none"
    assert settings.evaluation.metrics == ["hit_rate", "mrr"]
    assert settings.observability.log_level == "INFO"
    assert settings.ingestion is not None


def test_missing_required_field_raises_error(tmp_path: Path) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    with pytest.raises(SettingsError, match="embedding.provider"):
        load_settings(settings_path)


def test_load_settings_with_semantic_chunking_block(tmp_path: Path) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      provider: openai
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
        - mrr
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    ingestion:
      chunk_size: 1000
      chunk_overlap: 200
      splitter: recursive
      batch_size: 100
      semantic_chunking:
        buffer_size: 2
        breakpoint_threshold_type: percentile
        breakpoint_threshold_amount: 82
        min_chunk_sentences: 3
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    settings = load_settings(settings_path)

    assert settings.ingestion is not None
    assert settings.ingestion.semantic_chunking == {
        "buffer_size": 2,
        "breakpoint_threshold_type": "percentile",
        "breakpoint_threshold_amount": 82,
        "min_chunk_sentences": 3,
    }


def test_load_settings_with_hierarchical_retrieval_block(tmp_path: Path) -> None:
    config = _base_settings_yaml(
        """
        """
    )
    config += """
    hierarchical_retrieval:
      enabled: true
      data_source:
        kind: mineru_cache
        cache_root: ./data/mineru/aisumercamp_qwen3e06b_mineru
        method_dir: hybrid_auto
        run_mineru_when_cache_missing: false
      doc_stage:
        enabled: true
        collection_name: aisumercamp_docs
        top_k: 10
        min_profile_length: 120
        extractor_mode: rule_first
        use_llm_fallback: true
        fallback_source_chars: 2000
        llm:
          provider: ollama
          model: qcwind/qwen3-8b-instruct-Q4-K-M
          base_url: http://localhost:11436
          temperature: 0.0
          max_tokens: 2048
      chunk_stage:
        use_existing_hybrid_search: true
        restrict_to_candidate_docs: true
        mode: candidate_union
        global_fallback_top_k: 10
        doc_candidate_boost: 0.05
        per_doc_cap: 2
      fallback:
        allow_global_chunk_search_when_doc_stage_empty: true
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    settings = load_settings(settings_path)

    assert settings.hierarchical_retrieval is not None
    assert settings.hierarchical_retrieval.enabled is True
    assert settings.hierarchical_retrieval.data_source.cache_root.endswith(
        "aisumercamp_qwen3e06b_mineru"
    )
    assert settings.hierarchical_retrieval.doc_stage.collection_name == "aisumercamp_docs"
    assert settings.hierarchical_retrieval.doc_stage.top_k == 10
    assert settings.hierarchical_retrieval.doc_stage.use_llm_fallback is True
    assert settings.hierarchical_retrieval.doc_stage.fallback_source_chars == 2000
    assert settings.hierarchical_retrieval.chunk_stage.mode == "candidate_union"
    assert settings.hierarchical_retrieval.chunk_stage.global_fallback_top_k == 10
    assert settings.hierarchical_retrieval.chunk_stage.doc_candidate_boost == 0.05
    assert settings.hierarchical_retrieval.chunk_stage.per_doc_cap == 2
    assert settings.hierarchical_retrieval.doc_stage.llm == {
        "provider": "ollama",
        "model": "qcwind/qwen3-8b-instruct-Q4-K-M",
        "base_url": "http://localhost:11436",
        "temperature": 0.0,
        "max_tokens": 2048,
    }
    assert settings.hierarchical_retrieval.fallback.allow_global_chunk_search_when_doc_stage_empty


def test_load_settings_with_query_rewrite_block(tmp_path: Path) -> None:
    config = _base_settings_yaml()
    config += """
    query_rewrite:
      enabled: true
      trigger_mode: controlled_v1
      provider: openai
      model: qwen-plus
      base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
      api_key_env: DASHSCOPE_API_KEY
      temperature: 0.0
      max_tokens: 1024
      prompt_path: config/prompts/query_rewrite_financial_rag.txt
      max_sub_queries: 2
      min_query_chars_for_skip: 24
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    settings = load_settings(settings_path)

    assert settings.query_rewrite is not None
    assert settings.query_rewrite.enabled is True
    assert settings.query_rewrite.model == "qwen-plus"
    assert settings.query_rewrite.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert settings.query_rewrite.max_sub_queries == 2
    assert settings.query_rewrite.min_query_chars_for_skip == 24


def test_load_settings_with_non_mapping_semantic_chunking_raises_error(
    tmp_path: Path,
) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      provider: openai
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
        - mrr
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    ingestion:
      chunk_size: 1000
      chunk_overlap: 200
      splitter: recursive
      batch_size: 100
      semantic_chunking: true
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    with pytest.raises(SettingsError, match="ingestion.semantic_chunking"):
        load_settings(settings_path)


@pytest.mark.parametrize(
    ("semantic_chunking_block", "expected_error"),
    [
        (
            """
            semantic_chunking:
              buffer_size: true
            """,
            "ingestion.semantic_chunking.buffer_size",
        ),
        (
            """
            semantic_chunking:
              breakpoint_threshold_amount: abc
            """,
            "ingestion.semantic_chunking.breakpoint_threshold_amount",
        ),
        (
            """
            semantic_chunking:
              min_chunk_sentences: x
            """,
            "ingestion.semantic_chunking.min_chunk_sentences",
        ),
        (
            """
            semantic_chunking:
              breakpoint_threshold_type: unknown
            """,
            "ingestion.semantic_chunking.breakpoint_threshold_type",
        ),
        (
            """
            semantic_chunking:
              buffer_size: -1
            """,
            "ingestion.semantic_chunking.buffer_size",
        ),
        (
            """
            semantic_chunking:
              breakpoint_threshold_type: percentile
              breakpoint_threshold_amount: -0.1
            """,
            "ingestion.semantic_chunking.breakpoint_threshold_amount",
        ),
        (
            """
            semantic_chunking:
              min_chunk_sentences: 0
            """,
            "ingestion.semantic_chunking.min_chunk_sentences",
        ),
    ],
)
def test_load_settings_with_invalid_semantic_chunking_fields_raises_error(
    tmp_path: Path,
    semantic_chunking_block: str,
    expected_error: str,
) -> None:
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, _base_settings_yaml(semantic_chunking_block))

    with pytest.raises(SettingsError, match=expected_error):
        load_settings(settings_path)
