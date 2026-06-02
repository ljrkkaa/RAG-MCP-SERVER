"""Configuration loading and validation for the Modular RAG MCP Server."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

# ---------------------------------------------------------------------------
# Repo root & path resolution
# ---------------------------------------------------------------------------
# Anchored to this file's location: <repo>/src/core/settings.py → parents[2]
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# Default absolute path to settings.yaml
DEFAULT_SETTINGS_PATH: Path = REPO_ROOT / "config" / "settings.yaml"
SEMANTIC_CHUNKING_BREAKPOINT_TYPES = {
    "percentile",
    "standard_deviation",
    "interquartile",
    "gradient",
}


def resolve_path(relative: Union[str, Path]) -> Path:
    """Resolve a repo-relative path to an absolute path.

    If *relative* is already absolute it is returned as-is.  Otherwise
    it is resolved against :data:`REPO_ROOT`.

    >>> resolve_path("config/settings.yaml")  # doctest: +SKIP
    PosixPath('/home/user/Modular-RAG-MCP-Server/config/settings.yaml')
    """
    p = Path(relative)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


class SettingsError(ValueError):
    """Raised when settings validation fails."""


def _require_mapping(data: Dict[str, Any], key: str, path: str) -> Dict[str, Any]:
    value = data.get(key)
    if value is None:
        raise SettingsError(f"Missing required field: {path}.{key}")
    if not isinstance(value, dict):
        raise SettingsError(f"Expected mapping for field: {path}.{key}")
    return value


def _require_value(data: Dict[str, Any], key: str, path: str) -> Any:
    if key not in data or data.get(key) is None:
        raise SettingsError(f"Missing required field: {path}.{key}")
    return data[key]


def _require_str(data: Dict[str, Any], key: str, path: str) -> str:
    value = _require_value(data, key, path)
    if not isinstance(value, str) or not value.strip():
        raise SettingsError(f"Expected non-empty string for field: {path}.{key}")
    return value


def _require_int(data: Dict[str, Any], key: str, path: str) -> int:
    value = _require_value(data, key, path)
    if not isinstance(value, int):
        raise SettingsError(f"Expected integer for field: {path}.{key}")
    return value


def _require_number(data: Dict[str, Any], key: str, path: str) -> float:
    value = _require_value(data, key, path)
    if not isinstance(value, (int, float)):
        raise SettingsError(f"Expected number for field: {path}.{key}")
    return float(value)


def _require_bool(data: Dict[str, Any], key: str, path: str) -> bool:
    value = _require_value(data, key, path)
    if not isinstance(value, bool):
        raise SettingsError(f"Expected boolean for field: {path}.{key}")
    return value


def _require_list(data: Dict[str, Any], key: str, path: str) -> List[Any]:
    value = _require_value(data, key, path)
    if not isinstance(value, list):
        raise SettingsError(f"Expected list for field: {path}.{key}")
    return value


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_plain_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_semantic_chunking_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if "buffer_size" in config:
        value = config["buffer_size"]
        if not _is_plain_int(value):
            raise SettingsError(
                "Expected integer for field: ingestion.semantic_chunking.buffer_size"
            )
        if value < 0:
            raise SettingsError(
                "Expected integer >= 0 for field: ingestion.semantic_chunking.buffer_size"
            )

    breakpoint_type = "percentile"
    if "breakpoint_threshold_type" in config:
        value = config["breakpoint_threshold_type"]
        if not isinstance(value, str) or not value.strip():
            raise SettingsError(
                "Expected non-empty string for field: "
                "ingestion.semantic_chunking.breakpoint_threshold_type"
            )
        breakpoint_type = value.lower()
        if breakpoint_type not in SEMANTIC_CHUNKING_BREAKPOINT_TYPES:
            raise SettingsError(
                "Unsupported value for field: "
                "ingestion.semantic_chunking.breakpoint_threshold_type"
            )

    if "breakpoint_threshold_amount" in config:
        value = config["breakpoint_threshold_amount"]
        if not _is_plain_number(value):
            raise SettingsError(
                "Expected finite number for field: "
                "ingestion.semantic_chunking.breakpoint_threshold_amount"
            )

        amount = float(value)
        if not math.isfinite(amount):
            raise SettingsError(
                "Expected finite number for field: "
                "ingestion.semantic_chunking.breakpoint_threshold_amount"
            )
        if breakpoint_type in {"percentile", "gradient"}:
            if not 0.0 <= amount <= 100.0:
                raise SettingsError(
                    "Expected number between 0 and 100 for field: "
                    "ingestion.semantic_chunking.breakpoint_threshold_amount"
                )
        elif amount < 0.0:
            raise SettingsError(
                "Expected number >= 0 for field: "
                "ingestion.semantic_chunking.breakpoint_threshold_amount"
            )

    if "min_chunk_sentences" in config:
        value = config["min_chunk_sentences"]
        if not _is_plain_int(value):
            raise SettingsError(
                "Expected integer for field: ingestion.semantic_chunking.min_chunk_sentences"
            )
        if value < 1:
            raise SettingsError(
                "Expected integer >= 1 for field: "
                "ingestion.semantic_chunking.min_chunk_sentences"
            )

    return config


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    # Azure/OpenAI-specific optional fields
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    azure_endpoint: Optional[str] = None
    deployment_name: Optional[str] = None
    # Ollama-specific optional fields
    base_url: Optional[str] = None


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str
    model: str
    dimensions: int
    # Azure-specific optional fields
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    azure_endpoint: Optional[str] = None
    deployment_name: Optional[str] = None
    # Ollama-specific optional fields
    base_url: Optional[str] = None


@dataclass(frozen=True)
class VectorStoreSettings:
    provider: str
    persist_directory: str
    collection_name: str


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


@dataclass(frozen=True)
class HierarchicalRetrievalDataSourceSettings:
    kind: str = "mineru_cache"
    cache_root: str = "./data/mineru"
    method_dir: str = "hybrid_auto"
    run_mineru_when_cache_missing: bool = False


@dataclass(frozen=True)
class HierarchicalRetrievalDocStageSettings:
    enabled: bool = True
    collection_name: str = "docs"
    top_k: int = 10
    min_profile_length: int = 120
    extractor_mode: str = "rule_first"
    use_llm_fallback: bool = True
    fallback_source_chars: int = 2000
    llm: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class HierarchicalRetrievalChunkStageSettings:
    use_existing_hybrid_search: bool = True
    restrict_to_candidate_docs: bool = True
    mode: str = "hard_filter"
    global_fallback_top_k: int = 10
    doc_candidate_boost: float = 0.05
    per_doc_cap: int = 2


@dataclass(frozen=True)
class HierarchicalRetrievalFallbackSettings:
    allow_global_chunk_search_when_doc_stage_empty: bool = True


@dataclass(frozen=True)
class HierarchicalRetrievalSettings:
    enabled: bool = False
    data_source: HierarchicalRetrievalDataSourceSettings = field(
        default_factory=HierarchicalRetrievalDataSourceSettings
    )
    doc_stage: HierarchicalRetrievalDocStageSettings = field(
        default_factory=HierarchicalRetrievalDocStageSettings
    )
    chunk_stage: HierarchicalRetrievalChunkStageSettings = field(
        default_factory=HierarchicalRetrievalChunkStageSettings
    )
    fallback: HierarchicalRetrievalFallbackSettings = field(
        default_factory=HierarchicalRetrievalFallbackSettings
    )


@dataclass(frozen=True)
class RerankSettings:
    enabled: bool
    provider: str
    model: str
    top_k: int
    score_blend: bool = False
    retrieval_weight: float = 0.35
    rerank_weight: float = 0.45
    metadata_weight: float = 0.20
    timeout: float = 30.0
    fallback_on_error: bool = True


@dataclass(frozen=True)
class QueryRewriteSettings:
    enabled: bool = False
    trigger_mode: str = "controlled_v1"
    provider: str = "openai"
    model: str = ""
    base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 1024
    prompt_path: str = "config/prompts/query_rewrite.txt"
    max_sub_queries: int = 2
    min_query_chars_for_skip: int = 24


@dataclass(frozen=True)
class EvaluationSettings:
    enabled: bool
    provider: str
    metrics: List[str]


@dataclass(frozen=True)
class ObservabilitySettings:
    log_level: str
    trace_enabled: bool
    trace_file: str
    structured_logging: bool


@dataclass(frozen=True)
class VisionLLMSettings:
    enabled: bool
    provider: str
    model: str
    max_image_size: int
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    azure_endpoint: Optional[str] = None
    deployment_name: Optional[str] = None
    base_url: Optional[str] = None


@dataclass(frozen=True)
class IngestionSettings:
    chunk_size: int
    chunk_overlap: int
    splitter: str
    batch_size: int
    loader: str = "pdf"
    mineru: Optional[Dict[str, Any]] = None
    chunk_refiner: Optional[Dict[str, Any]] = None  # 动态配置
    metadata_enricher: Optional[Dict[str, Any]] = None  # 动态配置
    semantic_chunking: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings
    embedding: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings
    rerank: RerankSettings
    evaluation: EvaluationSettings
    observability: ObservabilitySettings
    ingestion: Optional[IngestionSettings] = None
    vision_llm: Optional[VisionLLMSettings] = None
    hierarchical_retrieval: Optional[HierarchicalRetrievalSettings] = None
    query_rewrite: Optional[QueryRewriteSettings] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Settings":
        if not isinstance(data, dict):
            raise SettingsError("Settings root must be a mapping")

        llm = _require_mapping(data, "llm", "settings")
        embedding = _require_mapping(data, "embedding", "settings")
        vector_store = _require_mapping(data, "vector_store", "settings")
        retrieval = _require_mapping(data, "retrieval", "settings")
        rerank = _require_mapping(data, "rerank", "settings")
        evaluation = _require_mapping(data, "evaluation", "settings")
        observability = _require_mapping(data, "observability", "settings")
        hierarchical_retrieval_settings = None
        query_rewrite_settings = None

        ingestion_settings = None
        if "ingestion" in data:
            ingestion = _require_mapping(data, "ingestion", "settings")
            mineru = ingestion.get("mineru")
            if mineru is not None and not isinstance(mineru, dict):
                raise SettingsError("Expected mapping for field: ingestion.mineru")
            semantic_chunking = ingestion.get("semantic_chunking")
            if semantic_chunking is not None and not isinstance(semantic_chunking, dict):
                raise SettingsError("Expected mapping for field: ingestion.semantic_chunking")
            if semantic_chunking is not None:
                semantic_chunking = _validate_semantic_chunking_config(semantic_chunking)
            ingestion_settings = IngestionSettings(
                chunk_size=_require_int(ingestion, "chunk_size", "ingestion"),
                chunk_overlap=_require_int(ingestion, "chunk_overlap", "ingestion"),
                splitter=_require_str(ingestion, "splitter", "ingestion"),
                batch_size=_require_int(ingestion, "batch_size", "ingestion"),
                loader=str(ingestion.get("loader", "pdf")),
                mineru=mineru,
                chunk_refiner=ingestion.get("chunk_refiner"),  # 可选配置
                metadata_enricher=ingestion.get("metadata_enricher"),  # 可选配置
                semantic_chunking=semantic_chunking,
            )

        vision_llm_settings = None
        if "vision_llm" in data:
            vision_llm = _require_mapping(data, "vision_llm", "settings")
            vision_llm_settings = VisionLLMSettings(
                enabled=_require_bool(vision_llm, "enabled", "vision_llm"),
                provider=_require_str(vision_llm, "provider", "vision_llm"),
                model=_require_str(vision_llm, "model", "vision_llm"),
                max_image_size=_require_int(vision_llm, "max_image_size", "vision_llm"),
                api_key=vision_llm.get("api_key"),
                api_version=vision_llm.get("api_version"),
                azure_endpoint=vision_llm.get("azure_endpoint"),
                deployment_name=vision_llm.get("deployment_name"),
                base_url=vision_llm.get("base_url"),
            )

        if "hierarchical_retrieval" in data:
            hierarchical = _require_mapping(
                data, "hierarchical_retrieval", "settings"
            )
            data_source = hierarchical.get("data_source") or {}
            doc_stage = hierarchical.get("doc_stage") or {}
            chunk_stage = hierarchical.get("chunk_stage") or {}
            fallback = hierarchical.get("fallback") or {}
            doc_stage_llm = doc_stage.get("llm") or {}
            for key, value in (
                ("data_source", data_source),
                ("doc_stage", doc_stage),
                ("chunk_stage", chunk_stage),
                ("fallback", fallback),
                ("doc_stage.llm", doc_stage_llm),
            ):
                if not isinstance(value, dict):
                    raise SettingsError(
                        f"Expected mapping for field: hierarchical_retrieval.{key}"
                    )

            hierarchical_retrieval_settings = HierarchicalRetrievalSettings(
                enabled=bool(hierarchical.get("enabled", False)),
                data_source=HierarchicalRetrievalDataSourceSettings(
                    kind=str(data_source.get("kind", "mineru_cache")),
                    cache_root=str(data_source.get("cache_root", "./data/mineru")),
                    method_dir=str(data_source.get("method_dir", "hybrid_auto")),
                    run_mineru_when_cache_missing=bool(
                        data_source.get("run_mineru_when_cache_missing", False)
                    ),
                ),
                doc_stage=HierarchicalRetrievalDocStageSettings(
                    enabled=bool(doc_stage.get("enabled", True)),
                    collection_name=str(doc_stage.get("collection_name", "docs")),
                    top_k=int(doc_stage.get("top_k", 10)),
                    min_profile_length=int(doc_stage.get("min_profile_length", 120)),
                    extractor_mode=str(doc_stage.get("extractor_mode", "rule_first")),
                    use_llm_fallback=bool(doc_stage.get("use_llm_fallback", True)),
                    fallback_source_chars=int(doc_stage.get("fallback_source_chars", 2000)),
                    llm={
                        "provider": str(doc_stage_llm.get("provider", "ollama")),
                        "model": str(doc_stage_llm.get("model", "")),
                        "base_url": doc_stage_llm.get("base_url"),
                        "temperature": float(doc_stage_llm.get("temperature", 0.0)),
                        "max_tokens": int(doc_stage_llm.get("max_tokens", 2048)),
                    },
                ),
                chunk_stage=HierarchicalRetrievalChunkStageSettings(
                    use_existing_hybrid_search=bool(
                        chunk_stage.get("use_existing_hybrid_search", True)
                    ),
                    restrict_to_candidate_docs=bool(
                        chunk_stage.get("restrict_to_candidate_docs", True)
                    ),
                    mode=str(chunk_stage.get("mode", "hard_filter")),
                    global_fallback_top_k=int(chunk_stage.get("global_fallback_top_k", 10)),
                    doc_candidate_boost=float(chunk_stage.get("doc_candidate_boost", 0.05)),
                    per_doc_cap=int(chunk_stage.get("per_doc_cap", 2)),
                ),
                fallback=HierarchicalRetrievalFallbackSettings(
                    allow_global_chunk_search_when_doc_stage_empty=bool(
                        fallback.get(
                            "allow_global_chunk_search_when_doc_stage_empty",
                            True,
                        )
                    ),
                ),
            )

        if "query_rewrite" in data:
            query_rewrite = _require_mapping(data, "query_rewrite", "settings")
            query_rewrite_settings = QueryRewriteSettings(
                enabled=bool(query_rewrite.get("enabled", False)),
                trigger_mode=str(query_rewrite.get("trigger_mode", "controlled_v1")),
                provider=str(query_rewrite.get("provider", "openai")),
                model=str(query_rewrite.get("model", "")),
                base_url=query_rewrite.get("base_url"),
                api_key_env=str(query_rewrite.get("api_key_env", "OPENAI_API_KEY")),
                temperature=float(query_rewrite.get("temperature", 0.0)),
                max_tokens=int(query_rewrite.get("max_tokens", 1024)),
                prompt_path=str(
                    query_rewrite.get("prompt_path", "config/prompts/query_rewrite.txt")
                ),
                max_sub_queries=int(query_rewrite.get("max_sub_queries", 2)),
                min_query_chars_for_skip=int(
                    query_rewrite.get("min_query_chars_for_skip", 24)
                ),
            )

        settings = cls(
            llm=LLMSettings(
                provider=_require_str(llm, "provider", "llm"),
                model=_require_str(llm, "model", "llm"),
                temperature=_require_number(llm, "temperature", "llm"),
                max_tokens=_require_int(llm, "max_tokens", "llm"),
                api_key=llm.get("api_key"),
                api_version=llm.get("api_version"),
                azure_endpoint=llm.get("azure_endpoint"),
                deployment_name=llm.get("deployment_name"),
                base_url=llm.get("base_url"),
            ),
            embedding=EmbeddingSettings(
                provider=_require_str(embedding, "provider", "embedding"),
                model=_require_str(embedding, "model", "embedding"),
                dimensions=_require_int(embedding, "dimensions", "embedding"),
                api_key=embedding.get("api_key"),
                api_version=embedding.get("api_version"),
                azure_endpoint=embedding.get("azure_endpoint"),
                deployment_name=embedding.get("deployment_name"),
                base_url=embedding.get("base_url"),
            ),
            vector_store=VectorStoreSettings(
                provider=_require_str(vector_store, "provider", "vector_store"),
                persist_directory=_require_str(vector_store, "persist_directory", "vector_store"),
                collection_name=_require_str(vector_store, "collection_name", "vector_store"),
            ),
            retrieval=RetrievalSettings(
                dense_top_k=_require_int(retrieval, "dense_top_k", "retrieval"),
                sparse_top_k=_require_int(retrieval, "sparse_top_k", "retrieval"),
                fusion_top_k=_require_int(retrieval, "fusion_top_k", "retrieval"),
                rrf_k=_require_int(retrieval, "rrf_k", "retrieval"),
                filter_overfetch_multiplier=int(retrieval.get("filter_overfetch_multiplier", 4)),
                filter_overfetch_max=int(retrieval.get("filter_overfetch_max", 300)),
                filter_second_pass_multiplier=int(
                    retrieval.get("filter_second_pass_multiplier", 2)
                ),
                bm25_reload_policy=str(retrieval.get("bm25_reload_policy", "mtime")),
            ),
            rerank=RerankSettings(
                enabled=_require_bool(rerank, "enabled", "rerank"),
                provider=_require_str(rerank, "provider", "rerank"),
                model=_require_str(rerank, "model", "rerank"),
                top_k=_require_int(rerank, "top_k", "rerank"),
                score_blend=bool(rerank.get("score_blend", False)),
                retrieval_weight=float(rerank.get("retrieval_weight", 0.35)),
                rerank_weight=float(rerank.get("rerank_weight", 0.45)),
                metadata_weight=float(rerank.get("metadata_weight", 0.20)),
                timeout=float(rerank.get("timeout", 30.0)),
                fallback_on_error=bool(rerank.get("fallback_on_error", True)),
            ),
            evaluation=EvaluationSettings(
                enabled=_require_bool(evaluation, "enabled", "evaluation"),
                provider=_require_str(evaluation, "provider", "evaluation"),
                metrics=[str(item) for item in _require_list(evaluation, "metrics", "evaluation")],
            ),
            observability=ObservabilitySettings(
                log_level=_require_str(observability, "log_level", "observability"),
                trace_enabled=_require_bool(observability, "trace_enabled", "observability"),
                trace_file=_require_str(observability, "trace_file", "observability"),
                structured_logging=_require_bool(observability, "structured_logging", "observability"),
            ),
            ingestion=ingestion_settings,
            vision_llm=vision_llm_settings,
            hierarchical_retrieval=hierarchical_retrieval_settings,
            query_rewrite=query_rewrite_settings,
        )

        return settings


def validate_settings(settings: Settings) -> None:
    """Validate settings and raise SettingsError if invalid."""

    if not settings.llm.provider:
        raise SettingsError("Missing required field: llm.provider")
    if not settings.embedding.provider:
        raise SettingsError("Missing required field: embedding.provider")
    if not settings.vector_store.provider:
        raise SettingsError("Missing required field: vector_store.provider")
    if not settings.retrieval.rrf_k:
        raise SettingsError("Missing required field: retrieval.rrf_k")
    if not settings.rerank.provider:
        raise SettingsError("Missing required field: rerank.provider")
    if not settings.evaluation.provider:
        raise SettingsError("Missing required field: evaluation.provider")
    if not settings.observability.log_level:
        raise SettingsError("Missing required field: observability.log_level")


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from a YAML file and validate required fields.

    Args:
        path: Path to settings YAML.  Defaults to
            ``<repo>/config/settings.yaml`` (absolute, CWD-independent).
    """
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    if not settings_path.is_absolute():
        settings_path = resolve_path(settings_path)
    if not settings_path.exists():
        raise SettingsError(f"Settings file not found: {settings_path}")

    with settings_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    settings = Settings.from_dict(data or {})
    validate_settings(settings)
    return settings
