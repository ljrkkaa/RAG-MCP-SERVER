"""AISumerCamp E5-large metadata/rewrite/rerank evaluation workflow."""

from __future__ import annotations

import csv
import json
import re
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.core.settings import Settings, load_settings, resolve_path
from src.core.trace.trace_context import TraceContext
from src.observability.evaluation.aisumercamp_eval import (
    EvalSample,
    RetrievedChunk,
    build_train_manifest,
    compute_retrieval_metrics,
    load_env_file,
    load_train_samples,
    source_filename,
    validate_index_paths,
)

DEFAULT_TRAIN_PATH = Path("AISumerCamp_multiModal_RAG/datas/train.json")
DEFAULT_PDF_ROOT = Path("AISumerCamp_multiModal_RAG/datas/财报数据库")
DEFAULT_CONFIG_PATH = Path(
    "config/experiments/aisumercamp_e5large_metadata_rewrite_rerank.yaml"
)
DEFAULT_OUTPUT_DIR = Path("results/aisumercamp_e5large_metadata_rewrite_rerank_eval")
DEFAULT_COLLECTION = "aisumercamp_e5large_metadata_rewrite_rerank_v1"
DEFAULT_DOC_COLLECTION = "aisumercamp_docs_e5_meta_rewrite_rerank_v1"
DEFAULT_BM25_PATH = (
    Path("data/db/bm25")
    / DEFAULT_COLLECTION
    / f"{DEFAULT_COLLECTION}_bm25.json"
)
DEFAULT_EXTERNAL_E5L_DIR = Path("results/e5large")
DEFAULT_EXTERNAL_E5H_DIR = Path("results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    rewrite_enabled: bool
    hierarchy_enabled: bool
    rerank_enabled: bool


EXPERIMENTS = (
    ExperimentConfig("E5M-H0", rewrite_enabled=False, hierarchy_enabled=False, rerank_enabled=False),
    ExperimentConfig("E5M-H1", rewrite_enabled=False, hierarchy_enabled=True, rerank_enabled=False),
    ExperimentConfig("E5M-H2", rewrite_enabled=True, hierarchy_enabled=False, rerank_enabled=False),
    ExperimentConfig("E5M-H3", rewrite_enabled=False, hierarchy_enabled=True, rerank_enabled=True),
    ExperimentConfig("E5M-H4", rewrite_enabled=True, hierarchy_enabled=True, rerank_enabled=True),
)


def _rank_of(filename: str, sources: Sequence[str]) -> int | None:
    for index, source in enumerate(sources, start=1):
        if source == filename:
            return index
    return None


def _company_key(filename: str) -> str:
    base = Path(filename).name
    for sep in ("-", "－", "_"):
        if sep in base:
            return base.split(sep, 1)[0]
    return base[:4]


def _same_company_confusion(gold: str, sources: Sequence[str]) -> bool:
    company = _company_key(gold)
    return bool(company) and any(_company_key(src) == company and src != gold for src in sources)


def compute_delta_counts(
    baseline_by_sample: Mapping[str, Mapping[str, Any]],
    variant_by_sample: Mapping[str, Mapping[str, Any]],
) -> dict[str, int]:
    helped = 0
    hurt = 0
    for sample_id, variant in variant_by_sample.items():
        baseline_rank = baseline_by_sample.get(sample_id, {}).get("gold_rank")
        variant_rank = variant.get("gold_rank")
        baseline_hit = baseline_rank is not None
        variant_hit = variant_rank is not None
        if (not baseline_hit and variant_hit) or (
            baseline_hit and variant_hit and int(variant_rank) < int(baseline_rank)
        ):
            helped += 1
        elif (baseline_hit and not variant_hit) or (
            baseline_hit and variant_hit and int(variant_rank) > int(baseline_rank)
        ):
            hurt += 1
    return {"helped": helped, "hurt": hurt}


def classify_error_type(
    *,
    gold_indexed: bool,
    doc_hit_rank: int | None,
    candidate_hit_rank: int | None,
    final_hit_rank: int | None,
    fallback_global_chunk_search: bool,
    rewrite_hurt: bool,
    rerank_damaged: bool,
    metadata_missing: bool,
    same_company_confusion: bool,
    context_precision: float,
) -> str:
    if not gold_indexed:
        return "gold_not_indexed"
    if final_hit_rank is not None:
        return ""
    if doc_hit_rank is None and candidate_hit_rank is not None:
        return "doc_stage_miss"
    if candidate_hit_rank is None:
        return "candidate_miss"
    if rewrite_hurt:
        return "rewrite_regression"
    if rerank_damaged:
        return "rerank_damage"
    if same_company_confusion:
        return "same_company_confusion"
    if fallback_global_chunk_search:
        return "fallback_only_hit"
    if metadata_missing:
        return "metadata_missing"
    if context_precision < 0.2:
        return "context_noise"
    return "same_topic_confusion"


def _compute_doc_stage_recall(
    samples: Sequence[EvalSample],
    doc_retrieved_by_sample: Mapping[str, Sequence[RetrievedChunk]] | None,
) -> float:
    if not samples or not doc_retrieved_by_sample:
        return 0.0
    hit_count = 0.0
    for sample in samples:
        hits = list(doc_retrieved_by_sample.get(sample.sample_id, []))[:10]
        if _rank_of(sample.filename, [chunk.source_filename for chunk in hits]) is not None:
            hit_count += 1.0
    return hit_count / len(samples)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lower = int(k)
    upper = min(len(ordered) - 1, lower + 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - k) + ordered[upper] * (k - lower)


def build_summary_row(
    *,
    experiment: str,
    samples: Sequence[EvalSample],
    retrieved_by_sample: Mapping[str, Sequence[RetrievedChunk]],
    prediction_rows: Sequence[Mapping[str, Any]],
    doc_retrieved_by_sample: Mapping[str, Sequence[RetrievedChunk]] | None = None,
) -> dict[str, Any]:
    metrics = compute_retrieval_metrics(samples, retrieved_by_sample)
    latencies = [dict(row.get("latency_ms") or {}) for row in prediction_rows]
    rewrite_values = [float(item.get("rewrite", 0.0)) for item in latencies]
    doc_values = [float(item.get("doc_stage", 0.0)) for item in latencies]
    retrieval_values = [float(item.get("retrieval", 0.0)) for item in latencies]
    rerank_values = [float(item.get("rerank", 0.0)) for item in latencies]
    total_values = [float(item.get("total", 0.0)) for item in latencies]
    sample_count = len(samples)
    row = {
        "experiment": experiment,
        "sample_count": sample_count,
        **{key: round(value, 6) for key, value in metrics.items()},
        "doc_stage_recall@10": round(
            _compute_doc_stage_recall(samples, doc_retrieved_by_sample),
            6,
        ),
        "candidate_recall@30": round(
            sum(1 for row in prediction_rows if row.get("candidate_hit_rank") is not None)
            / max(1, sample_count),
            6,
        ),
        "rewrite_trigger_rate": round(
            sum(1 for row in prediction_rows if row.get("rewrite_applied")) / max(1, sample_count),
            6,
        ),
        "rewrite_helped_count": sum(1 for row in prediction_rows if row.get("rewrite_helped")),
        "rewrite_hurt_count": sum(1 for row in prediction_rows if row.get("rewrite_hurt")),
        "rerank_rescued@10": sum(1 for row in prediction_rows if row.get("rerank_rescued")),
        "rerank_damaged@10": sum(1 for row in prediction_rows if row.get("rerank_damaged")),
        "global_fallback_count": sum(
            1 for row in prediction_rows if row.get("fallback_global_chunk_search")
        ),
        "same_company_confusion_count": sum(
            1 for row in prediction_rows if row.get("same_company_confusion")
        ),
        "metadata_filter_applied_count": sum(
            1 for row in prediction_rows if row.get("metadata_filters_applied")
        ),
        "rewrite_p50_latency_ms": round(statistics.median(rewrite_values) if rewrite_values else 0.0, 3),
        "rewrite_p95_latency_ms": round(_percentile(rewrite_values, 95), 3),
        "doc_stage_p50_latency_ms": round(statistics.median(doc_values) if doc_values else 0.0, 3),
        "retrieval_p50_latency_ms": round(
            statistics.median(retrieval_values) if retrieval_values else 0.0,
            3,
        ),
        "rerank_p50_latency_ms": round(statistics.median(rerank_values) if rerank_values else 0.0, 3),
        "total_p50_latency_ms": round(statistics.median(total_values) if total_values else 0.0, 3),
        "total_p95_latency_ms": round(_percentile(total_values, 95), 3),
        "total_max_latency_ms": round(max(total_values) if total_values else 0.0, 3),
        "samples_per_second": round(
            sample_count / max(0.001, sum(total_values) / 1000.0),
            6,
        ),
    }
    return row


def build_blocked_summary_row(
    *,
    experiment: str,
    sample_count: int,
    blocked_reason: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "experiment": experiment,
        "status": "blocked_policy",
        "sample_count": sample_count,
        "blocked_reason": blocked_reason,
    }
    metric_fields = (
        "filename_recall@1",
        "filename_recall@3",
        "filename_recall@5",
        "filename_recall@10",
        "mrr@10",
        "ndcg@10",
        "context_precision@10",
        "context_recall@10",
        "doc_stage_recall@10",
        "candidate_recall@30",
        "rewrite_trigger_rate",
        "rewrite_helped_count",
        "rewrite_hurt_count",
        "rerank_rescued@10",
        "rerank_damaged@10",
        "global_fallback_count",
        "same_company_confusion_count",
        "metadata_filter_applied_count",
        "rewrite_p50_latency_ms",
        "rewrite_p95_latency_ms",
        "doc_stage_p50_latency_ms",
        "retrieval_p50_latency_ms",
        "rerank_p50_latency_ms",
        "total_p50_latency_ms",
        "total_p95_latency_ms",
        "total_max_latency_ms",
        "samples_per_second",
    )
    for field in metric_fields:
        row[field] = "N/A"
    return row


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _is_local_base_url(url: str | None) -> bool:
    if not url:
        return True
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    return hostname in {"", "localhost", "127.0.0.1", "::1"}


def _rewrite_policy_block_reason(settings: Settings, experiment: ExperimentConfig) -> str | None:
    if not experiment.rewrite_enabled or settings.query_rewrite is None:
        return None
    base_url = settings.query_rewrite.base_url or ""
    if _is_local_base_url(base_url):
        return None
    provider = settings.query_rewrite.provider
    model = settings.query_rewrite.model
    return (
        "Configured query rewrite would send workspace queries/prompts to a non-local service "
        f"(provider={provider}, model={model}, base_url={base_url}) and execution is policy-blocked."
    )


def _blocked_prediction_rows(
    samples: Sequence[EvalSample],
    experiment: ExperimentConfig,
    blocked_reason: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        rows.append(
            {
                "experiment": experiment.name,
                "sample_id": sample.sample_id,
                "filename": sample.filename,
                "page": sample.page,
                "question": sample.question,
                "status": "blocked_policy",
                "blocked_reason": blocked_reason,
            }
        )
    return rows


def _extract_e5large_same_company_count(report_text: str) -> int | None:
    match = re.search(r"\|\s*Hybrid\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)\s*\|", report_text)
    return int(match.group(1)) if match else None


def _extract_aggregate_same_company_count(report_text: str) -> int | None:
    match = re.search(r"\|\s*same_company_confusion\s*\|\s*(\d+)\s*\|", report_text)
    return int(match.group(1)) if match else None


def load_external_controls() -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []

    e5large_metrics = DEFAULT_EXTERNAL_E5L_DIR / "retrieval_metrics.csv"
    e5large_report = DEFAULT_EXTERNAL_E5L_DIR / "report.md"
    if e5large_metrics.exists():
        with e5large_metrics.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("experiment") != "A06B-Q1":
                    continue
                same_company = None
                if e5large_report.exists():
                    same_company = _extract_e5large_same_company_count(
                        e5large_report.read_text(encoding="utf-8")
                    )
                controls.append(
                    {
                        "control_group": "E5L-H0",
                        "source_dir": str(DEFAULT_EXTERNAL_E5L_DIR),
                        "source_file": "retrieval_metrics.csv",
                        "source_experiment": "A06B-Q1",
                        "status": "reference_external",
                        "sample_count": row.get("sample_count") or "N/A",
                        "filename_recall@10": row.get("filename_recall@10"),
                        "mrr@10": row.get("mrr@10"),
                        "ndcg@10": row.get("ndcg@10"),
                        "context_precision@10": row.get("context_precision@10"),
                        "same_company_confusion_count": (
                            same_company if same_company is not None else "N/A"
                        ),
                        "notes": (
                            "Spec 8.2 names this control E5L-H0; the source artifact uses A06B-Q1 "
                            "for the E5-large hybrid baseline."
                        ),
                    }
                )
                break

    e5h_metrics = DEFAULT_EXTERNAL_E5H_DIR / "rerank_metrics.csv"
    e5h_report = DEFAULT_EXTERNAL_E5H_DIR / "report.md"
    if e5h_metrics.exists():
        with e5h_metrics.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("experiment") != "E5L-R1":
                    continue
                aggregate_same_company = None
                if e5h_report.exists():
                    aggregate_same_company = _extract_aggregate_same_company_count(
                        e5h_report.read_text(encoding="utf-8")
                    )
                notes = (
                    "Spec 8.2 names this control E5H-R1; the source artifact uses E5L-R1 "
                    "in the prior two-collection rerank results."
                )
                controls.append(
                    {
                        "control_group": "E5H-R1",
                        "source_dir": str(DEFAULT_EXTERNAL_E5H_DIR),
                        "source_file": "rerank_metrics.csv",
                        "source_experiment": "E5L-R1",
                        "status": "reference_external",
                        "sample_count": row.get("sample_count") or "N/A",
                        "filename_recall@10": row.get("filename_recall@10"),
                        "mrr@10": row.get("mrr@10"),
                        "ndcg@10": row.get("ndcg@10"),
                        "context_precision@10": row.get("context_precision@10"),
                        "same_company_confusion_count": "N/A",
                        "notes": (
                            notes
                            + " The old rerank report only exposes aggregate same_company_confusion="
                            + (str(aggregate_same_company) if aggregate_same_company is not None else "N/A")
                            + ", not a per-experiment scalar for E5L-R1."
                        ),
                    }
                )
                break

    return controls


def _candidate_filter_values(doc_results: Sequence[RetrievedChunk]) -> tuple[str | None, list[str]]:
    for key in ("doc_hash", "doc_id"):
        ids: list[str] = []
        for result in doc_results:
            value = result.metadata.get(key)
            if key == "doc_id" and not value:
                value = result.chunk_id
            if value and str(value) not in ids:
                ids.append(str(value))
        if ids:
            return key, ids
    return None, []


def _top_chunks_payload(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for chunk in chunks[:10]:
        payload.append(
            {
                "chunk_id": chunk.chunk_id,
                "score": round(float(chunk.score), 6),
                "source_filename": chunk.source_filename,
                "metadata": dict(chunk.metadata),
                "text_preview": chunk.text[:300],
            }
        )
    return payload


def _override_settings_for_experiment(settings: Settings, config: ExperimentConfig) -> Settings:
    query_rewrite = settings.query_rewrite
    if query_rewrite is not None:
        query_rewrite = replace(query_rewrite, enabled=config.rewrite_enabled)

    llm_settings = settings.llm
    if config.rewrite_enabled and settings.query_rewrite is not None:
        llm_settings = replace(
            settings.llm,
            provider=settings.query_rewrite.provider,
            model=settings.query_rewrite.model,
            temperature=settings.query_rewrite.temperature,
            max_tokens=settings.query_rewrite.max_tokens,
            base_url=settings.query_rewrite.base_url or settings.llm.base_url,
            api_key=None,
            api_version=None,
            azure_endpoint=None,
            deployment_name=None,
        )

    hierarchical = settings.hierarchical_retrieval
    if hierarchical is not None:
        hierarchical = replace(hierarchical, enabled=config.hierarchy_enabled)

    rerank = replace(settings.rerank, enabled=config.rerank_enabled)
    return replace(
        settings,
        llm=llm_settings,
        query_rewrite=query_rewrite,
        hierarchical_retrieval=hierarchical,
        rerank=rerank,
    )


def _create_doc_retriever(settings: Settings, collection_name: str) -> Any:
    from src.core.query_engine.dense_retriever import create_dense_retriever
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    vector_store = VectorStoreFactory.create(
        settings,
        collection_name=collection_name,
        persist_directory=str(resolve_path(settings.vector_store.persist_directory)),
    )
    embedding_client = EmbeddingFactory.create(settings)
    return create_dense_retriever(settings=settings, embedding_client=embedding_client, vector_store=vector_store)


def _create_hybrid_search(
    settings: Settings,
    collection_name: str,
    bm25_path: str | Path,
) -> Any:
    from src.core.query_engine.dense_retriever import create_dense_retriever
    from src.core.query_engine.fusion import RRFFusion
    from src.core.query_engine.hybrid_search import create_hybrid_search
    from src.core.query_engine.sparse_retriever import create_sparse_retriever
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    vector_store = VectorStoreFactory.create(
        settings,
        collection_name=collection_name,
        persist_directory=str(resolve_path(settings.vector_store.persist_directory)),
    )
    embedding_client = EmbeddingFactory.create(settings)
    dense_retriever = create_dense_retriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )
    sparse_retriever = create_sparse_retriever(
        settings=settings,
        bm25_indexer=BM25Indexer(index_dir=str(Path(bm25_path).parent)),
        vector_store=vector_store,
    )
    sparse_retriever.default_collection = collection_name
    return create_hybrid_search(
        settings=settings,
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=RRFFusion(k=settings.retrieval.rrf_k),
    )


def _create_reranker(settings: Settings) -> Any:
    from src.core.query_engine.reranker import CoreReranker

    return CoreReranker(settings)


def _stage_elapsed(trace: TraceContext, stage_name: str) -> float:
    try:
        return round(trace.elapsed_ms(stage_name), 3)
    except KeyError:
        return 0.0


def _doc_collection_validation(
    settings: Settings,
    collection_name: str,
    samples: Sequence[EvalSample],
) -> dict[str, Any]:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    client = chromadb.PersistentClient(
        path=str(resolve_path(settings.vector_store.persist_directory)),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
    )
    collection = client.get_collection(collection_name)
    payload = collection.get(include=["metadatas"])
    metadatas = payload.get("metadatas") or []
    indexed_filenames = sorted(
        {
            source_filename(metadata)
            for metadata in metadatas
            if isinstance(metadata, dict) and source_filename(metadata)
        }
    )
    missing = sorted({sample.filename for sample in samples} - set(indexed_filenames))
    profile_versions = sorted(
        {
            str(metadata.get("profile_version"))
            for metadata in metadatas
            if isinstance(metadata, dict) and metadata.get("profile_version") is not None
        }
    )
    return {
        "status": "valid" if not missing else "invalid_doc_profile",
        "doc_profile_count": collection.count(),
        "doc_profile_indexed_pdf_count": len(indexed_filenames),
        "missing_doc_profile_filenames": missing,
        "profile_versions": profile_versions,
    }


class AISumerCampE5MetadataRewriteRerankEvaluator:
    def __init__(
        self,
        *,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        train_path: str | Path = DEFAULT_TRAIN_PATH,
        pdf_root: str | Path = DEFAULT_PDF_ROOT,
        output_dir: str | Path = DEFAULT_OUTPUT_DIR,
        collection: str = DEFAULT_COLLECTION,
        doc_collection: str = DEFAULT_DOC_COLLECTION,
        bm25_path: str | Path = DEFAULT_BM25_PATH,
    ) -> None:
        self.config_path = resolve_path(config_path)
        self.train_path = resolve_path(train_path)
        self.pdf_root = resolve_path(pdf_root)
        self.output_dir = resolve_path(output_dir)
        self.collection = collection
        self.doc_collection = doc_collection
        self.bm25_path = resolve_path(bm25_path)
        self.settings = load_settings(self.config_path)

    def run(self) -> dict[str, Any]:
        load_env_file(resolve_path(".env"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "per_query_predictions").mkdir(exist_ok=True)
        (self.output_dir / "configs").mkdir(exist_ok=True)
        if self.config_path.exists():
            (self.output_dir / "configs" / self.config_path.name).write_text(
                self.config_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )

        samples = load_train_samples(self.train_path)
        base_validation = validate_index_paths(
            self.settings.vector_store.persist_directory,
            self.collection,
            self.bm25_path,
            samples,
            expected_dimension=self.settings.embedding.dimensions,
        )
        doc_validation = _doc_collection_validation(self.settings, self.doc_collection, samples)
        validation = {
            **base_validation,
            "doc_collection": self.doc_collection,
            "doc_profile": doc_validation,
        }
        if validation.get("status") == "valid" and doc_validation.get("status") != "valid":
            validation["status"] = doc_validation["status"]
        _write_json(self.output_dir / "index_validation.json", validation)

        manifest = build_train_manifest(
            samples=samples,
            pdf_root=self.pdf_root,
            indexed_filenames=base_validation.get("indexed_filenames", []),
        )
        _write_json(self.output_dir / "train_manifest.json", manifest)
        _write_jsonl(self.output_dir / "manifest.jsonl", manifest)

        if validation.get("status") != "valid":
            self._write_report([], validation, {}, {})
            return {"status": validation.get("status"), "output_dir": str(self.output_dir)}

        experiment_outputs: dict[str, dict[str, Any]] = {}
        blocked_experiments: list[str] = []
        blocked_reasons: dict[str, str] = {}
        for experiment in EXPERIMENTS:
            experiment_outputs[experiment.name] = self._run_experiment(samples, experiment)

        self._annotate_pairwise_deltas(experiment_outputs)

        summary_rows: list[dict[str, Any]] = []
        all_badcases: list[dict[str, Any]] = []
        doc_stage_failures: list[dict[str, Any]] = []
        rewrite_diag: list[dict[str, Any]] = []
        rerank_diag: list[dict[str, Any]] = []

        for experiment in EXPERIMENTS:
            output = experiment_outputs[experiment.name]
            if output.get("status") == "blocked_policy":
                blocked_experiments.append(experiment.name)
                blocked_reasons[experiment.name] = str(output.get("blocked_reason", "blocked"))
                prediction_rows = output["predictions"]
                summary_rows.append(
                    build_blocked_summary_row(
                        experiment=experiment.name,
                        sample_count=len(samples),
                        blocked_reason=blocked_reasons[experiment.name],
                    )
                )
                _write_jsonl(
                    self.output_dir / "per_query_predictions" / f"{experiment.name}.jsonl",
                    prediction_rows,
                )
                continue
            prediction_rows = output["predictions"]
            row = build_summary_row(
                experiment=experiment.name,
                samples=samples,
                retrieved_by_sample=output["final_by_sample"],
                prediction_rows=prediction_rows,
                doc_retrieved_by_sample=output["doc_by_sample"],
            )
            row["status"] = "completed"
            summary_rows.append(row)
            _write_jsonl(
                self.output_dir / "per_query_predictions" / f"{experiment.name}.jsonl",
                prediction_rows,
            )
            for prediction in prediction_rows:
                error_type = prediction.get("error_type", "")
                if error_type:
                    all_badcases.append(prediction)
                if error_type == "doc_stage_miss":
                    doc_stage_failures.append(prediction)
                if prediction.get("rewrite_applied"):
                    rewrite_diag.append(prediction)
                if experiment.rerank_enabled:
                    rerank_diag.append(prediction)

        _write_csv(self.output_dir / "experiment_summary.csv", summary_rows)
        external_controls = load_external_controls()
        _write_csv(self.output_dir / "external_controls.csv", external_controls)
        _write_jsonl(self.output_dir / "badcases.jsonl", all_badcases)
        _write_jsonl(self.output_dir / "doc_stage_failures.jsonl", doc_stage_failures)
        _write_jsonl(self.output_dir / "rewrite_diagnostics.jsonl", rewrite_diag)
        _write_jsonl(self.output_dir / "rerank_diagnostics.jsonl", rerank_diag)
        blocked_payload = {
            "status": "blocked" if blocked_experiments else "not_blocked",
            "blocked_experiments": blocked_experiments,
            "reason": next(iter(blocked_reasons.values()), ""),
            "blocked_reasons": blocked_reasons,
            "completed_experiments": [
                row["experiment"] for row in summary_rows if row.get("status") == "completed"
            ],
        }
        _write_json(self.output_dir / "blocked_reason.json", blocked_payload)
        self._write_report(
            summary_rows,
            validation,
            experiment_outputs,
            {
                "badcases": all_badcases,
                "doc_stage_failures": doc_stage_failures,
                "blocked_experiments": blocked_experiments,
                "blocked_reasons": blocked_reasons,
                "external_controls": external_controls,
            },
        )
        status = "completed" if not blocked_experiments else "blocked_policy"
        return {"status": status, "output_dir": str(self.output_dir)}

    def _run_experiment(
        self,
        samples: Sequence[EvalSample],
        experiment: ExperimentConfig,
    ) -> dict[str, Any]:
        blocked_reason = _rewrite_policy_block_reason(self.settings, experiment)
        if blocked_reason is not None:
            return {
                "status": "blocked_policy",
                "blocked_reason": blocked_reason,
                "predictions": _blocked_prediction_rows(samples, experiment, blocked_reason),
                "final_by_sample": {},
                "doc_by_sample": {},
            }

        settings = _override_settings_for_experiment(self.settings, experiment)
        hybrid = _create_hybrid_search(settings, self.collection, self.bm25_path)
        doc_retriever = (
            _create_doc_retriever(settings, self.doc_collection)
            if experiment.hierarchy_enabled
            else None
        )
        reranker = _create_reranker(settings) if experiment.rerank_enabled else None

        predictions: list[dict[str, Any]] = []
        final_by_sample: dict[str, list[RetrievedChunk]] = {}
        doc_by_sample: dict[str, list[RetrievedChunk]] = {}

        for sample in samples:
            trace = TraceContext(trace_type="query")
            doc_hits: list[RetrievedChunk] = []
            doc_stage_elapsed = 0.0
            fallback_global = False
            hybrid_filters: dict[str, Any] | None = None
            if doc_retriever is not None:
                doc_started = time.perf_counter()
                doc_results = doc_retriever.retrieve(sample.question, top_k=10)
                doc_stage_elapsed = (time.perf_counter() - doc_started) * 1000.0
                doc_hits = [RetrievedChunk.from_result(item) for item in doc_results]
                doc_by_sample[sample.sample_id] = doc_hits
                filter_key, candidate_doc_ids = _candidate_filter_values(doc_hits)
                if filter_key and candidate_doc_ids:
                    hybrid_filters = {filter_key: {"$in": candidate_doc_ids}}
                else:
                    fallback_global = True

            retrieval_started = time.perf_counter()
            detail = hybrid.search(
                sample.question,
                top_k=30,
                filters=hybrid_filters,
                trace=trace,
                return_details=True,
            )
            hybrid_elapsed = (time.perf_counter() - retrieval_started) * 1000.0
            candidates = [RetrievedChunk.from_result(item) for item in detail.results]
            candidate_sources = [chunk.source_filename for chunk in candidates]
            candidate_hit_rank = _rank_of(sample.filename, candidate_sources)

            rerank_elapsed = 0.0
            rerank_fallback = False
            if reranker is not None:
                rerank_started = time.perf_counter()
                rerank_result = reranker.rerank(
                    sample.question,
                    list(detail.results),
                    top_k=10,
                    trace=trace,
                )
                rerank_elapsed = (time.perf_counter() - rerank_started) * 1000.0
                final_hits = [RetrievedChunk.from_result(item) for item in rerank_result.results[:10]]
                rerank_fallback = bool(rerank_result.used_fallback)
            else:
                final_hits = candidates[:10]

            trace.finish()
            final_by_sample[sample.sample_id] = final_hits
            final_sources = [chunk.source_filename for chunk in final_hits]
            final_hit_rank = _rank_of(sample.filename, final_sources)
            doc_hit_rank = _rank_of(sample.filename, [chunk.source_filename for chunk in doc_hits])

            rewrite_latency_ms = _stage_elapsed(trace, "query_processing")
            retrieval_latency_ms = max(0.0, round(hybrid_elapsed - rewrite_latency_ms, 3))
            total_latency_ms = round(doc_stage_elapsed + hybrid_elapsed + rerank_elapsed, 3)
            processed_query = getattr(detail, "processed_query", None)
            rewrite_filters = (
                dict(processed_query.rewrite_metadata_filters)
                if processed_query is not None and getattr(processed_query, "rewrite_metadata_filters", None)
                else {}
            )
            prediction = {
                "experiment": experiment.name,
                "sample_id": sample.sample_id,
                "filename": sample.filename,
                "page": sample.page,
                "question": sample.question,
                "doc_candidates_top10": [chunk.source_filename for chunk in doc_hits[:10]],
                "doc_candidate_ids_top10": [chunk.chunk_id for chunk in doc_hits[:10]],
                "doc_hit_rank": doc_hit_rank,
                "candidate_sources_top30": candidate_sources,
                "candidate_chunk_ids_top30": [chunk.chunk_id for chunk in candidates],
                "candidate_hit_rank": candidate_hit_rank,
                "final_sources_top10": final_sources,
                "final_chunk_ids_top10": [chunk.chunk_id for chunk in final_hits],
                "gold_rank": final_hit_rank,
                "fallback_global_chunk_search": fallback_global,
                "rewrite_applied": bool(
                    processed_query is not None and getattr(processed_query, "rewrite_applied", False)
                ),
                "rewrite_reason": (
                    getattr(processed_query, "rewrite_reason", "")
                    if processed_query is not None
                    else ""
                ),
                "rewrite_dense_query": (
                    getattr(processed_query, "dense_query", sample.question)
                    if processed_query is not None
                    else sample.question
                ),
                "rewrite_sparse_query": (
                    getattr(processed_query, "sparse_query", sample.question)
                    if processed_query is not None
                    else sample.question
                ),
                "rewrite_metadata_filters": rewrite_filters,
                "metadata_filters_applied": bool(rewrite_filters),
                "same_company_confusion": final_hit_rank is None
                and _same_company_confusion(sample.filename, final_sources),
                "metadata_missing": any(
                    not chunk.metadata.get("source_path") for chunk in final_hits
                ),
                "rewrite_helped": False,
                "rewrite_hurt": False,
                "rerank_rescued": False,
                "rerank_damaged": False,
                "rerank_fallback": rerank_fallback,
                "latency_ms": {
                    "rewrite": round(rewrite_latency_ms, 3),
                    "doc_stage": round(doc_stage_elapsed, 3),
                    "retrieval": round(retrieval_latency_ms, 3),
                    "rerank": round(rerank_elapsed, 3),
                    "total": total_latency_ms,
                },
                "top_chunks": _top_chunks_payload(final_hits),
            }
            predictions.append(prediction)

        return {
            "status": "completed",
            "predictions": predictions,
            "final_by_sample": final_by_sample,
            "doc_by_sample": doc_by_sample,
        }

    def _annotate_pairwise_deltas(self, outputs: Mapping[str, Mapping[str, Any]]) -> None:
        pair_specs = [
            ("E5M-H0", "E5M-H2", "rewrite"),
            ("E5M-H3", "E5M-H4", "rewrite"),
            ("E5M-H1", "E5M-H3", "rerank"),
            ("E5M-H2", "E5M-H4", "rerank"),
        ]
        for base_name, variant_name, kind in pair_specs:
            if base_name not in outputs or variant_name not in outputs:
                continue
            base_rows = {
                row["sample_id"]: row for row in outputs[base_name]["predictions"]
            }
            variant_rows = {
                row["sample_id"]: row for row in outputs[variant_name]["predictions"]
            }
            for sample_id, variant in variant_rows.items():
                base = base_rows.get(sample_id, {})
                base_rank = base.get("gold_rank")
                variant_rank = variant.get("gold_rank")
                base_hit = base_rank is not None
                variant_hit = variant_rank is not None
                helped = (not base_hit and variant_hit) or (
                    base_hit and variant_hit and int(variant_rank) < int(base_rank)
                )
                hurt = (base_hit and not variant_hit) or (
                    base_hit and variant_hit and int(variant_rank) > int(base_rank)
                )
                if kind == "rewrite":
                    variant["rewrite_helped"] = helped
                    variant["rewrite_hurt"] = hurt
                else:
                    variant["rerank_rescued"] = not base_hit and variant_hit
                    variant["rerank_damaged"] = base_hit and not variant_hit

            for row in outputs[variant_name]["predictions"]:
                top10 = list(row.get("final_sources_top10") or [])
                correct = sum(1 for source in top10 if source == row["filename"])
                context_precision = correct / max(1, len(top10))
                row["error_type"] = classify_error_type(
                    gold_indexed=True,
                    doc_hit_rank=row.get("doc_hit_rank"),
                    candidate_hit_rank=row.get("candidate_hit_rank"),
                    final_hit_rank=row.get("gold_rank"),
                    fallback_global_chunk_search=bool(row.get("fallback_global_chunk_search")),
                    rewrite_hurt=bool(row.get("rewrite_hurt")),
                    rerank_damaged=bool(row.get("rerank_damaged")),
                    metadata_missing=bool(row.get("metadata_missing")),
                    same_company_confusion=bool(row.get("same_company_confusion")),
                    context_precision=context_precision,
                )

        for base_name in ("E5M-H0", "E5M-H1", "E5M-H2", "E5M-H3", "E5M-H4"):
            if base_name not in outputs:
                continue
            for row in outputs[base_name]["predictions"]:
                top10 = list(row.get("final_sources_top10") or [])
                correct = sum(1 for source in top10 if source == row["filename"])
                context_precision = correct / max(1, len(top10))
                row["error_type"] = classify_error_type(
                    gold_indexed=True,
                    doc_hit_rank=row.get("doc_hit_rank"),
                    candidate_hit_rank=row.get("candidate_hit_rank"),
                    final_hit_rank=row.get("gold_rank"),
                    fallback_global_chunk_search=bool(row.get("fallback_global_chunk_search")),
                    rewrite_hurt=False,
                    rerank_damaged=False,
                    metadata_missing=bool(row.get("metadata_missing")),
                    same_company_confusion=bool(row.get("same_company_confusion")),
                    context_precision=context_precision,
                )

    def _write_report(
        self,
        summary_rows: Sequence[Mapping[str, Any]],
        validation: Mapping[str, Any],
        outputs: Mapping[str, Mapping[str, Any]],
        diagnostics: Mapping[str, Any],
    ) -> None:
        by_exp = {row["experiment"]: row for row in summary_rows}
        completed_rows = [row for row in summary_rows if row.get("status") == "completed"]
        best = max(
            completed_rows,
            key=lambda row: (float(row.get("filename_recall@10", 0.0)), float(row.get("mrr@10", 0.0))),
            default={},
        )
        baseline = by_exp.get("E5M-H0", {})
        full_chain = by_exp.get("E5M-H4", {})
        gain_hierarchy = _delta(
            _metric(by_exp.get("E5M-H1"), "filename_recall@10"),
            _metric(baseline, "filename_recall@10"),
        )
        gain_rewrite = _delta(
            _metric(by_exp.get("E5M-H2"), "filename_recall@10"),
            _metric(baseline, "filename_recall@10"),
        )
        gain_rerank = _delta(
            _metric(by_exp.get("E5M-H3"), "filename_recall@10"),
            _metric(by_exp.get("E5M-H1"), "filename_recall@10"),
        )
        executed = ", ".join(row["experiment"] for row in completed_rows) or "N/A"
        blocked_experiments = list(diagnostics.get("blocked_experiments", []))
        blocked_reasons = dict(diagnostics.get("blocked_reasons", {}))
        blocked_text = ", ".join(blocked_experiments) or "None"
        full_chain_better = (
            _metric(full_chain, "filename_recall@10") is not None
            and _metric(full_chain, "mrr@10") is not None
            and _metric(baseline, "filename_recall@10") is not None
            and _metric(baseline, "mrr@10") is not None
            and _metric(full_chain, "filename_recall@10") >= _metric(baseline, "filename_recall@10")
            and _metric(full_chain, "mrr@10") >= _metric(baseline, "mrr@10")
        )
        external_controls = list(diagnostics.get("external_controls", []))
        external_table_rows = [
            [
                row.get("control_group"),
                f"{row.get('source_file')}:{row.get('source_experiment')}",
                row.get("filename_recall@10"),
                row.get("mrr@10"),
                row.get("ndcg@10"),
                row.get("context_precision@10"),
                row.get("same_company_confusion_count"),
            ]
            for row in external_controls
        ]

        baseline_external = next(
            (row for row in external_controls if row.get("control_group") == "E5L-H0"),
            None,
        )
        rerank_external = next(
            (row for row in external_controls if row.get("control_group") == "E5H-R1"),
            None,
        )
        baseline_same_company_delta = "N/A"
        if (
            baseline_external is not None
            and baseline_external.get("same_company_confusion_count") not in (None, "", "N/A")
            and baseline.get("same_company_confusion_count") not in (None, "", "N/A")
        ):
            baseline_same_company_delta = str(
                int(baseline["same_company_confusion_count"])
                - int(baseline_external["same_company_confusion_count"])
            )
        lines = [
            "# AISumerCamp E5 Metadata Rewrite Rerank Report",
            "",
            f"- evaluation_date: `{datetime.now().date().isoformat()}`",
            f"- index_status: `{validation.get('status')}`",
            f"- chunk_collection: `{self.collection}`",
            f"- doc_collection: `{self.doc_collection}`",
            f"- sample_count: `{len(load_train_samples(self.train_path))}`",
            f"- executed_experiments: `{executed}`",
            f"- blocked_experiments: `{blocked_text}`",
            "",
            "## Summary",
            "",
            f"- Best experiment: `{best.get('experiment', 'N/A')}` with Recall@10={best.get('filename_recall@10', 'N/A')} and MRR@10={best.get('mrr@10', 'N/A')}.",
            f"- `E5M-H1` vs `E5M-H0`: hierarchy causes Recall@10 `{gain_hierarchy}` and MRR `{_delta(_metric(by_exp.get('E5M-H1'), 'mrr@10'), _metric(baseline, 'mrr@10'))}`.",
            f"- `E5M-H3` vs `E5M-H1`: rerank causes Recall@10 `{gain_rerank}` and MRR `{_delta(_metric(by_exp.get('E5M-H3'), 'mrr@10'), _metric(by_exp.get('E5M-H1'), 'mrr@10'))}`.",
            f"- `same_company_confusion_count`: `E5M-H0={_count(by_exp.get('E5M-H0'), 'same_company_confusion_count')}`, `E5M-H1={_count(by_exp.get('E5M-H1'), 'same_company_confusion_count')}`, `E5M-H3={_count(by_exp.get('E5M-H3'), 'same_company_confusion_count')}`.",
            (
                f"- Rewrite groups were not executed: `{blocked_text}`. "
                f"Reason: `{next(iter(blocked_reasons.values()), 'N/A')}`."
                if blocked_experiments
                else "- All groups executed."
            ),
            "",
            "## Experiment Summary",
            "",
            _markdown_table(
                [
                    "Exp",
                    "Status",
                    "R@1",
                    "R@3",
                    "R@5",
                    "R@10",
                    "MRR@10",
                    "nDCG@10",
                    "CtxPrec@10",
                    "DocR@10",
                    "CandR@30",
                    "RewriteRate",
                    "RewriteHelp",
                    "RewriteHurt",
                    "RerankRescue",
                    "RerankDamage",
                    "Fallback",
                    "SameCompany",
                    "TotalP95(ms)",
                ],
                [
                    [
                        row.get("experiment"),
                        row.get("status"),
                        row.get("filename_recall@1"),
                        row.get("filename_recall@3"),
                        row.get("filename_recall@5"),
                        row.get("filename_recall@10"),
                        row.get("mrr@10"),
                        row.get("ndcg@10"),
                        row.get("context_precision@10"),
                        row.get("doc_stage_recall@10"),
                        row.get("candidate_recall@30"),
                        row.get("rewrite_trigger_rate"),
                        row.get("rewrite_helped_count"),
                        row.get("rewrite_hurt_count"),
                        row.get("rerank_rescued@10"),
                        row.get("rerank_damaged@10"),
                        row.get("global_fallback_count"),
                        row.get("same_company_confusion_count"),
                        row.get("total_p95_latency_ms"),
                    ]
                    for row in summary_rows
                ],
            ),
            "",
            "## External Controls",
            "",
            (
                _markdown_table(
                    [
                        "Control",
                        "Source row",
                        "R@10",
                        "MRR@10",
                        "nDCG@10",
                        "CtxPrec@10",
                        "SameCompany",
                    ],
                    external_table_rows,
                )
                if external_table_rows
                else "No external controls available."
            ),
            "",
            "## Required Answers",
            "",
            (
                "1. 是否优于旧 E5-large baseline："
                f" `E5M-H0` 相对外部对照 `E5L-H0` 的 Recall@10 差值为 "
                f"`{_delta(_metric(baseline, 'filename_recall@10'), _metric(baseline_external, 'filename_recall@10'))}`，"
                f" MRR 差值为 `{_delta(_metric(baseline, 'mrr@10'), _metric(baseline_external, 'mrr@10'))}`，"
                f" same_company_confusion 差值为 `{baseline_same_company_delta}`。"
                if baseline_external is not None
                else "1. 是否优于旧 E5-large baseline：缺少外部对照源，当前无法判定。"
            ),
            f"2. 主要收益来源：hierarchy ΔR@10={gain_hierarchy}，rewrite ΔR@10={gain_rewrite}，rerank ΔR@10={gain_rerank}；仅对已执行组做有效比较。",
            f"3. 最大退化点：badcases={len(diagnostics.get('badcases', []))}，doc_stage_failures={len(diagnostics.get('doc_stage_failures', []))}，结合 `rewrite_hurt_count` / `rerank_damaged@10` 判断是候选问题还是排序问题。",
            (
                "4. 是否建议保留 `qwen-plus` rewrite 默认开启：当前不能下正式结论；"
                f" `E5M-H2/H4` 状态为 `{blocked_text}`，缺少可执行证据。"
                if blocked_experiments
                else f"4. 是否建议保留 `qwen-plus` rewrite 默认开启：`E5M-H2` rewrite_helped={_count(by_exp.get('E5M-H2'), 'rewrite_helped_count')}，rewrite_hurt={_count(by_exp.get('E5M-H2'), 'rewrite_hurt_count')}；`E5M-H4` rewrite_helped={_count(by_exp.get('E5M-H4'), 'rewrite_helped_count')}，rewrite_hurt={_count(by_exp.get('E5M-H4'), 'rewrite_hurt_count')}。"
            ),
            f"5. 下一步优先级：若 `global_fallback_count` 高则先修 doc profile；若 rewrite hurt 高则先修 trigger；若 rerank damage 高则先修 blending。当前 best=`{best.get('experiment', 'N/A')}`。",
            "",
            "## Blocker",
            "",
            (
                f"- Blocking condition: `{next(iter(blocked_reasons.values()), 'N/A')}`"
                if blocked_experiments
                else "- No active blocker."
            ),
        ]
        (self.output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _metric(row: Mapping[str, Any] | None, key: str) -> float | None:
    if not row or key not in row or row.get(key) in (None, "", "N/A"):
        return None
    return float(row[key])


def _delta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "N/A"
    return str(round(a - b, 6))


def _count(row: Mapping[str, Any] | None, key: str) -> str:
    if not row or key not in row:
        return "N/A"
    return str(row.get(key))


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    parts = [
        "| " + " | ".join(str(item) for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        parts.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(parts)
