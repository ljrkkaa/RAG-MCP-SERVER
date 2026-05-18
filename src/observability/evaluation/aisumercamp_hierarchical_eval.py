"""AISumerCamp hierarchical retrieval evaluation workflow."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.settings import load_settings, resolve_path
from src.observability.evaluation.aisumercamp_eval import (
    EvalSample,
    RetrievedChunk,
    _write_csv,
    _write_json,
    _write_jsonl,
    build_train_manifest,
    compute_retrieval_metrics,
    load_train_samples,
    source_filename,
)

DEFAULT_CONFIG_PATH = Path("config/experiments/aisumercamp_qwen3e06b_mineru.yaml")
DEFAULT_TRAIN_PATH = Path("AISumerCamp_multiModal_RAG/datas/train.json")
DEFAULT_PDF_ROOT = Path("AISumerCamp_multiModal_RAG/datas/财报数据库")
DEFAULT_OUTPUT_DIR = Path("results/aisumercamp_hierarchical_20260517_eval")
DEFAULT_DOC_COLLECTION = "aisumercamp_docs"
DEFAULT_CHUNK_COLLECTION = "aisumercamp_hierarchical_20260517"
DEFAULT_BM25_PATH = (
    Path("data/db/bm25")
    / DEFAULT_CHUNK_COLLECTION
    / f"{DEFAULT_CHUNK_COLLECTION}_bm25.json"
)


@dataclass(frozen=True)
class ExperimentPrediction:
    experiment: str
    sample_id: str
    filename: str
    page: str
    question: str
    doc_candidates_top10: list[str]
    doc_candidate_ids_top10: list[str]
    doc_hit_rank: int | None
    chunk_sources_top10: list[str]
    chunk_ids_top10: list[str]
    chunk_hit_rank: int | None
    fallback_global_chunk_search: bool
    latency_ms: dict[str, float]
    top_chunks: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "sample_id": self.sample_id,
            "filename": self.filename,
            "page": self.page,
            "question": self.question,
            "doc_candidates_top10": self.doc_candidates_top10,
            "doc_candidate_ids_top10": self.doc_candidate_ids_top10,
            "doc_hit_rank": self.doc_hit_rank,
            "chunk_sources_top10": self.chunk_sources_top10,
            "chunk_ids_top10": self.chunk_ids_top10,
            "chunk_hit_rank": self.chunk_hit_rank,
            "fallback_global_chunk_search": self.fallback_global_chunk_search,
            "latency_ms": self.latency_ms,
            "top_chunks": self.top_chunks,
        }


def compute_doc_retrieval_metrics(
    samples: Sequence[EvalSample],
    retrieved_by_sample: Mapping[str, Sequence[RetrievedChunk]],
) -> dict[str, float]:
    if not samples:
        return {}

    recall_sums = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}
    mrr_sum = 0.0
    ndcg_sum = 0.0
    for sample in samples:
        hits = list(retrieved_by_sample.get(sample.sample_id, []))
        hit_positions = [
            index
            for index, chunk in enumerate(hits[:10], start=1)
            if chunk.source_filename == sample.filename
        ]
        for k in recall_sums:
            recall_sums[k] += 1.0 if any(position <= k for position in hit_positions) else 0.0
        if hit_positions:
            first = hit_positions[0]
            mrr_sum += 1.0 / first
            ndcg_sum += 1.0 / math.log2(first + 1)

    count = float(len(samples))
    return {
        **{f"doc_recall@{k}": value / count for k, value in recall_sums.items()},
        "doc_mrr@10": mrr_sum / count,
        "doc_ndcg@10": ndcg_sum / count,
    }


def classify_hierarchical_error_type(
    doc_hit_rank: int | None,
    chunk_hit_rank: int | None,
    flat_hit_rank: int | None,
) -> str:
    if doc_hit_rank is None:
        return "doc_stage_miss"
    if chunk_hit_rank is None and flat_hit_rank is not None:
        return "filter_damage"
    if chunk_hit_rank is None:
        return "chunk_stage_miss"
    return ""


class AISumerCampHierarchicalEvaluator:
    def __init__(
        self,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        train_path: str | Path = DEFAULT_TRAIN_PATH,
        pdf_root: str | Path = DEFAULT_PDF_ROOT,
        output_dir: str | Path = DEFAULT_OUTPUT_DIR,
        doc_collection: str = DEFAULT_DOC_COLLECTION,
        chunk_collection: str = DEFAULT_CHUNK_COLLECTION,
        bm25_path: str | Path = DEFAULT_BM25_PATH,
    ) -> None:
        self.config_path = resolve_path(config_path)
        self.train_path = resolve_path(train_path)
        self.pdf_root = resolve_path(pdf_root)
        self.output_dir = resolve_path(output_dir)
        self.doc_collection = doc_collection
        self.chunk_collection = chunk_collection
        self.bm25_path = resolve_path(bm25_path)
        self.settings = load_settings(self.config_path)

    def run(
        self,
        mode: str = "all",
        doc_top_k: int = 10,
        dense_top_k: int = 50,
        sparse_top_k: int = 50,
        fusion_top_k: int = 30,
        final_top_k: int = 10,
    ) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._snapshot_configs(
            mode=mode,
            doc_top_k=doc_top_k,
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            fusion_top_k=fusion_top_k,
            final_top_k=final_top_k,
        )
        self._write_process_check()

        samples = load_train_samples(self.train_path)
        validation = self._validate_indices(samples)
        _write_json(self.output_dir / "index_validation.json", validation)

        doc_indexed = validation.get("doc_index", {}).get("indexed_filenames", [])
        chunk_indexed = validation.get("chunk_index", {}).get("indexed_filenames", [])
        manifest = self._build_manifest(samples, doc_indexed, chunk_indexed)
        _write_json(self.output_dir / "train_manifest.json", manifest)

        if validation.get("status") != "valid":
            self._write_report(
                validation=validation,
                doc_rows=[],
                chunk_rows=[],
                diagnostics=[],
                notes=["Index validation failed, so retrieval experiments were skipped."],
            )
            return {"status": validation.get("status"), "output_dir": str(self.output_dir)}

        run_doc = mode in {"all", "doc-only", "hierarchical-hybrid", "hierarchical-generate"}
        run_hier = mode in {"all", "hierarchical-hybrid", "hierarchical-generate"}
        run_flat = mode in {"all", "flat-hybrid"}

        doc_retriever = self._create_doc_retriever()
        flat_hybrid = self._create_flat_hybrid(dense_top_k, sparse_top_k, fusion_top_k)

        doc_hits: dict[str, list[RetrievedChunk]] = {}
        flat_hits: dict[str, list[RetrievedChunk]] = {}
        hier_hits: dict[str, list[RetrievedChunk]] = {}
        predictions: list[dict[str, Any]] = []
        doc_rows: list[dict[str, Any]] = []
        chunk_rows: list[dict[str, Any]] = []
        diagnostics: list[dict[str, Any]] = []
        badcases: list[dict[str, Any]] = []
        latency_rows: list[dict[str, Any]] = []

        doc_latency_by_sample: dict[str, float] = {}
        if run_doc:
            for sample in samples:
                started = time.perf_counter()
                results = doc_retriever.retrieve(sample.question, top_k=doc_top_k)
                doc_hits[sample.sample_id] = [RetrievedChunk.from_result(item) for item in results]
                doc_latency_by_sample[sample.sample_id] = (time.perf_counter() - started) * 1000.0
            doc_metrics = compute_doc_retrieval_metrics(samples, doc_hits)
            doc_rows.append(
                {
                    "experiment": "HIER-DOC",
                    "sample_count": len(samples),
                    **{key: round(value, 6) for key, value in doc_metrics.items()},
                    "avg_doc_stage_latency_ms": round(
                        sum(doc_latency_by_sample.values()) / max(1, len(doc_latency_by_sample)),
                        3,
                    ),
                }
            )

        if run_flat:
            for sample in samples:
                started = time.perf_counter()
                detail = flat_hybrid.search(sample.question, top_k=final_top_k, return_details=True)
                hits = [RetrievedChunk.from_result(item) for item in detail.results]
                flat_hits[sample.sample_id] = hits
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                latency_rows.append(
                    {
                        "experiment": "FLAT-HYBRID",
                        "sample_id": sample.sample_id,
                        "doc_stage_latency_ms": 0.0,
                        "chunk_stage_latency_ms": round(elapsed_ms, 3),
                        "total_latency_ms": round(elapsed_ms, 3),
                    }
                )
                predictions.append(
                    ExperimentPrediction(
                        experiment="FLAT-HYBRID",
                        sample_id=sample.sample_id,
                        filename=sample.filename,
                        page=sample.page,
                        question=sample.question,
                        doc_candidates_top10=[],
                        doc_candidate_ids_top10=[],
                        doc_hit_rank=None,
                        chunk_sources_top10=[item.source_filename for item in hits[:10]],
                        chunk_ids_top10=[item.chunk_id for item in hits[:10]],
                        chunk_hit_rank=_hit_rank(sample.filename, hits),
                        fallback_global_chunk_search=False,
                        latency_ms={"doc_stage": 0.0, "chunk_stage": round(elapsed_ms, 3), "total": round(elapsed_ms, 3)},
                        top_chunks=_top_chunks_payload(hits),
                    ).to_dict()
                )
            flat_metrics = compute_retrieval_metrics(samples, flat_hits)
            chunk_rows.append(
                {
                    "experiment": "FLAT-HYBRID",
                    "sample_count": len(samples),
                    **{key: round(value, 6) for key, value in flat_metrics.items()},
                    "avg_chunk_stage_latency_ms": round(
                        _average(
                            row["chunk_stage_latency_ms"]
                            for row in latency_rows
                            if row["experiment"] == "FLAT-HYBRID"
                        ),
                        3,
                    ),
                    "avg_total_latency_ms": round(
                        _average(
                            row["total_latency_ms"]
                            for row in latency_rows
                            if row["experiment"] == "FLAT-HYBRID"
                        ),
                        3,
                    ),
                }
            )

        if run_hier:
            for sample in samples:
                doc_candidates = doc_hits.get(sample.sample_id)
                if doc_candidates is None:
                    started_doc = time.perf_counter()
                    raw_doc = doc_retriever.retrieve(sample.question, top_k=doc_top_k)
                    doc_candidates = [RetrievedChunk.from_result(item) for item in raw_doc]
                    doc_hits[sample.sample_id] = doc_candidates
                    doc_latency_by_sample[sample.sample_id] = (time.perf_counter() - started_doc) * 1000.0

                filter_key, candidate_values = _candidate_filter_values(doc_candidates)
                chunk_started = time.perf_counter()
                fallback_used = False
                if candidate_values:
                    detail = flat_hybrid.search(
                        sample.question,
                        top_k=final_top_k,
                        filters={filter_key: {"$in": candidate_values}},
                        return_details=True,
                    )
                else:
                    detail = flat_hybrid.search(sample.question, top_k=final_top_k, return_details=True)
                    fallback_used = True
                hits = [RetrievedChunk.from_result(item) for item in detail.results]
                hier_hits[sample.sample_id] = hits
                chunk_elapsed_ms = (time.perf_counter() - chunk_started) * 1000.0
                total_elapsed_ms = doc_latency_by_sample.get(sample.sample_id, 0.0) + chunk_elapsed_ms
                doc_hit_rank = _hit_rank(sample.filename, doc_candidates)
                chunk_hit_rank = _hit_rank(sample.filename, hits)
                flat_hit_rank = _hit_rank(sample.filename, flat_hits.get(sample.sample_id, []))

                latency_rows.append(
                    {
                        "experiment": "HIER-CHUNK",
                        "sample_id": sample.sample_id,
                        "doc_stage_latency_ms": round(doc_latency_by_sample.get(sample.sample_id, 0.0), 3),
                        "chunk_stage_latency_ms": round(chunk_elapsed_ms, 3),
                        "total_latency_ms": round(total_elapsed_ms, 3),
                    }
                )
                predictions.append(
                    ExperimentPrediction(
                        experiment="HIER-CHUNK",
                        sample_id=sample.sample_id,
                        filename=sample.filename,
                        page=sample.page,
                        question=sample.question,
                        doc_candidates_top10=[item.source_filename for item in doc_candidates[:10]],
                        doc_candidate_ids_top10=[
                            str(item.metadata.get("doc_id") or item.chunk_id)
                            for item in doc_candidates[:10]
                        ],
                        doc_hit_rank=doc_hit_rank,
                        chunk_sources_top10=[item.source_filename for item in hits[:10]],
                        chunk_ids_top10=[item.chunk_id for item in hits[:10]],
                        chunk_hit_rank=chunk_hit_rank,
                        fallback_global_chunk_search=fallback_used,
                        latency_ms={
                            "doc_stage": round(doc_latency_by_sample.get(sample.sample_id, 0.0), 3),
                            "chunk_stage": round(chunk_elapsed_ms, 3),
                            "total": round(total_elapsed_ms, 3),
                        },
                        top_chunks=_top_chunks_payload(hits),
                    ).to_dict()
                )
                error_type = classify_hierarchical_error_type(
                    doc_hit_rank=doc_hit_rank,
                    chunk_hit_rank=chunk_hit_rank,
                    flat_hit_rank=flat_hit_rank,
                )
                diagnostics.append(
                    {
                        "sample_id": sample.sample_id,
                        "filename": sample.filename,
                        "doc_hit_rank": doc_hit_rank or "",
                        "chunk_hit_rank": chunk_hit_rank or "",
                        "flat_hit_rank": flat_hit_rank or "",
                        "doc_stage_hit": bool(doc_hit_rank),
                        "chunk_stage_hit": bool(chunk_hit_rank),
                        "flat_hit": bool(flat_hit_rank),
                        "doc_to_chunk_drop": bool(doc_hit_rank) and not bool(chunk_hit_rank),
                        "filter_damage": bool(doc_hit_rank) and not bool(chunk_hit_rank) and bool(flat_hit_rank),
                        "hier_rescued": bool(chunk_hit_rank) and not bool(flat_hit_rank),
                        "fallback_used": fallback_used,
                        "error_type": error_type,
                    }
                )
                if error_type:
                    badcases.append(
                        {
                            "experiment": "HIER-CHUNK",
                            "sample_id": sample.sample_id,
                            "filename": sample.filename,
                            "question": sample.question,
                            "error_type": error_type,
                            "doc_candidates_top10": [item.source_filename for item in doc_candidates[:10]],
                            "chunk_sources_top10": [item.source_filename for item in hits[:10]],
                            "flat_sources_top10": [
                                item.source_filename for item in flat_hits.get(sample.sample_id, [])[:10]
                            ],
                        }
                    )

            hier_metrics = compute_retrieval_metrics(samples, hier_hits)
            chunk_rows.append(
                {
                    "experiment": "HIER-CHUNK",
                    "sample_count": len(samples),
                    **{key: round(value, 6) for key, value in hier_metrics.items()},
                    "avg_chunk_stage_latency_ms": round(
                        _average(
                            row["chunk_stage_latency_ms"]
                            for row in latency_rows
                            if row["experiment"] == "HIER-CHUNK"
                        ),
                        3,
                    ),
                    "avg_total_latency_ms": round(
                        _average(
                            row["total_latency_ms"]
                            for row in latency_rows
                            if row["experiment"] == "HIER-CHUNK"
                        ),
                        3,
                    ),
                }
            )

        _write_csv(self.output_dir / "doc_retrieval_metrics.csv", doc_rows)
        _write_csv(self.output_dir / "chunk_retrieval_metrics.csv", chunk_rows)
        _write_csv(self.output_dir / "hierarchical_diagnostics.csv", diagnostics)
        _write_csv(self.output_dir / "latency_metrics.csv", latency_rows)
        _write_csv(
            self.output_dir / "generation_metrics.csv",
            [{"experiment": "HIER-GEN", "status": "generation_skipped"}],
        )
        _write_jsonl(self.output_dir / "predictions.jsonl", predictions, overwrite=True)
        _write_jsonl(self.output_dir / "badcases.jsonl", badcases, overwrite=True)

        notes = [
            "Candidate filtering uses doc_hash when available, otherwise doc_id.",
            "Dense retrieval uses vector-store pre-filtering; sparse retrieval uses BM25 over-fetch + post-filtering.",
        ]
        self._write_report(validation, doc_rows, chunk_rows, diagnostics, notes)
        return {"status": "completed", "output_dir": str(self.output_dir)}

    def _validate_indices(self, samples: Sequence[EvalSample]) -> dict[str, Any]:
        doc_validation = self._validate_doc_collection(samples)
        chunk_validation = self._validate_chunk_collection(samples)
        chunk_collection = None
        if chunk_validation.get("status") != "invalid_chunk_index":
            try:
                chunk_collection = self._open_collection(self.chunk_collection)
            except Exception:
                chunk_collection = None
        sparse_validation = self._validate_sparse_index(chunk_collection)
        mineru_validation = self._validate_mineru_cache(samples)

        doc_indexed = set(doc_validation.get("indexed_filenames", []))
        chunk_indexed = set(chunk_validation.get("indexed_filenames", []))
        sample_filenames = {sample.filename for sample in samples}

        alignment_status = "valid"
        if sample_filenames <= chunk_indexed and not sample_filenames <= doc_indexed:
            alignment_status = "invalid_doc_profile_coverage"
        elif sample_filenames <= doc_indexed and not sample_filenames <= chunk_indexed:
            alignment_status = "invalid_doc_chunk_alignment"
        alignment = {
            "status": alignment_status,
            "doc_only_missing": sorted(sample_filenames - doc_indexed),
            "chunk_only_missing": sorted(sample_filenames - chunk_indexed),
        }

        overall_status = "valid"
        for section in (doc_validation, chunk_validation, sparse_validation, mineru_validation, alignment):
            if section.get("status") != "valid":
                overall_status = str(section["status"])
                break

        return {
            "status": overall_status,
            "doc_index": doc_validation,
            "chunk_index": chunk_validation,
            "sparse_index": sparse_validation,
            "mineru_cache": mineru_validation,
            "alignment": alignment,
        }

    def _validate_doc_collection(self, samples: Sequence[EvalSample]) -> dict[str, Any]:
        result = {
            "status": "valid",
            "collection_name": self.doc_collection,
            "count": 0,
            "embedding_dimension": None,
            "indexed_filenames": [],
            "missing_train_filenames": [],
            "checks": [],
        }
        try:
            collection = self._open_collection(self.doc_collection)
        except Exception as exc:
            result["status"] = "invalid_doc_index"
            result["checks"].append({"name": "doc_collection_exists", "passed": False, "error": str(exc)})
            return result

        count = int(collection.count())
        result["count"] = count
        if count <= 0:
            result["status"] = "invalid_doc_index"
            result["checks"].append({"name": "doc_count_gt_zero", "passed": False})
            return result

        snapshot = collection.get(limit=count, include=["metadatas", "embeddings"])
        embeddings = snapshot.get("embeddings")
        if embeddings is not None and len(embeddings) > 0:
            result["embedding_dimension"] = len(embeddings[0])
            if result["embedding_dimension"] != self.settings.embedding.dimensions:
                result["status"] = "invalid_doc_dimension"
        metadatas = snapshot.get("metadatas") or []
        probe = metadatas[0] if metadatas else {}
        for field in ("document_title", "abstract", "key_metrics"):
            result["checks"].append({"name": field, "passed": bool(probe.get(field))})
            if not probe.get(field):
                result["status"] = "invalid_doc_profile"
        if probe.get("profile_version") != "filename_ollama_v1":
            result["status"] = "invalid_doc_profile"
            result["checks"].append({"name": "profile_version", "passed": False})
        else:
            result["checks"].append({"name": "profile_version", "passed": True})

        indexed = sorted(
            {
                source_filename(metadata)
                for metadata in metadatas
                if source_filename(metadata)
            }
        )
        result["indexed_filenames"] = indexed
        missing = sorted({sample.filename for sample in samples} - set(indexed))
        result["missing_train_filenames"] = missing
        if missing and result["status"] == "valid":
            result["status"] = "invalid_doc_profile_coverage"
        return result

    def _validate_chunk_collection(self, samples: Sequence[EvalSample]) -> dict[str, Any]:
        result = {
            "status": "valid",
            "collection_name": self.chunk_collection,
            "count": 0,
            "embedding_dimension": None,
            "indexed_filenames": [],
            "missing_train_filenames": [],
            "checks": [],
        }
        try:
            collection = self._open_collection(self.chunk_collection)
        except Exception as exc:
            result["status"] = "invalid_chunk_index"
            result["checks"].append({"name": "chunk_collection_exists", "passed": False, "error": str(exc)})
            return result

        count = int(collection.count())
        result["count"] = count
        if count <= 0:
            result["status"] = "invalid_chunk_index"
            result["checks"].append({"name": "chunk_count_gt_zero", "passed": False})
            return result

        snapshot = collection.get(limit=count, include=["metadatas", "embeddings"])
        embeddings = snapshot.get("embeddings")
        if embeddings is not None and len(embeddings) > 0:
            result["embedding_dimension"] = len(embeddings[0])
            if result["embedding_dimension"] != self.settings.embedding.dimensions:
                result["status"] = "invalid_chunk_dimension"
        metadatas = snapshot.get("metadatas") or []
        probe = metadatas[0] if metadatas else {}
        if probe.get("loader") != "mineru_cached":
            result["status"] = "invalid_chunk_loader"
        if not probe.get("doc_hash") or not probe.get("document_title"):
            result["status"] = "invalid_chunk_metadata"

        indexed = sorted(
            {
                source_filename(metadata)
                for metadata in metadatas
                if source_filename(metadata)
            }
        )
        result["indexed_filenames"] = indexed
        missing = sorted({sample.filename for sample in samples} - set(indexed))
        result["missing_train_filenames"] = missing
        if missing and result["status"] == "valid":
            result["status"] = "invalid_chunk_coverage"
        return result

    def _validate_sparse_index(self, chunk_collection: Any | None) -> dict[str, Any]:
        result = {
            "status": "valid",
            "path": str(self.bm25_path),
            "num_docs": 0,
            "checks": [],
        }
        if not self.bm25_path.exists():
            result["status"] = "invalid_sparse_index"
            result["checks"].append({"name": "bm25_exists", "passed": False})
            return result
        data = json.loads(self.bm25_path.read_text(encoding="utf-8"))
        metadata = data.get("metadata", {})
        result["num_docs"] = int(metadata.get("num_docs") or 0)
        if result["num_docs"] <= 0:
            result["status"] = "invalid_sparse_index"
        if metadata.get("collection") != self.chunk_collection:
            result["status"] = "invalid_sparse_index"
        chunk_id = ""
        for term_data in (data.get("index") or {}).values():
            postings = term_data.get("postings") or []
            if postings:
                chunk_id = str(postings[0].get("chunk_id", ""))
                break
        if chunk_id and chunk_collection is not None:
            join = chunk_collection.get(ids=[chunk_id], include=["metadatas"])
            if not join.get("ids"):
                result["status"] = "invalid_sparse_join"
        return result

    def _validate_mineru_cache(self, samples: Sequence[EvalSample]) -> dict[str, Any]:
        hierarchical = self.settings.hierarchical_retrieval
        cache_root = resolve_path(hierarchical.data_source.cache_root if hierarchical else "./data/mineru")
        method_dir = hierarchical.data_source.method_dir if hierarchical else "hybrid_auto"
        missing = []
        for sample in samples:
            stem = Path(sample.filename).stem
            expected = cache_root / stem / method_dir / f"{stem}_content_list_v2.json"
            if not expected.exists():
                missing.append(sample.filename)
        return {
            "status": "valid" if not missing and cache_root.exists() else "invalid_mineru_cache",
            "cache_root": str(cache_root),
            "missing_train_filenames": missing,
        }

    def _build_manifest(
        self,
        samples: Sequence[EvalSample],
        doc_indexed: Iterable[str],
        chunk_indexed: Iterable[str],
    ) -> list[dict[str, Any]]:
        base_manifest = build_train_manifest(samples, self.pdf_root, chunk_indexed)
        doc_indexed_set = set(doc_indexed)
        chunk_indexed_set = set(chunk_indexed)
        hierarchical = self.settings.hierarchical_retrieval
        cache_root = resolve_path(hierarchical.data_source.cache_root if hierarchical else "./data/mineru")
        method_dir = hierarchical.data_source.method_dir if hierarchical else "hybrid_auto"
        enriched: list[dict[str, Any]] = []
        for item in base_manifest:
            filename = str(item["filename"])
            stem = Path(filename).stem
            cache_exists = (cache_root / stem / method_dir / f"{stem}_content_list_v2.json").exists()
            enriched.append(
                {
                    **item,
                    "mineru_cache_exists": cache_exists,
                    "doc_profile_indexed": filename in doc_indexed_set,
                    "chunk_source_pdf_indexed": filename in chunk_indexed_set,
                    "bm25_source_pdf_indexed": filename in chunk_indexed_set,
                }
            )
        return enriched

    def _create_doc_retriever(self) -> Any:
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(
            self.settings,
            collection_name=self.doc_collection,
            persist_directory=str(resolve_path(self.settings.vector_store.persist_directory)),
        )
        embedding_client = EmbeddingFactory.create(self.settings)
        return create_dense_retriever(
            settings=self.settings,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )

    def _create_flat_hybrid(self, dense_top_k: int, sparse_top_k: int, fusion_top_k: int) -> Any:
        from src.core.query_engine.fusion import RRFFusion
        from src.core.query_engine.hybrid_search import HybridSearch, HybridSearchConfig
        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(
            self.settings,
            collection_name=self.chunk_collection,
            persist_directory=str(resolve_path(self.settings.vector_store.persist_directory)),
        )
        embedding_client = EmbeddingFactory.create(self.settings)
        dense_retriever = create_dense_retriever(
            settings=self.settings,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )
        sparse_retriever = create_sparse_retriever(
            settings=self.settings,
            bm25_indexer=BM25Indexer(index_dir=str(self.bm25_path.parent)),
            vector_store=vector_store,
        )
        sparse_retriever.default_collection = self.chunk_collection
        return HybridSearch(
            settings=self.settings,
            query_processor=QueryProcessor(),
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            fusion=RRFFusion(k=60),
            config=HybridSearchConfig(
                dense_top_k=dense_top_k,
                sparse_top_k=sparse_top_k,
                fusion_top_k=fusion_top_k,
                enable_dense=True,
                enable_sparse=True,
                parallel_retrieval=True,
                metadata_filter_post=True,
            ),
        )

    def _open_collection(self, collection_name: str) -> Any:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        client = chromadb.PersistentClient(
            path=str(resolve_path(self.settings.vector_store.persist_directory)),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        return client.get_collection(collection_name)

    def _snapshot_configs(self, **params: Any) -> None:
        config_dir = self.output_dir / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        if self.config_path.exists():
            shutil.copy2(self.config_path, config_dir / self.config_path.name)
        lines = ["mode: " + str(params.pop("mode", "all"))]
        lines.extend(f"{key}: {value}" for key, value in params.items())
        (config_dir / "hierarchical_eval.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_process_check(self) -> None:
        command = [
            "ps",
            "-eo",
            "pid,ppid,stat,pcpu,pmem,etime,cmd",
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        filtered_lines = [
            line
            for line in result.stdout.splitlines()
            if any(
                token in line
                for token in (
                    "scripts/ingest.py",
                    "preparse_mineru.py",
                    "mineru.cli.client",
                    "ollama runner",
                )
            )
        ]
        content = "\n".join(filtered_lines) if filtered_lines else "(no matching ingestion processes)"
        (self.output_dir / "process_check.txt").write_text(content + "\n", encoding="utf-8")

    def _write_report(
        self,
        validation: Mapping[str, Any],
        doc_rows: Sequence[Mapping[str, Any]],
        chunk_rows: Sequence[Mapping[str, Any]],
        diagnostics: Sequence[Mapping[str, Any]],
        notes: Sequence[str],
    ) -> None:
        lines = [
            "# AISumerCamp Hierarchical Retrieval Evaluation Report",
            "",
            f"- Overall validation status: `{validation.get('status')}`",
            f"- Doc collection: `{self.doc_collection}`",
            f"- Chunk collection: `{self.chunk_collection}`",
            f"- BM25 path: `{self.bm25_path}`",
            "",
            "## Doc Retrieval Metrics",
            "",
        ]
        for row in doc_rows:
            lines.append(
                "- {experiment}: R@10={r10}, MRR@10={mrr}, latency={latency}ms".format(
                    experiment=row.get("experiment"),
                    r10=row.get("doc_recall@10", ""),
                    mrr=row.get("doc_mrr@10", ""),
                    latency=row.get("avg_doc_stage_latency_ms", ""),
                )
            )
        if not doc_rows:
            lines.append("- No doc-level retrieval run.")
        lines.extend(["", "## Chunk Retrieval Metrics", ""])
        for row in chunk_rows:
            lines.append(
                "- {experiment}: R@10={r10}, MRR@10={mrr}, total_latency={latency}ms".format(
                    experiment=row.get("experiment"),
                    r10=row.get("filename_recall@10", ""),
                    mrr=row.get("mrr@10", ""),
                    latency=row.get("avg_total_latency_ms", ""),
                )
            )
        if not chunk_rows:
            lines.append("- No chunk-level retrieval run.")
        counts: dict[str, int] = {}
        for row in diagnostics:
            label = str(row.get("error_type", "")).strip()
            if label:
                counts[label] = counts.get(label, 0) + 1
        lines.extend(["", "## Diagnostics", ""])
        if counts:
            for label, count in sorted(counts.items()):
                lines.append(f"- {label}: {count}")
        else:
            lines.append("- No hierarchical error diagnostics recorded.")
        lines.extend(["", "## Notes", ""])
        for note in notes:
            lines.append(f"- {note}")
        lines.extend(["", "## Recommendation", ""])
        hier_row = next((row for row in chunk_rows if row.get("experiment") == "HIER-CHUNK"), None)
        flat_row = next((row for row in chunk_rows if row.get("experiment") == "FLAT-HYBRID"), None)
        if hier_row and flat_row:
            hier_r10 = float(hier_row.get("filename_recall@10", 0.0))
            flat_r10 = float(flat_row.get("filename_recall@10", 0.0))
            if hier_r10 > flat_r10 + 0.03:
                lines.append("- 多级检索对该数据集有明确收益，建议保留文档级粗筛。")
            elif hier_r10 >= flat_r10:
                lines.append("- 多级检索与 flat hybrid 接近或略优，可结合上下文纯度继续观察。")
            else:
                lines.append("- 当前多级检索未超过 flat hybrid，优先检查文档画像与过滤策略。")
        else:
            lines.append("- 需要同时运行 HIER-CHUNK 和 FLAT-HYBRID 后再做对比结论。")
        (self.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _candidate_filter_values(results: Sequence[RetrievedChunk]) -> tuple[str, list[str]]:
    for key in ("doc_hash", "doc_id"):
        values: list[str] = []
        for result in results:
            value = result.metadata.get(key)
            if key == "doc_id" and not value:
                value = result.chunk_id
            if value and value not in values:
                values.append(str(value))
        if values:
            return key, values
    return "doc_id", []


def _hit_rank(filename: str, hits: Sequence[RetrievedChunk]) -> int | None:
    for index, chunk in enumerate(hits[:10], start=1):
        if chunk.source_filename == filename:
            return index
    return None


def _top_chunks_payload(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "score": chunk.score,
            "text": chunk.text,
            "metadata": dict(chunk.metadata),
            "source_filename": chunk.source_filename,
        }
        for chunk in chunks[:10]
    ]


def _average(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
