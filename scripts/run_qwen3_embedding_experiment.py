#!/usr/bin/env python
"""Run the read-only Qwen3 embedding model comparison experiment.

This runner follows docs/qwen3-embedding-model-comparison-experiment.md:
- no ingestion
- no collection deletion or overwrite
- model-specific config + collection pairing
- outputs only under results/qwen3_embedding_model_comparison/
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import chromadb
import pandas as pd
from chromadb.config import Settings as ChromaSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.query_engine.dense_retriever import create_dense_retriever
from src.core.query_engine.fusion import RRFFusion
from src.core.query_engine.hybrid_search import HybridSearch, HybridSearchConfig
from src.core.query_engine.query_processor import QueryProcessor
from src.core.query_engine.reranker import create_core_reranker
from src.core.query_engine.sparse_retriever import create_sparse_retriever
from src.core.settings import load_settings, resolve_path
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


EXPERIMENTS = [
    {
        "model_group": "E06B",
        "model_label": "Qwen3 0.6B",
        "ollama_model": "qwen3-embedding:0.6b",
        "dimension": 1024,
        "collection": "mmlongbench_qwen3e06b",
        "config": "config/experiments/qwen3e06b.yaml",
        "chroma_dir": "data/db/chroma/qwen3e06b",
        "bm25_dir": "data/db/bm25/mmlongbench_qwen3e06b",
    },
    {
        "model_group": "E4B",
        "model_label": "Qwen3 4B",
        "ollama_model": "dengcao/Qwen3-Embedding-4B:Q4_K_M",
        "dimension": 2560,
        "collection": "mmlongbench_qwen3e4b",
        "config": "config/experiments/qwen3e4b.yaml",
        "chroma_dir": "data/db/chroma/qwen3e4b",
        "bm25_dir": "data/db/bm25/mmlongbench_qwen3e4b",
    },
    {
        "model_group": "E8B",
        "model_label": "Qwen3 8B",
        "ollama_model": "qwen3-embedding:8b-q4_K_M",
        "dimension": 4096,
        "collection": "mmlongbench_qwen3e8b",
        "config": "config/experiments/qwen3e8b.yaml",
        "chroma_dir": "data/db/chroma/qwen3e8b",
        "bm25_dir": "data/db/bm25/mmlongbench_qwen3e8b",
    },
]

RETRIEVAL_TOP_K = 10
RETRIEVAL_CONFIG = {
    "dense_top_k": 50,
    "sparse_top_k": 50,
    "fusion_top_k": 30,
    "rrf_k": 60,
}
RERANK_TOP_K = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run read-only Qwen3 embedding model comparison experiment."
    )
    parser.add_argument(
        "--bench-path",
        default="MMLongBench/data/train-00000-of-00001.parquet",
        help="MMLongBench parquet path.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/qwen3_embedding_model_comparison",
        help="Directory for experiment outputs.",
    )
    parser.add_argument("--dev-size", type=int, default=40)
    parser.add_argument("--test-size", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional cap for smoke runs. Default uses the full pilot_test split.",
    )
    return parser.parse_args()


def safe_literal_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return [value]
        return parsed if isinstance(parsed, list) else [parsed]
    return [value]


def row_to_manifest_item(row: pd.Series, split: str) -> Dict[str, Any]:
    return {
        "split": split,
        "doc_id": str(row["doc_id"]),
        "doc_type": str(row.get("doc_type", "")),
        "question": str(row["question"]),
        "answer": str(row["answer"]),
        "evidence_pages": safe_literal_list(row.get("evidence_pages")),
        "evidence_sources": safe_literal_list(row.get("evidence_sources")),
        "answer_format": str(row.get("answer_format", "")),
    }


def create_or_load_split(
    bench_path: Path,
    manifest_path: Path,
    dev_size: int,
    test_size: int,
    seed: int,
) -> Dict[str, Any]:
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    df = pd.read_parquet(bench_path)
    rng = random.Random(seed)
    doc_ids = list(df["doc_id"].drop_duplicates())
    rng.shuffle(doc_ids)

    selected: Dict[str, List[pd.Series]] = {"pilot_dev": [], "pilot_test": []}
    used_docs: set[str] = set()

    for split, target_size in (("pilot_dev", dev_size), ("pilot_test", test_size)):
        for doc_id in doc_ids:
            if doc_id in used_docs:
                continue
            rows = list(df[df["doc_id"] == doc_id].itertuples(index=False, name=None))
            columns = list(df.columns)
            row_series = [pd.Series(row, index=columns) for row in rows]
            selected[split].extend(row_series)
            used_docs.add(doc_id)
            if len(selected[split]) >= target_size:
                break
        selected[split] = selected[split][:target_size]

    manifest = {
        "seed": seed,
        "bench_path": str(bench_path),
        "dev_size": len(selected["pilot_dev"]),
        "test_size": len(selected["pilot_test"]),
        "items": [
            row_to_manifest_item(row, "pilot_dev") for row in selected["pilot_dev"]
        ]
        + [row_to_manifest_item(row, "pilot_test") for row in selected["pilot_test"]],
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


def iter_split(manifest: Dict[str, Any], split: str) -> Iterable[Dict[str, Any]]:
    for item in manifest["items"]:
        if item["split"] == split:
            yield item


def load_bm25_json(bm25_dir: Path, collection: str) -> Dict[str, Any]:
    bm25_path = bm25_dir / f"{collection}_bm25.json"
    with bm25_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_index(exp: Dict[str, Any], pilot_doc_ids: set[str]) -> Dict[str, Any]:
    collection_name = exp["collection"]
    chroma_dir = resolve_path(exp["chroma_dir"])
    bm25_dir = resolve_path(exp["bm25_dir"])
    config_path = resolve_path(exp["config"])
    result: Dict[str, Any] = {
        "model_group": exp["model_group"],
        "collection": collection_name,
        "config": str(config_path),
        "chroma_dir": str(chroma_dir),
        "bm25_dir": str(bm25_dir),
        "status": "valid",
        "errors": [],
    }

    if not chroma_dir.exists():
        result["status"] = "invalid_index"
        result["errors"].append("Chroma persist directory is missing.")
        return result

    try:
        client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        collection = client.get_collection(collection_name)
        chroma_count = collection.count()
        result["chroma_count"] = chroma_count
        if chroma_count <= 0:
            result["status"] = "invalid_index"
            result["errors"].append("Chroma collection is empty.")

        sample = collection.get(limit=1, include=["embeddings"])
        embedding = sample.get("embeddings", [])
        dimension = len(embedding[0]) if embedding is not None and len(embedding) else 0
        result["dimension"] = dimension
        if dimension != exp["dimension"]:
            result["status"] = "invalid_dimension"
            result["errors"].append(
                f"Expected dimension {exp['dimension']}, got {dimension}."
            )

        metadata_batch = collection.get(include=["metadatas"])
        source_docs = {
            Path(meta.get("source_path", "")).name
            for meta in metadata_batch.get("metadatas", [])
            if meta and meta.get("source_path")
        }
        result["source_pdf_count"] = len(source_docs)
        missing_pilot_docs = sorted(pilot_doc_ids - source_docs)
        result["missing_pilot_docs"] = missing_pilot_docs
        if missing_pilot_docs:
            result["status"] = "invalid_coverage"
            result["errors"].append(
                f"{len(missing_pilot_docs)} pilot docs missing from Chroma metadata."
            )
    except Exception as exc:
        result["status"] = "invalid_index"
        result["errors"].append(f"Failed to read Chroma collection: {exc}")
        return result

    try:
        bm25_data = load_bm25_json(bm25_dir, collection_name)
        metadata = bm25_data.get("metadata", {})
        result["bm25_num_docs"] = int(metadata.get("num_docs", 0))
        result["bm25_total_terms"] = int(metadata.get("total_terms", 0))
        if result["bm25_num_docs"] <= 0:
            result["status"] = "invalid_sparse_index"
            result["errors"].append("BM25 num_docs is zero.")

        sample_chunk_ids = []
        for term_data in bm25_data.get("index", {}).values():
            for posting in term_data.get("postings", []):
                sample_chunk_ids.append(posting["chunk_id"])
                if len(sample_chunk_ids) >= 20:
                    break
            if len(sample_chunk_ids) >= 20:
                break

        if sample_chunk_ids:
            records = collection.get(ids=sample_chunk_ids, include=[])
            found_ids = set(records.get("ids", []))
            missing_join = [
                chunk_id for chunk_id in sample_chunk_ids if chunk_id not in found_ids
            ]
            result["bm25_chroma_join_checked"] = len(sample_chunk_ids)
            result["bm25_chroma_join_missing"] = len(missing_join)
            if missing_join:
                result["status"] = "invalid_sparse_join"
                result["errors"].append(
                    f"{len(missing_join)} sampled BM25 chunk ids were missing in Chroma."
                )
    except FileNotFoundError:
        result["status"] = "invalid_sparse_index"
        result["errors"].append("BM25 index file is missing.")
    except Exception as exc:
        result["status"] = "invalid_sparse_index"
        result["errors"].append(f"Failed to read BM25 index: {exc}")

    return result


def build_search_components(exp: Dict[str, Any]) -> Dict[str, Any]:
    settings = load_settings(exp["config"])
    settings = replace(
        settings,
        retrieval=replace(settings.retrieval, **RETRIEVAL_CONFIG),
    )
    vector_store = VectorStoreFactory.create(settings, collection_name=exp["collection"])
    embedding_client = EmbeddingFactory.create(settings)
    dense_retriever = create_dense_retriever(settings, embedding_client, vector_store)
    bm25_indexer = BM25Indexer(index_dir=str(resolve_path(exp["bm25_dir"])))
    sparse_retriever = create_sparse_retriever(settings, bm25_indexer, vector_store)
    sparse_retriever.default_collection = exp["collection"]
    hybrid_search = HybridSearch(
        settings=settings,
        query_processor=QueryProcessor(),
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=RRFFusion(k=RETRIEVAL_CONFIG["rrf_k"]),
        config=HybridSearchConfig(
            dense_top_k=RETRIEVAL_CONFIG["dense_top_k"],
            sparse_top_k=RETRIEVAL_CONFIG["sparse_top_k"],
            fusion_top_k=RETRIEVAL_CONFIG["fusion_top_k"],
            parallel_retrieval=False,
        ),
    )
    reranker = create_core_reranker(settings)
    return {
        "settings": settings,
        "hybrid_search": hybrid_search,
        "reranker": reranker,
    }


def doc_from_result(result: Any) -> str:
    return Path((result.metadata or {}).get("source_path", "")).name


def unique_docs(results: List[Any]) -> List[str]:
    docs: List[str] = []
    seen: set[str] = set()
    for result in results:
        doc = doc_from_result(result)
        if doc and doc not in seen:
            seen.add(doc)
            docs.append(doc)
    return docs


def compute_metrics(results: List[Any], target_doc: str, top_k: int) -> Dict[str, float]:
    top_results = results[:top_k]
    docs = unique_docs(top_results)
    rank: Optional[int] = None
    for index, doc in enumerate(docs, start=1):
        if doc == target_doc:
            rank = index
            break

    recall = 1.0 if rank is not None and rank <= top_k else 0.0
    mrr = 1.0 / rank if rank is not None and rank <= top_k else 0.0
    ndcg = 1.0 / math.log2(rank + 1) if rank is not None and rank <= top_k else 0.0
    relevant_chunks = sum(1 for result in top_results if doc_from_result(result) == target_doc)
    precision = relevant_chunks / top_k if top_k else 0.0
    return {
        "recall_at_10": recall,
        "mrr_at_10": mrr,
        "ndcg_at_10": ndcg,
        "context_precision": precision,
        "context_recall": recall,
    }


def result_snapshot(results: List[Any], top_k: int = 10) -> List[Dict[str, Any]]:
    output = []
    for result in results[:top_k]:
        output.append(
            {
                "chunk_id": result.chunk_id,
                "score": result.score,
                "source_path": (result.metadata or {}).get("source_path", ""),
                "chunk_index": (result.metadata or {}).get("chunk_index", ""),
            }
        )
    return output


def aggregate_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metric_names = [
        "recall_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "context_precision",
        "context_recall",
        "latency_ms",
    ]
    out: Dict[str, Any] = {"num_queries": len(rows)}
    if not rows:
        for name in metric_names:
            out[name] = 0.0
        return out
    for name in metric_names:
        out[name] = sum(float(row[name]) for row in rows) / len(rows)
    return out


def evaluate_model(
    exp: Dict[str, Any],
    samples: List[Dict[str, Any]],
    max_queries: Optional[int] = None,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    components = build_search_components(exp)
    hybrid_search = components["hybrid_search"]
    reranker = components["reranker"]
    rows: List[Dict[str, Any]] = []
    latency_rows: List[Dict[str, Any]] = []
    badcases: List[Dict[str, Any]] = []
    active_samples = samples[:max_queries] if max_queries else samples

    rerank_available = bool(reranker.is_enabled) and getattr(reranker, "_reranker_type", "none") != "none"

    for index, sample in enumerate(active_samples, start=1):
        query = sample["question"]
        target_doc = sample["doc_id"]
        print(
            f"[{exp['model_group']}] query {index}/{len(active_samples)}: "
            f"{query[:80]}",
            flush=True,
        )

        t0 = time.perf_counter()
        details = hybrid_search.search(
            query=query,
            top_k=RETRIEVAL_CONFIG["fusion_top_k"],
            return_details=True,
        )
        hybrid_latency_ms = (time.perf_counter() - t0) * 1000.0

        mode_results = {
            "dense": details.dense_results or [],
            "hybrid": details.results or [],
        }
        mode_latencies = {
            "dense": hybrid_latency_ms,
            "hybrid": hybrid_latency_ms,
        }

        if rerank_available:
            rerank_t0 = time.perf_counter()
            reranked = reranker.rerank(
                query=query,
                results=details.results or [],
                top_k=RERANK_TOP_K,
            )
            mode_results["hybrid_rerank"] = reranked.results
            mode_latencies["hybrid_rerank"] = hybrid_latency_ms + (
                (time.perf_counter() - rerank_t0) * 1000.0
            )

        for mode, results in mode_results.items():
            metrics = compute_metrics(results, target_doc, RETRIEVAL_TOP_K)
            group = {
                "dense": f"{exp['model_group']}-Q0",
                "hybrid": f"{exp['model_group']}-Q1",
                "hybrid_rerank": f"{exp['model_group']}-Q2",
            }[mode]
            row = {
                "group": group,
                "model_group": exp["model_group"],
                "model_label": exp["model_label"],
                "collection": exp["collection"],
                "retrieval_mode": mode,
                "rerank": mode == "hybrid_rerank",
                "doc_id": target_doc,
                "question": query,
                "latency_ms": mode_latencies[mode],
                **metrics,
            }
            rows.append(row)
            latency_rows.append(
                {
                    "group": group,
                    "model_group": exp["model_group"],
                    "retrieval_mode": mode,
                    "doc_id": target_doc,
                    "latency_ms": mode_latencies[mode],
                    "returned": len(results),
                }
            )
            if metrics["recall_at_10"] < 1.0:
                badcases.append(
                    {
                        "group": group,
                        "doc_id": target_doc,
                        "question": query,
                        "answer": sample["answer"],
                        "evidence_pages": sample["evidence_pages"],
                        "evidence_sources": sample["evidence_sources"],
                        "top_sources": [item["source_path"] for item in result_snapshot(results)],
                        "top_chunk_ids": [item["chunk_id"] for item in result_snapshot(results)],
                        "top_scores": [item["score"] for item in result_snapshot(results)],
                        "error_type": "retrieval_miss",
                        "diagnosis": "Target document was not present in top-10 retrieved chunks.",
                    }
                )

    if not rerank_available:
        for sample in active_samples:
            rows.append(
                {
                    "group": f"{exp['model_group']}-Q2",
                    "model_group": exp["model_group"],
                    "model_label": exp["model_label"],
                    "collection": exp["collection"],
                    "retrieval_mode": "hybrid_rerank",
                    "rerank": True,
                    "doc_id": sample["doc_id"],
                    "question": sample["question"],
                    "latency_ms": 0.0,
                    "recall_at_10": 0.0,
                    "mrr_at_10": 0.0,
                    "ndcg_at_10": 0.0,
                    "context_precision": 0.0,
                    "context_recall": 0.0,
                    "status": "not_run_reranker_unavailable",
                }
            )

    return rows, latency_rows, badcases


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(
    output_dir: Path,
    validation: List[Dict[str, Any]],
    metric_rows: List[Dict[str, Any]],
    skipped_groups: List[str],
) -> None:
    runnable_rows = [row for row in metric_rows if not row.get("status")]
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in runnable_rows:
        grouped.setdefault(row["group"], []).append(row)

    lines = [
        "# Qwen3 Embedding Model Comparison Report",
        "",
        "## Index Validation",
        "",
        "| Model | Status | Chroma Count | Dimension | BM25 Docs | Source PDFs | Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in validation:
        lines.append(
            "| {model} | {status} | {chroma} | {dim} | {bm25} | {sources} | {errors} |".format(
                model=item["model_group"],
                status=item["status"],
                chroma=item.get("chroma_count", ""),
                dim=item.get("dimension", ""),
                bm25=item.get("bm25_num_docs", ""),
                sources=item.get("source_pdf_count", ""),
                errors="; ".join(item.get("errors", [])),
            )
        )

    lines.extend(
        [
            "",
            "## Retrieval Metrics",
            "",
            "| Group | Queries | Recall@10 | MRR@10 | nDCG@10 | Context Precision | Avg Latency ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for group in sorted(grouped):
        metrics = aggregate_rows(grouped[group])
        lines.append(
            "| {group} | {n} | {recall:.4f} | {mrr:.4f} | {ndcg:.4f} | {precision:.4f} | {latency:.1f} |".format(
                group=group,
                n=metrics["num_queries"],
                recall=metrics["recall_at_10"],
                mrr=metrics["mrr_at_10"],
                ndcg=metrics["ndcg_at_10"],
                precision=metrics["context_precision"],
                latency=metrics["latency_ms"],
            )
        )

    if skipped_groups:
        lines.extend(["", "## Skipped Groups", ""])
        for group in sorted(set(skipped_groups)):
            lines.append(f"- `{group}`: reranker unavailable or disabled in config.")

    valid_statuses = {item["model_group"]: item["status"] for item in validation}
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This run is read-only with respect to ingestion indexes.",
            "- Metrics are document-level: a hit means the retrieved chunk source PDF basename matches `doc_id`.",
            f"- Index statuses: {valid_statuses}",
        ]
    )

    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    bench_path = resolve_path(args.bench_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "configs").mkdir(exist_ok=True)

    for exp in EXPERIMENTS:
        shutil.copy2(resolve_path(exp["config"]), output_dir / "configs" / Path(exp["config"]).name)

    manifest = create_or_load_split(
        bench_path=bench_path,
        manifest_path=output_dir / "split_manifest.json",
        dev_size=args.dev_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    test_samples = list(iter_split(manifest, "pilot_test"))
    pilot_doc_ids = {item["doc_id"] for item in manifest["items"]}

    validation = [validate_index(exp, pilot_doc_ids) for exp in EXPERIMENTS]
    write_json(output_dir / "index_validation.json", validation)

    invalid = [item for item in validation if item["status"] != "valid"]
    if invalid:
        write_report(output_dir, validation, [], [])
        print("Index validation failed; retrieval evaluation was not run.")
        for item in invalid:
            print(f"- {item['model_group']}: {item['status']} ({'; '.join(item['errors'])})")
        return 1

    all_metric_rows: List[Dict[str, Any]] = []
    all_latency_rows: List[Dict[str, Any]] = []
    all_badcases: List[Dict[str, Any]] = []

    for exp in EXPERIMENTS:
        metric_rows, latency_rows, badcases = evaluate_model(
            exp,
            samples=test_samples,
            max_queries=args.max_queries,
        )
        all_metric_rows.extend(metric_rows)
        all_latency_rows.extend(latency_rows)
        all_badcases.extend(badcases)
        write_csv(output_dir / "retrieval_metrics.csv", all_metric_rows)
        write_csv(output_dir / "latency_metrics.csv", all_latency_rows)
        write_jsonl(output_dir / "badcases.jsonl", all_badcases)

    skipped_groups = [
        row["group"]
        for row in all_metric_rows
        if row.get("status") == "not_run_reranker_unavailable"
    ]
    write_report(output_dir, validation, all_metric_rows, skipped_groups)
    print(f"Experiment complete. Outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
