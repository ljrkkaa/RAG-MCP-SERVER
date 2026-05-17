#!/usr/bin/env python
"""Read-only AISumerCamp dual-index rerank evaluation.

This script implements docs/aisumercamp-qwen3e06b-rerank-evaluation-plan.md.
It validates two existing indexes, copies them to /tmp snapshots, runs Hybrid
RRF top-30 retrieval once per collection, reranks the same candidates with
three local reranker models, and writes all evaluation artifacts under a new
results directory.  It never calls ingestion or preparse code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.settings import Settings, load_settings, resolve_path
from src.observability.evaluation.aisumercamp_eval import (
    EvalSample,
    RetrievedChunk,
    build_train_manifest,
    compute_retrieval_metrics,
    load_train_samples,
    source_filename,
    validate_index_paths,
)


PDF_COLLECTION = "aisumercamp_qwen3e06b"
MINERU_COLLECTION = "aisumercamp_qwen3e06b_mineru"
DEFAULT_RERANK_MODELS = [
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BAAI/bge-reranker-v2-m3",
    "Qwen/Qwen3-Reranker-0.6B",
]
MODEL_IDS = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "minilm",
    "BAAI/bge-reranker-v2-m3": "bge_m3",
    "Qwen/Qwen3-Reranker-0.6B": "qwen3_0_6b",
}
MODEL_LABELS = {
    "minilm": "MiniLM",
    "bge_m3": "BGE v2-m3",
    "qwen3_0_6b": "Qwen3 0.6B",
}
EXPERIMENTS = {
    ("pdfloader", "minilm"): "P06B-R0",
    ("pdfloader", "bge_m3"): "P06B-R1",
    ("pdfloader", "qwen3_0_6b"): "P06B-R2",
    ("mineru", "minilm"): "M06B-R0",
    ("mineru", "bge_m3"): "M06B-R1",
    ("mineru", "qwen3_0_6b"): "M06B-R2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", default="AISumerCamp_multiModal_RAG/datas/train.json")
    parser.add_argument("--pdf-root", default="AISumerCamp_multiModal_RAG/datas/财报数据库")
    parser.add_argument("--pdfloader-config", default="config/experiments/aisumercamp_qwen3e06b.yaml")
    parser.add_argument(
        "--mineru-config", default="config/experiments/aisumercamp_qwen3e06b_mineru.yaml"
    )
    parser.add_argument("--pdfloader-collection", default=PDF_COLLECTION)
    parser.add_argument("--mineru-collection", default=MINERU_COLLECTION)
    parser.add_argument(
        "--pdfloader-bm25",
        default=f"data/db/bm25/{PDF_COLLECTION}/{PDF_COLLECTION}_bm25.json",
    )
    parser.add_argument(
        "--mineru-bm25",
        default=f"data/db/bm25/{MINERU_COLLECTION}/{MINERU_COLLECTION}_bm25.json",
    )
    parser.add_argument("--rerank-model", action="append", dest="rerank_models")
    parser.add_argument("--candidate-top-k", type=int, default=30)
    parser.add_argument("--final-top-k", type=int, default=10)
    parser.add_argument("--dense-top-k", type=int, default=50)
    parser.add_argument("--sparse-top-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--output-dir", default="results/aisumercamp_qwen3e06b_rerank_eval")
    parser.add_argument("--snapshot-root", default="/tmp/aisumercamp_rerank_eval_snapshot")
    parser.add_argument("--device", default=None, help="Explicit torch device, e.g. cuda:0 or cpu.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "configs").mkdir(exist_ok=True)

    samples = load_train_samples(args.train_path)
    pdf_settings = load_settings(args.pdfloader_config)
    mineru_settings = load_settings(args.mineru_config)

    _copy_configs(args, output_dir)
    snapshot_manifest = _create_snapshots(args, pdf_settings, mineru_settings)
    _write_json(output_dir / "snapshots_manifest.json", snapshot_manifest)

    pdf_snapshot_settings = _settings_with_paths(
        pdf_settings,
        snapshot_manifest["pdfloader"]["chroma_persist_directory"],
    )
    mineru_snapshot_settings = _settings_with_paths(
        mineru_settings,
        snapshot_manifest["mineru"]["chroma_persist_directory"],
    )

    validations = {
        "pdfloader": validate_index_paths(
            pdf_snapshot_settings.vector_store.persist_directory,
            args.pdfloader_collection,
            snapshot_manifest["pdfloader"]["bm25_path"],
            samples,
            expected_dimension=pdf_snapshot_settings.embedding.dimensions,
        ),
        "mineru": validate_index_paths(
            mineru_snapshot_settings.vector_store.persist_directory,
            args.mineru_collection,
            snapshot_manifest["mineru"]["bm25_path"],
            samples,
            expected_dimension=mineru_snapshot_settings.embedding.dimensions,
        ),
    }
    _write_json(output_dir / "index_validation.json", validations)

    manifest = _build_dual_manifest(args, samples, validations)
    _write_json(output_dir / "train_manifest.json", manifest)

    if any(item.get("status") != "valid" for item in validations.values()):
        _write_invalid_report(output_dir, validations)
        return 1

    # Retrieve candidates once per collection. Rerank groups share these exact top-30 pools.
    collection_specs = [
        {
            "key": "pdfloader",
            "collection": args.pdfloader_collection,
            "loader": "PdfLoader",
            "settings": pdf_snapshot_settings,
            "bm25_path": snapshot_manifest["pdfloader"]["bm25_path"],
            "validation": validations["pdfloader"],
        },
        {
            "key": "mineru",
            "collection": args.mineru_collection,
            "loader": "mineru_cached",
            "settings": mineru_snapshot_settings,
            "bm25_path": snapshot_manifest["mineru"]["bm25_path"],
            "validation": validations["mineru"],
        },
    ]
    retrieval_cache: dict[str, dict[str, Any]] = {}
    for spec in collection_specs:
        retrieval_cache[spec["key"]] = _run_hybrid_candidates(args, samples, spec)

    rerank_models = args.rerank_models or DEFAULT_RERANK_MODELS
    model_validation, loaded_models = _validate_models(rerank_models, args)
    _write_json(output_dir / "model_validation.json", model_validation)

    predictions: list[dict[str, Any]] = []
    badcases: list[dict[str, Any]] = []
    rescued: list[dict[str, Any]] = []
    damaged: list[dict[str, Any]] = []
    rerank_rows: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    no_rerank_metrics: dict[str, dict[str, Any]] = {}
    for spec in collection_specs:
        no_rerank_metrics[spec["key"]] = _read_baseline_metrics(spec["key"])
        retrieval_rows.append(_no_rerank_row(spec, retrieval_cache[spec["key"]], samples))

    for spec in collection_specs:
        for model_name in rerank_models:
            model_id = MODEL_IDS.get(model_name, _safe_id(model_name))
            experiment = EXPERIMENTS.get((spec["key"], model_id), f"{spec['key']}-{model_id}")
            model_info = model_validation.get(model_id, {})
            if model_info.get("status") != "available":
                rerank_rows.append(_unavailable_row(experiment, spec, model_id, model_name, len(samples)))
                continue
            model = loaded_models[model_id]
            group = _run_rerank_group(
                args=args,
                samples=samples,
                spec=spec,
                experiment=experiment,
                model_id=model_id,
                model_name=model_name,
                model=model,
                retrieval_cache=retrieval_cache[spec["key"]],
                no_rerank_metrics=no_rerank_metrics[spec["key"]],
            )
            rerank_rows.append(group["metrics"])
            predictions.extend(group["predictions"])
            badcases.extend(group["badcases"])
            rescued.extend(group["rescued"])
            damaged.extend(group["damaged"])
            latency_rows.extend(group["latency_rows"])

    _write_csv(output_dir / "retrieval_metrics.csv", retrieval_rows)
    _write_csv(output_dir / "rerank_metrics.csv", rerank_rows)
    _write_csv(output_dir / "latency_metrics.csv", latency_rows)
    _write_jsonl(output_dir / "predictions.jsonl", predictions)
    _write_jsonl(output_dir / "badcases.jsonl", badcases)
    _write_jsonl(output_dir / "rescued_cases.jsonl", rescued)
    _write_jsonl(output_dir / "damaged_cases.jsonl", damaged)
    _write_rerank_experiment_config(args, output_dir, rerank_models)
    _write_report(
        output_dir=output_dir,
        args=args,
        samples=samples,
        validations=validations,
        model_validation=model_validation,
        rerank_rows=rerank_rows,
        retrieval_rows=retrieval_rows,
        latency_rows=latency_rows,
        badcases=badcases,
        rescued=rescued,
        damaged=damaged,
        snapshot_manifest=snapshot_manifest,
    )
    print(f"status=completed output_dir={output_dir}")
    return 0


def _copy_configs(args: argparse.Namespace, output_dir: Path) -> None:
    for config in (args.pdfloader_config, args.mineru_config):
        path = resolve_path(config)
        if path.exists():
            shutil.copy2(path, output_dir / "configs" / path.name)


def _create_snapshots(
    args: argparse.Namespace,
    pdf_settings: Settings,
    mineru_settings: Settings,
) -> dict[str, Any]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(args.snapshot_root).with_name(Path(args.snapshot_root).name + f".{timestamp}")
    root.mkdir(parents=True, exist_ok=False)

    def copy_dir(src: str | Path, dst: Path) -> str:
        src_path = resolve_path(src)
        if not src_path.exists():
            raise FileNotFoundError(src_path)
        shutil.copytree(src_path, dst, symlinks=True)
        return str(dst)

    def copy_file(src: str | Path, dst: Path) -> str:
        src_path = resolve_path(src)
        if not src_path.exists():
            raise FileNotFoundError(src_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst)
        return str(dst)

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "snapshot_root": str(root),
        "pdfloader": {
            "source_chroma_persist_directory": str(
                resolve_path(pdf_settings.vector_store.persist_directory)
            ),
            "source_bm25_path": str(resolve_path(args.pdfloader_bm25)),
            "chroma_persist_directory": copy_dir(
                pdf_settings.vector_store.persist_directory,
                root / "chroma" / PDF_COLLECTION,
            ),
            "bm25_path": copy_file(
                args.pdfloader_bm25,
                root / "bm25" / PDF_COLLECTION / f"{PDF_COLLECTION}_bm25.json",
            ),
        },
        "mineru": {
            "source_chroma_persist_directory": str(
                resolve_path(mineru_settings.vector_store.persist_directory)
            ),
            "source_bm25_path": str(resolve_path(args.mineru_bm25)),
            "mineru_cache": str(resolve_path("data/mineru/aisumercamp_qwen3e06b_mineru")),
            "chroma_persist_directory": copy_dir(
                mineru_settings.vector_store.persist_directory,
                root / "chroma" / MINERU_COLLECTION,
            ),
            "bm25_path": copy_file(
                args.mineru_bm25,
                root / "bm25" / MINERU_COLLECTION / f"{MINERU_COLLECTION}_bm25.json",
            ),
        },
    }


def _settings_with_paths(settings: Settings, persist_directory: str) -> Settings:
    return replace(
        settings,
        vector_store=replace(settings.vector_store, persist_directory=persist_directory),
    )


def _build_dual_manifest(
    args: argparse.Namespace,
    samples: Sequence[EvalSample],
    validations: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    pdf_indexed = _indexed_from_validation(validations["pdfloader"])
    mineru_indexed = _indexed_from_validation(validations["mineru"])
    pdf_manifest = build_train_manifest(samples, args.pdf_root, pdf_indexed)
    root = resolve_path(args.pdf_root)
    mineru_cache_root = resolve_path("data/mineru/aisumercamp_qwen3e06b_mineru")
    rows = []
    for item in pdf_manifest:
        filename = item["filename"]
        rows.append(
            {
                "sample_id": item["sample_id"],
                "filename": filename,
                "page": item["page"],
                "question": item["question"],
                "answer": item["answer"],
                "answer_length": item["answer_length"],
                "source_pdf_exists": (root / filename).exists(),
                "pdfloader_source_pdf_indexed": filename in pdf_indexed,
                "mineru_source_pdf_indexed": filename in mineru_indexed,
                "mineru_cache_exists": _mineru_cache_exists(mineru_cache_root, filename),
            }
        )
    return rows


def _indexed_from_validation(validation: Mapping[str, Any]) -> set[str]:
    # Validation only stores missing/counts. Re-open quickly from source paths would be overkill
    # for manifest; if valid, train coverage is complete.
    return set() if validation.get("status") != "valid" else {
        sample.filename for sample in load_train_samples("AISumerCamp_multiModal_RAG/datas/train.json")
    }


def _mineru_cache_exists(root: Path, filename: str) -> bool:
    stem = Path(filename).stem
    return any(root.rglob(f"{stem}*content_list*.json")) or any(root.rglob(f"{stem}*.md"))


def _run_hybrid_candidates(
    args: argparse.Namespace,
    samples: Sequence[EvalSample],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    hybrid = _create_hybrid_search(
        settings=spec["settings"],
        collection_name=spec["collection"],
        bm25_path=spec["bm25_path"],
        dense_top_k=args.dense_top_k,
        sparse_top_k=args.sparse_top_k,
        fusion_top_k=args.candidate_top_k,
        rrf_k=args.rrf_k,
    )
    by_sample: dict[str, list[RetrievedChunk]] = {}
    latency: dict[str, float] = {}
    for sample in samples:
        start = time.perf_counter()
        detail = hybrid.search(sample.question, top_k=args.candidate_top_k, return_details=True)
        latency[sample.sample_id] = (time.perf_counter() - start) * 1000.0
        by_sample[sample.sample_id] = [RetrievedChunk.from_result(item) for item in detail.results]
    return {"by_sample": by_sample, "latency": latency}


def _create_hybrid_search(
    settings: Settings,
    collection_name: str,
    bm25_path: str,
    dense_top_k: int,
    sparse_top_k: int,
    fusion_top_k: int,
    rrf_k: int,
) -> Any:
    import src.libs.embedding  # noqa: F401
    import src.libs.vector_store  # noqa: F401
    from src.core.query_engine.dense_retriever import create_dense_retriever
    from src.core.query_engine.fusion import RRFFusion
    from src.core.query_engine.hybrid_search import HybridSearch, HybridSearchConfig
    from src.core.query_engine.query_processor import QueryProcessor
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
    bm25_indexer = BM25Indexer(index_dir=str(Path(bm25_path).parent))
    sparse_retriever = create_sparse_retriever(
        settings=settings,
        bm25_indexer=bm25_indexer,
        vector_store=vector_store,
    )
    sparse_retriever.default_collection = collection_name
    return HybridSearch(
        settings=settings,
        query_processor=QueryProcessor(),
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=RRFFusion(k=rrf_k),
        config=HybridSearchConfig(
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            fusion_top_k=fusion_top_k,
            enable_dense=True,
            enable_sparse=True,
            parallel_retrieval=True,
        ),
    )


def _validate_models(
    model_names: Sequence[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    results: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    pairs = [("测试问题", "这是一段用于 rerank smoke test 的中文金融研报文本。")]
    device = args.device or ("cuda:0" if _cuda_available() else "cpu")
    for model_name in model_names:
        model_id = MODEL_IDS.get(model_name, _safe_id(model_name))
        started = time.perf_counter()
        row = {
            "model_id": model_id,
            "model_name": model_name,
            "provider": "cross_encoder",
            "status": "load_failed",
            "load_latency_ms": 0.0,
            "predict_latency_ms": 0.0,
            "device": device,
            "error_message": "",
        }
        try:
            model = _TransformersRerankModel(model_name, device=device)
            row["load_latency_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
            predict_started = time.perf_counter()
            scores = model.predict(pairs)
            _ = float(scores[0])
            row["predict_latency_ms"] = round((time.perf_counter() - predict_started) * 1000.0, 3)
            row["status"] = "available"
            loaded[model_id] = model
        except Exception as exc:
            row["load_latency_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
            row["status"] = "load_failed" if row["predict_latency_ms"] == 0.0 else "predict_failed"
            row["error_message"] = str(exc)
        results[model_id] = row
    return results, loaded


class _TransformersRerankModel:
    """Small local reranker wrapper that avoids a sentence-transformers dependency."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.torch = torch
        self.is_qwen = model_name == "Qwen/Qwen3-Reranker-0.6B"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        if self.is_qwen:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                padding_side="left",
                local_files_only=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                local_files_only=True,
            ).to(device).eval()
            self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
            self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
            self.max_length = 8192
            prefix = (
                "<|im_start|>system\n"
                "Judge whether the Document meets the requirements based on the Query and "
                "the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
                "<|im_end|>\n<|im_start|>user\n"
            )
            suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
            self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                torch_dtype=dtype,
                local_files_only=True,
            ).to(device).eval()
            self.max_length = 512

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = list(pairs[start : start + self.batch_size])
            if self.is_qwen:
                scores.extend(self._predict_qwen(batch))
            else:
                scores.extend(self._predict_sequence_classifier(batch))
        return scores

    def _predict_sequence_classifier(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        queries = [query for query, _ in pairs]
        docs = [doc for _, doc in pairs]
        inputs = self.tokenizer(
            queries,
            docs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
        if logits.ndim == 2 and logits.shape[1] > 1:
            values = logits[:, -1]
        else:
            values = logits.reshape(-1)
        return [float(item) for item in values.detach().cpu().tolist()]

    def _predict_qwen(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        task = "Given a web search query, retrieve relevant passages that answer the query"
        texts = [
            f"<Instruct>: {task}\n<Query>: {query}\n<Document>: {doc}"
            for query, doc in pairs
        ]
        inputs = self.tokenizer(
            texts,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
        )
        for idx, ids in enumerate(inputs["input_ids"]):
            inputs["input_ids"][idx] = self.prefix_tokens + ids + self.suffix_tokens
        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
        )
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with self.torch.no_grad():
            batch_scores = self.model(**inputs).logits[:, -1, :]
            true_vector = batch_scores[:, self.token_true_id]
            false_vector = batch_scores[:, self.token_false_id]
            batch_scores = self.torch.stack([false_vector, true_vector], dim=1)
            batch_scores = self.torch.nn.functional.log_softmax(batch_scores, dim=1)
            scores = batch_scores[:, 1].exp()
        return [float(item) for item in scores.detach().cpu().tolist()]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _run_rerank_group(
    args: argparse.Namespace,
    samples: Sequence[EvalSample],
    spec: Mapping[str, Any],
    experiment: str,
    model_id: str,
    model_name: str,
    model: Any,
    retrieval_cache: Mapping[str, Any],
    no_rerank_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    retrieved_by_sample: dict[str, list[RetrievedChunk]] = {}
    predictions: list[dict[str, Any]] = []
    badcases: list[dict[str, Any]] = []
    rescued: list[dict[str, Any]] = []
    damaged: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []
    fallback_count = 0
    score_tie_count = 0

    for sample in samples:
        candidates: list[RetrievedChunk] = retrieval_cache["by_sample"][sample.sample_id]
        retrieval_ms = retrieval_cache["latency"][sample.sample_id]
        candidate_rank = _rank_of(sample.filename, [c.source_filename for c in candidates])
        no_rerank_rank = _rank_of(sample.filename, [c.source_filename for c in candidates[: args.final_top_k]])
        candidate_dicts = [_candidate_dict(chunk) for chunk in candidates[: args.candidate_top_k]]
        rerank_started = time.perf_counter()
        try:
            pairs = [(sample.question, item["text"]) for item in candidate_dicts]
            scores = model.predict(pairs)
            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            scored = []
            for item, score in zip(candidate_dicts, scores):
                new_item = dict(item)
                new_item["rerank_score"] = float(score)
                scored.append(new_item)
            if len({round(item["rerank_score"], 8) for item in scored}) <= 1 and len(scored) > 1:
                score_tie_count += 1
            reranked_items = sorted(scored, key=lambda item: item["rerank_score"], reverse=True)
        except Exception:
            fallback_count += 1
            reranked_items = [
                {**item, "rerank_score": item["score"], "rerank_fallback": True}
                for item in candidate_dicts
            ]
        rerank_ms = (time.perf_counter() - rerank_started) * 1000.0
        top10_items = reranked_items[: args.final_top_k]
        top10_chunks = [_chunk_from_candidate(item) for item in top10_items]
        retrieved_by_sample[sample.sample_id] = top10_chunks

        rerank_rank = _rank_of(sample.filename, [c.source_filename for c in top10_chunks])
        no_hit = no_rerank_rank is not None
        rerank_hit = rerank_rank is not None
        pred = _prediction_record(
            experiment=experiment,
            spec=spec,
            model_id=model_id,
            sample=sample,
            candidates=candidates,
            reranked=top10_items,
            candidate_rank=candidate_rank,
            rerank_rank=rerank_rank,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )
        predictions.append(pred)
        latency_rows.append(
            {
                "experiment": experiment,
                "collection": spec["collection"],
                "loader": spec["loader"],
                "rerank_model_id": model_id,
                "sample_id": sample.sample_id,
                "retrieval_latency_ms": round(retrieval_ms, 3),
                "rerank_latency_ms": round(rerank_ms, 3),
                "total_latency_ms": round(retrieval_ms + rerank_ms, 3),
            }
        )

        label = _badcase_label(sample, candidates, top10_chunks, no_hit, rerank_hit)
        if label:
            badcases.append(_badcase_record(experiment, spec, model_id, sample, pred, label))
        if (not no_hit) and rerank_hit:
            rescued.append(_case_record(experiment, spec, model_id, sample, pred, "rescued"))
        if no_hit and (not rerank_hit):
            damaged.append(_case_record(experiment, spec, model_id, sample, pred, "damaged"))

    metrics = compute_retrieval_metrics(samples, retrieved_by_sample)
    candidate_recall = sum(
        1.0
        for sample in samples
        if _rank_of(
            sample.filename,
            [c.source_filename for c in retrieval_cache["by_sample"][sample.sample_id]],
        )
        is not None
    ) / len(samples)
    latencies = [row for row in latency_rows if row["experiment"] == experiment]
    rerank_lat = [float(row["rerank_latency_ms"]) for row in latencies]
    total_lat = [float(row["total_latency_ms"]) for row in latencies]
    retrieval_lat = [float(row["retrieval_latency_ms"]) for row in latencies]
    row = {
        "experiment": experiment,
        "collection": spec["collection"],
        "loader": spec["loader"],
        "retrieval_mode": "hybrid",
        "rerank_model_id": model_id,
        "rerank_model_name": model_name,
        "status": "completed",
        "sample_count": len(samples),
        "candidate_recall@30": round(candidate_recall, 6),
        **{key: round(value, 6) for key, value in metrics.items()},
        "rescued@10": len(rescued),
        "damaged@10": len(damaged),
        "rerank_fallback_count": fallback_count,
        "score_tie_count": score_tie_count,
        "oracle_lift_room@10": round(
            candidate_recall - float(no_rerank_metrics.get("filename_recall@10", 0.0)), 6
        ),
        "retrieval_avg_latency_ms": round(statistics.mean(retrieval_lat), 3),
        "rerank_avg_latency_ms": round(statistics.mean(rerank_lat), 3),
        "total_avg_latency_ms": round(statistics.mean(total_lat), 3),
        "rerank_p50_latency_ms": round(statistics.median(rerank_lat), 3),
        "rerank_p95_latency_ms": round(_percentile(rerank_lat, 95), 3),
        "rerank_max_latency_ms": round(max(rerank_lat), 3),
        "peak_memory_mb": "not_collected",
        "samples_per_second": round(1000.0 / statistics.mean(total_lat), 6),
    }
    return {
        "metrics": row,
        "predictions": predictions,
        "badcases": badcases,
        "rescued": rescued,
        "damaged": damaged,
        "latency_rows": latency_rows,
    }


def _candidate_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "score": chunk.score,
        "text": chunk.text,
        "content": chunk.text,
        "metadata": dict(chunk.metadata),
        "source_filename": chunk.source_filename,
    }


def _chunk_from_candidate(item: Mapping[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(item["chunk_id"]),
        score=float(item.get("rerank_score", item.get("score", 0.0))),
        text=str(item.get("text", "")),
        metadata=dict(item.get("metadata", {})),
    )


def _prediction_record(
    experiment: str,
    spec: Mapping[str, Any],
    model_id: str,
    sample: EvalSample,
    candidates: Sequence[RetrievedChunk],
    reranked: Sequence[Mapping[str, Any]],
    candidate_rank: int | None,
    rerank_rank: int | None,
    retrieval_ms: float,
    rerank_ms: float,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "sample_id": sample.sample_id,
        "collection": spec["collection"],
        "loader": spec["loader"],
        "rerank_model_id": model_id,
        "filename": sample.filename,
        "page": sample.page,
        "question": sample.question,
        "candidate_sources_top30": [c.source_filename for c in candidates],
        "candidate_chunk_ids_top30": [c.chunk_id for c in candidates],
        "candidate_scores_top30": [c.score for c in candidates],
        "reranked_sources_top10": [str(item.get("source_filename", "")) for item in reranked],
        "reranked_chunk_ids_top10": [str(item.get("chunk_id", "")) for item in reranked],
        "rerank_scores_top10": [float(item.get("rerank_score", 0.0)) for item in reranked],
        "gold_candidate_rank": candidate_rank,
        "gold_rerank_rank": rerank_rank,
        "hit@10": rerank_rank is not None,
        "latency_ms": {
            "retrieval": round(retrieval_ms, 3),
            "rerank": round(rerank_ms, 3),
            "total": round(retrieval_ms + rerank_ms, 3),
        },
    }


def _badcase_label(
    sample: EvalSample,
    candidates: Sequence[RetrievedChunk],
    reranked_top10: Sequence[RetrievedChunk],
    no_hit: bool,
    rerank_hit: bool,
) -> str | None:
    candidate_hit = _rank_of(sample.filename, [c.source_filename for c in candidates]) is not None
    if not candidate_hit:
        return "candidate_miss"
    if no_hit and not rerank_hit:
        return "rerank_damage"
    if not rerank_hit:
        return "rerank_ranking_error"
    correct_count = sum(1 for c in reranked_top10 if c.source_filename == sample.filename)
    if correct_count / max(1, len(reranked_top10)) < 0.2:
        return "context_noise"
    if _same_company_confusion(sample.filename, [c.source_filename for c in reranked_top10]):
        return "same_company_confusion"
    return None


def _same_company_confusion(gold: str, sources: Sequence[str]) -> bool:
    company = _company_key(gold)
    return bool(company) and any(_company_key(src) == company and src != gold for src in sources)


def _company_key(filename: str) -> str:
    base = Path(filename).name
    for sep in ("-", "－", "_"):
        if sep in base:
            return base.split(sep, 1)[0]
    return base[:4]


def _badcase_record(
    experiment: str,
    spec: Mapping[str, Any],
    model_id: str,
    sample: EvalSample,
    pred: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "collection": spec["collection"],
        "loader": spec["loader"],
        "rerank_model_id": model_id,
        "sample_id": sample.sample_id,
        "filename": sample.filename,
        "page": sample.page,
        "question": sample.question,
        "error_type": label,
        "candidate_sources_top30": pred["candidate_sources_top30"],
        "reranked_sources_top10": pred["reranked_sources_top10"],
        "gold_candidate_rank": pred["gold_candidate_rank"],
        "gold_rerank_rank": pred["gold_rerank_rank"],
    }


def _case_record(
    experiment: str,
    spec: Mapping[str, Any],
    model_id: str,
    sample: EvalSample,
    pred: Mapping[str, Any],
    case_type: str,
) -> dict[str, Any]:
    row = _badcase_record(experiment, spec, model_id, sample, pred, case_type)
    row["case_type"] = case_type
    return row


def _rank_of(filename: str, sources: Sequence[str]) -> int | None:
    for idx, source in enumerate(sources, start=1):
        if source == filename:
            return idx
    return None


def _read_baseline_metrics(collection_key: str) -> dict[str, Any]:
    path = (
        Path("results/aisumercamp_qwen3e06b_eval/retrieval_metrics.csv")
        if collection_key == "pdfloader"
        else Path("results/aisumercamp_qwen3e06b_mineru_eval/retrieval_metrics.csv")
    )
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("retrieval_mode") == "hybrid":
                return row
    return {}


def _no_rerank_row(
    spec: Mapping[str, Any],
    cache: Mapping[str, Any],
    samples: Sequence[EvalSample],
) -> dict[str, Any]:
    retrieved = {sample.sample_id: cache["by_sample"][sample.sample_id][:10] for sample in samples}
    metrics = compute_retrieval_metrics(samples, retrieved)
    return {
        "experiment": "P06B-H0" if spec["key"] == "pdfloader" else "M06B-H0",
        "collection": spec["collection"],
        "loader": spec["loader"],
        "retrieval_mode": "hybrid",
        "status": "completed",
        "sample_count": len(samples),
        **{key: round(value, 6) for key, value in metrics.items()},
    }


def _unavailable_row(
    experiment: str,
    spec: Mapping[str, Any],
    model_id: str,
    model_name: str,
    sample_count: int,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "collection": spec["collection"],
        "loader": spec["loader"],
        "retrieval_mode": "hybrid",
        "rerank_model_id": model_id,
        "rerank_model_name": model_name,
        "status": "model_unavailable",
        "sample_count": sample_count,
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lower = math.floor(k)
    upper = math.ceil(k)
    if lower == upper:
        return ordered[int(k)]
    return ordered[lower] * (upper - k) + ordered[upper] * (k - lower)


def _write_report(
    output_dir: Path,
    args: argparse.Namespace,
    samples: Sequence[EvalSample],
    validations: Mapping[str, Mapping[str, Any]],
    model_validation: Mapping[str, Mapping[str, Any]],
    rerank_rows: Sequence[Mapping[str, Any]],
    retrieval_rows: Sequence[Mapping[str, Any]],
    latency_rows: Sequence[Mapping[str, Any]],
    badcases: Sequence[Mapping[str, Any]],
    rescued: Sequence[Mapping[str, Any]],
    damaged: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
) -> None:
    best_pdf = _best_row(rerank_rows, "pdfloader")
    best_mineru = _best_row(rerank_rows, "mineru")
    best_global = max(
        [row for row in rerank_rows if row.get("status") == "completed"],
        key=lambda r: (float(r.get("filename_recall@10", 0)), float(r.get("mrr@10", 0))),
        default={},
    )
    lines = [
        "# AISumerCamp 双库 Rerank 评估报告",
        "",
        "## 1. Executive Summary",
        "",
        f"- PdfLoader index status: `{validations['pdfloader'].get('status')}`; MinerU index status: `{validations['mineru'].get('status')}`.",
        f"- Rerank 模型可用性：{_model_summary(model_validation)}。",
        f"- PdfLoader 最优组：`{best_pdf.get('experiment', 'N/A')}`，Recall@10={best_pdf.get('filename_recall@10', 'N/A')}，MRR@10={best_pdf.get('mrr@10', 'N/A')}。",
        f"- MinerU 最优组：`{best_mineru.get('experiment', 'N/A')}`，Recall@10={best_mineru.get('filename_recall@10', 'N/A')}，MRR@10={best_mineru.get('mrr@10', 'N/A')}。",
        f"- 全局最佳组合：`{best_global.get('experiment', 'N/A')}` / `{best_global.get('loader', 'N/A')}` / `{best_global.get('rerank_model_id', 'N/A')}`。",
        f"- rescued={len(rescued)}，damaged={len(damaged)}；剩余 badcase 中 candidate_miss={sum(1 for b in badcases if b.get('error_type') == 'candidate_miss')}。",
        "- 建议先基于最佳 rerank 组合进入下一轮 `--generate --judge`，同时继续分析 candidate_miss 与同公司多报告混淆。",
        "",
        "## 2. Experiment Setup",
        "",
        f"- dataset: `{args.train_path}`",
        f"- sample count: `{len(samples)}`",
        f"- branch: `{_git_branch()}`",
        f"- evaluation date: `{datetime.now().date().isoformat()}`",
        f"- output directory: `{output_dir}`",
        f"- snapshot directory: `{snapshot_manifest.get('snapshot_root')}`",
        f"- retriever parameters: dense_top_k={args.dense_top_k}, sparse_top_k={args.sparse_top_k}, fusion_top_k={args.candidate_top_k}, rrf_k={args.rrf_k}",
        f"- rerank candidate top-k: `{args.candidate_top_k}`; final top-k: `{args.final_top_k}`",
        "",
        "## 3. Read-only Index Validation",
        "",
        "> 本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。",
        "",
        _markdown_table(
            ["Index", "Status", "Chroma vectors", "BM25 docs", "Indexed PDFs", "Missing train", "Dimension"],
            [
                [
                    key,
                    val.get("status"),
                    val.get("chroma_count"),
                    val.get("bm25_num_docs"),
                    val.get("indexed_pdf_count"),
                    len(val.get("missing_train_filenames") or []),
                    val.get("embedding_dimension"),
                ]
                for key, val in validations.items()
            ],
        ),
        "",
        "## 4. Model Validation",
        "",
        _markdown_table(
            ["Model", "Status", "Load ms", "Predict ms", "Provider", "Device", "Error"],
            [
                [
                    row.get("model_id"),
                    row.get("status"),
                    row.get("load_latency_ms"),
                    row.get("predict_latency_ms"),
                    row.get("provider"),
                    row.get("device"),
                    row.get("error_message", ""),
                ]
                for row in model_validation.values()
            ],
        ),
        "",
        "## 5. Rerank Metrics",
        "",
        _metrics_table(rerank_rows),
        "",
        "## 6. Lift Over No-rerank Baseline",
        "",
        _lift_table(rerank_rows, retrieval_rows),
        "",
        "## 7. Latency and Cost",
        "",
        _latency_summary(rerank_rows),
        "",
        "## 8. Bad Case Analysis",
        "",
        _badcase_summary(badcases, rescued, damaged),
        "",
        "## 9. Recommendations",
        "",
        _recommendations(best_global, badcases, damaged),
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _best_row(rows: Sequence[Mapping[str, Any]], loader_key: str) -> Mapping[str, Any]:
    loader_name = "PdfLoader" if loader_key == "pdfloader" else "mineru_cached"
    candidates = [r for r in rows if r.get("loader") == loader_name and r.get("status") == "completed"]
    return max(
        candidates,
        key=lambda r: (float(r.get("filename_recall@10", 0)), float(r.get("mrr@10", 0))),
        default={},
    )


def _model_summary(model_validation: Mapping[str, Mapping[str, Any]]) -> str:
    return ", ".join(f"{mid}={row.get('status')}" for mid, row in model_validation.items())


def _metrics_table(rows: Sequence[Mapping[str, Any]]) -> str:
    return _markdown_table(
        [
            "Exp",
            "Loader",
            "Model",
            "CandR@30",
            "R@1",
            "R@3",
            "R@5",
            "R@10",
            "MRR@10",
            "nDCG@10",
            "CtxPrec@10",
            "rescued",
            "damaged",
        ],
        [
            [
                r.get("experiment"),
                r.get("loader"),
                r.get("rerank_model_id"),
                r.get("candidate_recall@30"),
                r.get("filename_recall@1"),
                r.get("filename_recall@3"),
                r.get("filename_recall@5"),
                r.get("filename_recall@10"),
                r.get("mrr@10"),
                r.get("ndcg@10"),
                r.get("context_precision@10"),
                r.get("rescued@10"),
                r.get("damaged@10"),
            ]
            for r in rows
        ],
    )


def _lift_table(
    rerank_rows: Sequence[Mapping[str, Any]],
    retrieval_rows: Sequence[Mapping[str, Any]],
) -> str:
    base_by_loader = {row.get("loader"): row for row in retrieval_rows}
    rows = []
    for row in rerank_rows:
        base = base_by_loader.get(row.get("loader"), {})
        if row.get("status") != "completed":
            continue
        rows.append(
            [
                row.get("experiment"),
                row.get("loader"),
                row.get("rerank_model_id"),
                round(float(row.get("filename_recall@10", 0)) - float(base.get("filename_recall@10", 0)), 6),
                round(float(row.get("mrr@10", 0)) - float(base.get("mrr@10", 0)), 6),
                round(float(row.get("ndcg@10", 0)) - float(base.get("ndcg@10", 0)), 6),
                round(
                    float(row.get("context_precision@10", 0))
                    - float(base.get("context_precision@10", 0)),
                    6,
                ),
                int(row.get("rescued@10", 0)) - int(row.get("damaged@10", 0)),
            ]
        )
    return _markdown_table(
        [
            "Exp",
            "Loader",
            "Model",
            "Delta R@10",
            "Delta MRR",
            "Delta nDCG",
            "Delta CtxPrec",
            "Rescued-Damaged",
        ],
        rows,
    )


def _latency_summary(rows: Sequence[Mapping[str, Any]]) -> str:
    return _markdown_table(
        ["Exp", "Model", "Loader", "Retrieval avg ms", "Rerank avg ms", "Total avg ms", "P95 rerank ms", "SPS"],
        [
            [
                r.get("experiment"),
                r.get("rerank_model_id"),
                r.get("loader"),
                r.get("retrieval_avg_latency_ms"),
                r.get("rerank_avg_latency_ms"),
                r.get("total_avg_latency_ms"),
                r.get("rerank_p95_latency_ms"),
                r.get("samples_per_second"),
            ]
            for r in rows
            if r.get("status") == "completed"
        ],
    )


def _badcase_summary(
    badcases: Sequence[Mapping[str, Any]],
    rescued: Sequence[Mapping[str, Any]],
    damaged: Sequence[Mapping[str, Any]],
) -> str:
    by_type = Counter(str(item.get("error_type")) for item in badcases)
    by_exp = Counter(str(item.get("experiment")) for item in badcases)
    by_file = Counter(str(item.get("filename")) for item in badcases)
    lines = [
        "按错误类型：",
        _markdown_table(["Error", "Count"], by_type.most_common()),
        "",
        "按实验组：",
        _markdown_table(["Experiment", "Count"], by_exp.most_common()),
        "",
        "高频失败文件 top-10：",
        _markdown_table(["Filename", "Count"], by_file.most_common(10)),
        "",
        _markdown_table(
            ["Case group", "No-rerank status", "Rerank status", "Count", "Interpretation"],
            [
                ["rescued", "miss", "hit", len(rescued), "rerank 有效修复"],
                ["damaged", "hit", "miss", len(damaged), "rerank 造成退化"],
            ],
        ),
        "",
        f"广联达相关 badcase: {sum(1 for b in badcases if '广联达' in str(b.get('filename')))}",
        f"千味央厨相关 badcase: {sum(1 for b in badcases if '千味央厨' in str(b.get('filename')))}",
    ]
    return "\n".join(lines)


def _recommendations(
    best_global: Mapping[str, Any],
    badcases: Sequence[Mapping[str, Any]],
    damaged: Sequence[Mapping[str, Any]],
) -> str:
    candidate_miss = sum(1 for b in badcases if b.get("error_type") == "candidate_miss")
    lines = [
        f"1. 默认推荐 `{best_global.get('loader')}` + `{best_global.get('rerank_model_id')}`，以当前 Recall@10/MRR 综合最优为准。",
        "2. 若该组合相对 no-rerank 明显提升，下一步运行生成和 LLM-as-judge。",
        f"3. candidate_miss={candidate_miss}，如果仍高，应优化 hybrid candidate pool、query rewrite 或 metadata filter。",
        f"4. damaged={len(damaged)}，如果退化明显，应考虑 score blending，而不是完全用 rerank score 覆盖原排序。",
        "5. 广联达/千味央厨等同公司多报告场景建议加入 filename/company/date-aware rerank 特征。",
    ]
    return "\n".join(lines)


def _markdown_table(headers: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def _write_invalid_report(output_dir: Path, validations: Mapping[str, Any]) -> None:
    (output_dir / "report.md").write_text(
        "# AISumerCamp 双库 Rerank 评估报告\n\n"
        f"Index validation failed: `{json.dumps(validations, ensure_ascii=False)}`\n",
        encoding="utf-8",
    )


def _write_rerank_experiment_config(
    args: argparse.Namespace,
    output_dir: Path,
    rerank_models: Sequence[str],
) -> None:
    data = {
        "candidate_top_k": args.candidate_top_k,
        "final_top_k": args.final_top_k,
        "dense_top_k": args.dense_top_k,
        "sparse_top_k": args.sparse_top_k,
        "rrf_k": args.rrf_k,
        "rerank_models": list(rerank_models),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
        "device_arg": args.device,
    }
    _write_json(output_dir / "configs" / "rerank_experiment.yaml", data)


def _safe_id(name: str) -> str:
    return name.lower().replace("/", "_").replace("-", "_").replace(".", "_")


def _git_branch() -> str:
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
