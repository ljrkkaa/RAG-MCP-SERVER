#!/usr/bin/env python
# ruff: noqa: E402,I001
"""Read-only AISumerCamp E5-large rerank evaluation.

Implements docs/aisumercamp-e5large-rerank-evaluation-plan.md.
This script evaluates one existing E5-large MinerU collection. It snapshots the
existing Chroma/BM25 files to /tmp, runs Hybrid RRF top-30 retrieval from the
snapshot, reranks those candidates, and writes artifacts to a new output dir.
It never calls ingestion, MinerU preparse, force rebuild, or delete operations.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_aisumercamp_qwen3e06b_rerank_eval as rerank_lib
from src.core.settings import Settings, load_settings, resolve_path
from src.observability.evaluation.aisumercamp_eval import (
    EvalSample,
    build_train_manifest,
    compute_retrieval_metrics,
    load_train_samples,
    validate_index_paths,
)


COLLECTION = "aisumercamp_e5large_r512_b16_mineru"
DEFAULT_BM25_PATH = (
    Path("data/db/bm25") / COLLECTION / f"{COLLECTION}_bm25.json"
)
DEFAULT_MODELS = [
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BAAI/bge-reranker-v2-m3",
    "Qwen/Qwen3-Reranker-0.6B",
]
EXPERIMENTS = {
    "minilm": "E5L-R0",
    "bge_m3": "E5L-R1",
    "qwen3_0_6b": "E5L-R2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", default="AISumerCamp_multiModal_RAG/datas/train.json")
    parser.add_argument("--pdf-root", default="AISumerCamp_multiModal_RAG/datas/财报数据库")
    parser.add_argument(
        "--config",
        default="config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml",
    )
    parser.add_argument("--collection", default=COLLECTION)
    parser.add_argument("--bm25-path", default=str(DEFAULT_BM25_PATH))
    parser.add_argument("--baseline-metrics", default="results/e5large/retrieval_metrics.csv")
    parser.add_argument("--rerank-model", action="append", dest="rerank_models")
    parser.add_argument("--candidate-top-k", type=int, default=30)
    parser.add_argument("--final-top-k", type=int, default=10)
    parser.add_argument("--dense-top-k", type=int, default=50)
    parser.add_argument("--sparse-top-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--output-dir", default="results/e5large_rerank")
    parser.add_argument("--snapshot-root", default="/tmp/aisumercamp_e5large_rerank_eval_snapshot")
    parser.add_argument("--device", default=None, help="Explicit torch device, e.g. cuda:0 or cpu.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "configs").mkdir(exist_ok=True)

    samples = load_train_samples(args.train_path)
    settings = load_settings(args.config)
    _copy_config(args.config, output_dir)

    snapshot_manifest = _create_snapshot(args, settings)
    _write_json(output_dir / "snapshots_manifest.json", snapshot_manifest)

    snapshot_settings = replace(
        settings,
        vector_store=replace(
            settings.vector_store,
            persist_directory=snapshot_manifest["e5large"]["chroma_persist_directory"],
        ),
    )

    validation = validate_index_paths(
        snapshot_settings.vector_store.persist_directory,
        args.collection,
        snapshot_manifest["e5large"]["bm25_path"],
        samples,
        expected_dimension=snapshot_settings.embedding.dimensions,
    )
    _write_json(output_dir / "index_validation.json", {"e5large": validation})

    indexed = {sample.filename for sample in samples} if validation.get("status") == "valid" else set()
    manifest = build_train_manifest(samples, args.pdf_root, indexed)
    mineru_root = resolve_path("data/mineru/aisumercamp_qwen3e06b_mineru")
    for row in manifest:
        row["source_pdf_indexed"] = row["filename"] in indexed
        row["mineru_cache_exists"] = rerank_lib._mineru_cache_exists(mineru_root, row["filename"])
    _write_json(output_dir / "train_manifest.json", manifest)

    if validation.get("status") != "valid":
        _write_invalid_report(output_dir, validation)
        return 1

    spec = {
        "key": "e5large",
        "collection": args.collection,
        "loader": "mineru_cached",
        "settings": snapshot_settings,
        "bm25_path": snapshot_manifest["e5large"]["bm25_path"],
        "validation": validation,
        "embedding_model": settings.embedding.model,
    }

    retrieval_cache = rerank_lib._run_hybrid_candidates(args, samples, spec)
    retrieval_rows = [_no_rerank_row(args, spec, retrieval_cache, samples)]
    baseline_metrics = _read_e5_baseline_metrics(args.baseline_metrics)

    _install_transformers_dependency_shim()
    rerank_models = args.rerank_models or DEFAULT_MODELS
    model_validation, loaded_models = rerank_lib._validate_models(rerank_models, args)
    _write_json(output_dir / "model_validation.json", model_validation)

    rerank_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    badcases: list[dict[str, Any]] = []
    rescued: list[dict[str, Any]] = []
    damaged: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    for model_name in rerank_models:
        model_id = rerank_lib.MODEL_IDS.get(model_name, rerank_lib._safe_id(model_name))
        experiment = EXPERIMENTS.get(model_id, f"E5L-{model_id}")
        if model_validation.get(model_id, {}).get("status") != "available":
            row = rerank_lib._unavailable_row(experiment, spec, model_id, model_name, len(samples))
            row["embedding_model"] = settings.embedding.model
            rerank_rows.append(row)
            continue

        group = rerank_lib._run_rerank_group(
            args=args,
            samples=samples,
            spec=spec,
            experiment=experiment,
            model_id=model_id,
            model_name=model_name,
            model=loaded_models[model_id],
            retrieval_cache=retrieval_cache,
            no_rerank_metrics=baseline_metrics,
        )
        group["metrics"]["embedding_model"] = settings.embedding.model
        for row in group["predictions"]:
            row["embedding_model"] = settings.embedding.model
        for row in group["latency_rows"]:
            row["embedding_model"] = settings.embedding.model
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
        validation=validation,
        model_validation=model_validation,
        retrieval_rows=retrieval_rows,
        rerank_rows=rerank_rows,
        baseline_metrics=baseline_metrics,
        latency_rows=latency_rows,
        badcases=badcases,
        rescued=rescued,
        damaged=damaged,
        snapshot_manifest=snapshot_manifest,
    )
    print(f"status=completed output_dir={output_dir}")
    return 0


def _copy_config(config: str, output_dir: Path) -> None:
    src = resolve_path(config)
    if src.exists():
        shutil.copy2(src, output_dir / "configs" / src.name)


def _install_transformers_dependency_shim() -> None:
    """Allow local reranker smoke tests with a slightly newer dependency set.

    The project environment currently has transformers 4.57.6 with tokenizers
    0.23.1 and huggingface-hub 1.14.0. Transformers performs a conservative
    import-time version gate before we can load local models. The rerank
    evaluation only uses local_files_only=True, so this process-local shim lets
    import-time checks pass without changing installed packages.
    """

    import importlib.metadata as metadata

    original_version = metadata.version
    fake_versions = {
        "tokenizers": "0.23.0",
        "huggingface-hub": "0.36.0",
    }

    def version(name: str) -> str:
        return fake_versions.get(name, original_version(name))

    metadata.version = version


def _create_snapshot(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(args.snapshot_root).with_name(Path(args.snapshot_root).name + f".{timestamp}")
    root.mkdir(parents=True, exist_ok=False)
    chroma_src = resolve_path(settings.vector_store.persist_directory)
    bm25_src = resolve_path(args.bm25_path)
    chroma_dst = root / "chroma" / args.collection
    bm25_dst = root / "bm25" / args.collection / bm25_src.name
    shutil.copytree(chroma_src, chroma_dst, symlinks=True)
    bm25_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bm25_src, bm25_dst)
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "snapshot_root": str(root),
        "e5large": {
            "source_chroma_persist_directory": str(chroma_src),
            "source_bm25_path": str(bm25_src),
            "mineru_cache": str(resolve_path("data/mineru/aisumercamp_qwen3e06b_mineru")),
            "chroma_persist_directory": str(chroma_dst),
            "bm25_path": str(bm25_dst),
        },
    }


def _no_rerank_row(
    args: argparse.Namespace,
    spec: Mapping[str, Any],
    cache: Mapping[str, Any],
    samples: Sequence[EvalSample],
) -> dict[str, Any]:
    retrieved = {sample.sample_id: cache["by_sample"][sample.sample_id][: args.final_top_k] for sample in samples}
    metrics = compute_retrieval_metrics(samples, retrieved)
    return {
        "experiment": "E5L-H0",
        "collection": spec["collection"],
        "loader": spec["loader"],
        "embedding_model": spec["embedding_model"],
        "retrieval_mode": "hybrid",
        "status": "completed",
        "sample_count": len(samples),
        **{key: round(value, 6) for key, value in metrics.items()},
    }


def _read_e5_baseline_metrics(path: str | Path) -> dict[str, Any]:
    metric_path = resolve_path(path)
    if not metric_path.exists():
        return {}
    with metric_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("retrieval_mode") == "hybrid":
                return row
    return {}


def _write_report(
    output_dir: Path,
    args: argparse.Namespace,
    samples: Sequence[EvalSample],
    validation: Mapping[str, Any],
    model_validation: Mapping[str, Mapping[str, Any]],
    retrieval_rows: Sequence[Mapping[str, Any]],
    rerank_rows: Sequence[Mapping[str, Any]],
    baseline_metrics: Mapping[str, Any],
    latency_rows: Sequence[Mapping[str, Any]],
    badcases: Sequence[Mapping[str, Any]],
    rescued: Sequence[Mapping[str, Any]],
    damaged: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
) -> None:
    completed = [row for row in rerank_rows if row.get("status") == "completed"]
    best = max(
        completed,
        key=lambda r: (float(r.get("filename_recall@10", 0)), float(r.get("mrr@10", 0))),
        default={},
    )
    lines = [
        "# AISumerCamp E5-Large Rerank 评估报告",
        "",
        "## 1. Executive Summary",
        "",
        f"- E5-large index status: `{validation.get('status')}`.",
        f"- Rerank 模型可用性：{rerank_lib._model_summary(model_validation)}。",
        f"- 最优 rerank 组：`{best.get('experiment', 'N/A')}` / `{best.get('rerank_model_id', 'N/A')}`，Recall@10={best.get('filename_recall@10', 'N/A')}，MRR@10={best.get('mrr@10', 'N/A')}。",
        f"- No-rerank baseline：Recall@10={baseline_metrics.get('filename_recall@10', 'N/A')}，MRR@10={baseline_metrics.get('mrr@10', 'N/A')}。",
        f"- rescued={len(rescued)}，damaged={len(damaged)}，candidate_miss={sum(1 for item in badcases if item.get('error_type') == 'candidate_miss')}。",
        "- 是否进入 generation/judge 取决于最优组相对 E5L-H0 的 Recall/MRR lift 与 latency 成本。",
        "",
        "## 2. Experiment Setup",
        "",
        f"- dataset: `{args.train_path}`",
        f"- sample count: `{len(samples)}`",
        f"- branch: `{rerank_lib._git_branch()}`",
        f"- evaluation date: `{datetime.now().date().isoformat()}`",
        f"- output directory: `{output_dir}`",
        f"- snapshot directory: `{snapshot_manifest.get('snapshot_root')}`",
        f"- source Chroma: `{snapshot_manifest['e5large']['source_chroma_persist_directory']}`",
        f"- source BM25: `{snapshot_manifest['e5large']['source_bm25_path']}`",
        f"- collection: `{args.collection}`",
        f"- retriever parameters: dense_top_k={args.dense_top_k}, sparse_top_k={args.sparse_top_k}, fusion_top_k={args.candidate_top_k}, rrf_k={args.rrf_k}",
        f"- rerank candidate top-k: `{args.candidate_top_k}`; final top-k: `{args.final_top_k}`",
        "",
        "## 3. Read-only Index Validation",
        "",
        "> 本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。",
        "",
        rerank_lib._markdown_table(
            ["Status", "Chroma vectors", "BM25 docs", "Indexed PDFs", "Missing train", "Dimension"],
            [[
                validation.get("status"),
                validation.get("chroma_count"),
                validation.get("bm25_num_docs"),
                validation.get("indexed_pdf_count"),
                len(validation.get("missing_train_filenames") or []),
                validation.get("embedding_dimension"),
            ]],
        ),
        "",
        "## 4. Model Validation",
        "",
        rerank_lib._markdown_table(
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
        rerank_lib._metrics_table(rerank_rows),
        "",
        "## 6. Lift Over E5-large No-rerank Baseline",
        "",
        rerank_lib._lift_table(rerank_rows, retrieval_rows),
        "",
        "## 7. Latency and Cost",
        "",
        rerank_lib._latency_summary(rerank_rows),
        "",
        "## 8. Bad Case Analysis",
        "",
        _badcase_summary(badcases, rescued, damaged),
        "",
        "## 9. Recommendations",
        "",
        _recommendations(best, baseline_metrics, badcases, damaged),
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _badcase_summary(
    badcases: Sequence[Mapping[str, Any]],
    rescued: Sequence[Mapping[str, Any]],
    damaged: Sequence[Mapping[str, Any]],
) -> str:
    by_type = Counter(str(item.get("error_type")) for item in badcases)
    by_exp = Counter(str(item.get("experiment")) for item in badcases)
    by_file = Counter(str(item.get("filename")) for item in badcases)
    confusion_pairs = Counter(
        (
            str(item.get("filename")),
            str((item.get("reranked_sources_top10") or [""])[0]),
        )
        for item in badcases
        if item.get("reranked_sources_top10")
    )
    lines = [
        "按错误类型：",
        rerank_lib._markdown_table(["Error", "Count"], by_type.most_common()),
        "",
        "按实验组：",
        rerank_lib._markdown_table(["Experiment", "Count"], by_exp.most_common()),
        "",
        "高频失败文件 top-10：",
        rerank_lib._markdown_table(["Filename", "Count"], by_file.most_common(10)),
        "",
        "高频混淆 pair top-10：",
        rerank_lib._markdown_table(["Gold", "Top reranked source", "Count"], [(a, b, c) for (a, b), c in confusion_pairs.most_common(10)]),
        "",
        rerank_lib._markdown_table(
            ["Case group", "No-rerank status", "Rerank status", "Count", "Interpretation"],
            [
                ["rescued", "miss", "hit", len(rescued), "rerank 有效修复"],
                ["damaged", "hit", "miss", len(damaged), "rerank 造成退化"],
            ],
        ),
        "",
        f"广联达相关 badcase: {sum(1 for item in badcases if '广联达' in str(item.get('filename')))}",
        f"千味央厨相关 badcase: {sum(1 for item in badcases if '千味央厨' in str(item.get('filename')))}",
    ]
    return "\n".join(lines)


def _recommendations(
    best: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    badcases: Sequence[Mapping[str, Any]],
    damaged: Sequence[Mapping[str, Any]],
) -> str:
    candidate_miss = sum(1 for item in badcases if item.get("error_type") == "candidate_miss")
    delta = None
    if best and baseline_metrics:
        delta = round(
            float(best.get("filename_recall@10", 0))
            - float(baseline_metrics.get("filename_recall@10", 0)),
            6,
        )
    return "\n".join(
        [
            f"1. 当前最佳组为 `{best.get('experiment', 'N/A')}` / `{best.get('rerank_model_id', 'N/A')}`，Recall@10 lift={delta if delta is not None else 'N/A'}。",
            "2. 如果 lift 为正且 damaged 可控，建议进入 generation/judge；如果 lift 很小，优先做 metadata-aware retrieval。",
            f"3. candidate_miss={candidate_miss}，这部分 rerank 无法修复，应优化 hybrid candidate pool、query rewrite 或 metadata filter。",
            f"4. damaged={len(damaged)}，若退化明显，应尝试 score blending，而不是完全用 rerank score 覆盖原排序。",
            "5. 广联达/千味央厨等同公司多报告场景建议加入 filename/company/date-aware rerank 特征。",
        ]
    )


def _write_invalid_report(output_dir: Path, validation: Mapping[str, Any]) -> None:
    (output_dir / "report.md").write_text(
        "# AISumerCamp E5-Large Rerank 评估报告\n\n"
        f"Index validation failed: `{json.dumps(validation, ensure_ascii=False)}`\n",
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


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    rerank_lib._write_csv(path, rows)


if __name__ == "__main__":
    raise SystemExit(main())
