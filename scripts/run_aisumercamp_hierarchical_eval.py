#!/usr/bin/env python
"""Run AISumerCamp hierarchical retrieval evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="config/experiments/aisumercamp_qwen3e06b_mineru.yaml",
        help="Hierarchical retrieval config path.",
    )
    parser.add_argument(
        "--train-path",
        default="AISumerCamp_multiModal_RAG/datas/train.json",
        help="AISumerCamp train.json path.",
    )
    parser.add_argument(
        "--pdf-root",
        default="AISumerCamp_multiModal_RAG/datas/财报数据库",
        help="Directory containing source PDFs.",
    )
    parser.add_argument(
        "--doc-collection",
        default="aisumercamp_docs",
        help="Document-profile Chroma collection.",
    )
    parser.add_argument(
        "--chunk-collection",
        default="aisumercamp_hierarchical_20260517",
        help="Chunk-level Chroma collection.",
    )
    parser.add_argument(
        "--bm25-path",
        default="data/db/bm25/aisumercamp_hierarchical_20260517/aisumercamp_hierarchical_20260517_bm25.json",
        help="Chunk-level BM25 JSON path.",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "doc-only", "hierarchical-hybrid", "flat-hybrid", "hierarchical-generate"],
        default="all",
        help="Experiment mode.",
    )
    parser.add_argument("--doc-top-k", type=int, default=10)
    parser.add_argument("--dense-top-k", type=int, default=50)
    parser.add_argument("--sparse-top-k", type=int, default=50)
    parser.add_argument("--fusion-top-k", type=int, default=30)
    parser.add_argument("--final-top-k", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        default="results/aisumercamp_hierarchical_20260517_eval",
        help="Directory for output artifacts.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from src.observability.evaluation.aisumercamp_hierarchical_eval import (
            AISumerCampHierarchicalEvaluator,
        )

        evaluator = AISumerCampHierarchicalEvaluator(
            config_path=args.config,
            train_path=args.train_path,
            pdf_root=args.pdf_root,
            output_dir=args.output_dir,
            doc_collection=args.doc_collection,
            chunk_collection=args.chunk_collection,
            bm25_path=args.bm25_path,
        )
        result = evaluator.run(
            mode=args.mode,
            doc_top_k=args.doc_top_k,
            dense_top_k=args.dense_top_k,
            sparse_top_k=args.sparse_top_k,
            fusion_top_k=args.fusion_top_k,
            final_top_k=args.final_top_k,
        )
    except Exception as exc:
        print(f"Hierarchical evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(f"status={result['status']}")
    print(f"output_dir={result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
