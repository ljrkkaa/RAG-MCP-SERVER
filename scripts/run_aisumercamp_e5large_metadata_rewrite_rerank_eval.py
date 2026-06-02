#!/usr/bin/env python
"""Run AISumerCamp E5 metadata/rewrite/rerank ablation evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.observability.evaluation.aisumercamp_e5large_metadata_rewrite_rerank_eval import (
    AISumerCampE5MetadataRewriteRerankEvaluator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="config/experiments/aisumercamp_e5large_metadata_rewrite_rerank.yaml",
    )
    parser.add_argument(
        "--train-path",
        default="AISumerCamp_multiModal_RAG/datas/train.json",
    )
    parser.add_argument(
        "--pdf-root",
        default="AISumerCamp_multiModal_RAG/datas/财报数据库",
    )
    parser.add_argument(
        "--output-dir",
        default="results/aisumercamp_e5large_metadata_rewrite_rerank_eval",
    )
    parser.add_argument(
        "--collection",
        default="aisumercamp_e5large_metadata_rewrite_rerank_v1",
    )
    parser.add_argument(
        "--doc-collection",
        default="aisumercamp_docs_e5_meta_rewrite_rerank_v1",
    )
    parser.add_argument(
        "--bm25-path",
        default=(
            "data/db/bm25/aisumercamp_e5large_metadata_rewrite_rerank_v1/"
            "aisumercamp_e5large_metadata_rewrite_rerank_v1_bm25.json"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = AISumerCampE5MetadataRewriteRerankEvaluator(
        config_path=Path(args.config),
        train_path=Path(args.train_path),
        pdf_root=Path(args.pdf_root),
        output_dir=Path(args.output_dir),
        collection=args.collection,
        doc_collection=args.doc_collection,
        bm25_path=Path(args.bm25_path),
    ).run()
    print(
        f"status={result.get('status', 'unknown')} "
        f"output_dir={result.get('output_dir', args.output_dir)}"
    )
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
