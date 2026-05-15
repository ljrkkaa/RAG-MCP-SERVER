#!/usr/bin/env python
"""Run the AISumerCamp qwen3-embedding:0.6B evaluation plan."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate AISumerCamp train.json against an existing qwen3e06b index."
    )
    parser.add_argument(
        "--config",
        default="config/experiments/aisumercamp_qwen3e06b.yaml",
        help="Retrieval/index config path.",
    )
    parser.add_argument(
        "--llm-config",
        default="config/settings.yaml",
        help="LLM config used for generation and LLM-as-judge.",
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
        "--output-dir",
        default="results/aisumercamp_qwen3e06b_eval",
        help="Directory for evaluation artifacts.",
    )
    parser.add_argument(
        "--bm25-path",
        default="data/db/bm25/aisumercamp_qwen3e06b/aisumercamp_qwen3e06b_bm25.json",
        help="BM25 JSON index path.",
    )
    parser.add_argument(
        "--collection",
        default="aisumercamp_qwen3e06b",
        help="Existing Chroma collection name.",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Run A06B-G1 generation after retrieval.",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Run LLM-as-judge for generated answers. Implies --generate.",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Dotenv file to load before generation/judge.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from src.observability.evaluation.aisumercamp_eval import (
            AISumerCampEvaluator,
            load_env_file,
        )

        if args.generate or args.judge:
            load_env_file(args.env_file)

        evaluator = AISumerCampEvaluator(
            config_path=args.config,
            llm_config_path=args.llm_config,
            train_path=args.train_path,
            pdf_root=args.pdf_root,
            output_dir=args.output_dir,
            bm25_path=args.bm25_path,
            collection_name=args.collection,
        )
        result = evaluator.run(
            retrieval_only=not (args.generate or args.judge),
            generate=args.generate or args.judge,
            judge=args.judge,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(f"status={result['status']}")
    print(f"output_dir={result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

