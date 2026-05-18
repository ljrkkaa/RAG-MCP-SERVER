from pathlib import Path

from src.observability.evaluation.aisumercamp_eval import EvalSample, RetrievedChunk
from src.observability.evaluation.aisumercamp_hierarchical_eval import (
    AISumerCampHierarchicalEvaluator,
    classify_hierarchical_error_type,
    compute_doc_retrieval_metrics,
)


def test_compute_doc_retrieval_metrics_uses_filename_hits() -> None:
    samples = [
        EvalSample("train-0001", "gold.pdf", "1", "Q1", "A1"),
        EvalSample("train-0002", "other.pdf", "1", "Q2", "A2"),
    ]
    retrieved = {
        "train-0001": [
            RetrievedChunk("d1", 0.9, "wrong", {"file_name": "noise_origin.pdf"}),
            RetrievedChunk("d2", 0.8, "gold", {"file_name": "gold_origin.pdf"}),
        ],
        "train-0002": [
            RetrievedChunk("d3", 0.9, "other", {"file_name": "other_origin.pdf"}),
        ],
    }

    metrics = compute_doc_retrieval_metrics(samples, retrieved)

    assert metrics["doc_recall@1"] == 0.5
    assert metrics["doc_recall@3"] == 1.0
    assert metrics["doc_mrr@10"] == 0.75


def test_classify_hierarchical_error_type_distinguishes_stage_failures() -> None:
    assert classify_hierarchical_error_type(doc_hit_rank=None, chunk_hit_rank=None, flat_hit_rank=4) == (
        "doc_stage_miss"
    )
    assert classify_hierarchical_error_type(doc_hit_rank=2, chunk_hit_rank=None, flat_hit_rank=None) == (
        "chunk_stage_miss"
    )
    assert classify_hierarchical_error_type(doc_hit_rank=2, chunk_hit_rank=None, flat_hit_rank=3) == (
        "filter_damage"
    )


class BoolHostileEmbeddings(list):
    def __bool__(self) -> bool:
        raise ValueError("truth value is ambiguous")


class FakeDocCollection:
    def count(self) -> int:
        return 1

    def get(self, **kwargs):
        return {
            "ids": ["doc_1"],
            "metadatas": [
                {
                    "file_name": "gold_origin.pdf",
                    "document_title": "gold",
                    "abstract": "摘要",
                    "key_metrics": "指标",
                    "profile_version": "filename_ollama_v1",
                }
            ],
            "embeddings": BoolHostileEmbeddings([[0.0] * 1024]),
        }


def test_doc_validation_handles_numpy_like_embeddings(monkeypatch) -> None:
    evaluator = AISumerCampHierarchicalEvaluator(
        config_path="config/experiments/aisumercamp_qwen3e06b_mineru.yaml",
        train_path="AISumerCamp_multiModal_RAG/datas/train.json",
        pdf_root=Path("AISumerCamp_multiModal_RAG/datas/财报数据库"),
        output_dir=Path("results/test_hier_eval"),
    )
    monkeypatch.setattr(evaluator, "_open_collection", lambda _: FakeDocCollection())

    result = evaluator._validate_doc_collection([EvalSample("train-0001", "gold.pdf", "1", "Q", "A")])

    assert result["status"] == "valid"
    assert result["embedding_dimension"] == 1024
