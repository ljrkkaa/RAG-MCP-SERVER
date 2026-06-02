from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.observability.evaluation.aisumercamp_eval import EvalSample, RetrievedChunk
from src.observability.evaluation.aisumercamp_e5large_metadata_rewrite_rerank_eval import (
    ExperimentConfig,
    _extract_aggregate_same_company_count,
    _extract_e5large_same_company_count,
    _is_local_base_url,
    _rewrite_policy_block_reason,
    build_blocked_summary_row,
    build_summary_row,
    classify_error_type,
    compute_delta_counts,
)


def test_compute_delta_counts_tracks_helped_and_hurt_samples() -> None:
    baseline = {
        "train-0001": {"gold_rank": None},
        "train-0002": {"gold_rank": 3},
        "train-0003": {"gold_rank": 5},
    }
    variant = {
        "train-0001": {"gold_rank": 4},
        "train-0002": {"gold_rank": None},
        "train-0003": {"gold_rank": 2},
    }

    counts = compute_delta_counts(baseline, variant)

    assert counts == {"helped": 2, "hurt": 1}


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {
                "gold_indexed": False,
                "doc_hit_rank": None,
                "candidate_hit_rank": None,
                "final_hit_rank": None,
                "fallback_global_chunk_search": False,
                "rewrite_hurt": False,
                "rerank_damaged": False,
                "metadata_missing": False,
                "same_company_confusion": False,
                "context_precision": 0.0,
            },
            "gold_not_indexed",
        ),
        (
            {
                "gold_indexed": True,
                "doc_hit_rank": None,
                "candidate_hit_rank": 4,
                "final_hit_rank": None,
                "fallback_global_chunk_search": False,
                "rewrite_hurt": False,
                "rerank_damaged": False,
                "metadata_missing": False,
                "same_company_confusion": False,
                "context_precision": 0.0,
            },
            "doc_stage_miss",
        ),
        (
            {
                "gold_indexed": True,
                "doc_hit_rank": 2,
                "candidate_hit_rank": None,
                "final_hit_rank": None,
                "fallback_global_chunk_search": False,
                "rewrite_hurt": False,
                "rerank_damaged": False,
                "metadata_missing": False,
                "same_company_confusion": False,
                "context_precision": 0.0,
            },
            "candidate_miss",
        ),
        (
            {
                "gold_indexed": True,
                "doc_hit_rank": 2,
                "candidate_hit_rank": 5,
                "final_hit_rank": None,
                "fallback_global_chunk_search": False,
                "rewrite_hurt": True,
                "rerank_damaged": False,
                "metadata_missing": False,
                "same_company_confusion": False,
                "context_precision": 0.0,
            },
            "rewrite_regression",
        ),
        (
            {
                "gold_indexed": True,
                "doc_hit_rank": 2,
                "candidate_hit_rank": 5,
                "final_hit_rank": None,
                "fallback_global_chunk_search": False,
                "rewrite_hurt": False,
                "rerank_damaged": True,
                "metadata_missing": False,
                "same_company_confusion": False,
                "context_precision": 0.0,
            },
            "rerank_damage",
        ),
        (
            {
                "gold_indexed": True,
                "doc_hit_rank": 2,
                "candidate_hit_rank": 5,
                "final_hit_rank": None,
                "fallback_global_chunk_search": False,
                "rewrite_hurt": False,
                "rerank_damaged": False,
                "metadata_missing": False,
                "same_company_confusion": True,
                "context_precision": 0.0,
            },
            "same_company_confusion",
        ),
        (
            {
                "gold_indexed": True,
                "doc_hit_rank": 2,
                "candidate_hit_rank": 5,
                "final_hit_rank": None,
                "fallback_global_chunk_search": True,
                "rewrite_hurt": False,
                "rerank_damaged": False,
                "metadata_missing": False,
                "same_company_confusion": False,
                "context_precision": 0.0,
            },
            "fallback_only_hit",
        ),
    ],
)
def test_classify_error_type_uses_expected_priority(
    kwargs: dict[str, object],
    expected: str,
) -> None:
    assert classify_error_type(**kwargs) == expected


def test_build_summary_row_combines_retrieval_and_diagnostic_metrics() -> None:
    samples = [
        EvalSample("train-0001", "gold.pdf", "1", "Q1", "A1"),
        EvalSample("train-0002", "other.pdf", "1", "Q2", "A2"),
    ]
    retrieved_by_sample = {
        "train-0001": [
            RetrievedChunk("c1", 0.9, "gold", {"source_path": "/x/gold.pdf"}),
            RetrievedChunk("c2", 0.8, "noise", {"source_path": "/x/noise.pdf"}),
        ],
        "train-0002": [
            RetrievedChunk("c3", 0.9, "noise", {"source_path": "/x/noise.pdf"}),
        ],
    }
    prediction_rows = [
        {
            "sample_id": "train-0001",
            "doc_hit_rank": 1,
            "candidate_hit_rank": 1,
            "rewrite_applied": True,
            "rewrite_helped": True,
            "rewrite_hurt": False,
            "rerank_rescued": False,
            "rerank_damaged": False,
            "fallback_global_chunk_search": False,
            "same_company_confusion": False,
            "metadata_filters_applied": True,
            "latency_ms": {
                "rewrite": 10.0,
                "doc_stage": 20.0,
                "retrieval": 30.0,
                "rerank": 40.0,
                "total": 50.0,
            },
        },
        {
            "sample_id": "train-0002",
            "doc_hit_rank": None,
            "candidate_hit_rank": None,
            "rewrite_applied": False,
            "rewrite_helped": False,
            "rewrite_hurt": True,
            "rerank_rescued": True,
            "rerank_damaged": False,
            "fallback_global_chunk_search": True,
            "same_company_confusion": True,
            "metadata_filters_applied": False,
            "latency_ms": {
                "rewrite": 0.0,
                "doc_stage": 25.0,
                "retrieval": 35.0,
                "rerank": 45.0,
                "total": 55.0,
            },
        },
    ]

    row = build_summary_row(
        experiment="E5M-H4",
        samples=samples,
        retrieved_by_sample=retrieved_by_sample,
        prediction_rows=prediction_rows,
        doc_retrieved_by_sample={
            "train-0001": [RetrievedChunk("d1", 0.9, "doc", {"source_path": "/x/gold.pdf"})],
            "train-0002": [RetrievedChunk("d2", 0.9, "doc", {"source_path": "/x/noise.pdf"})],
        },
    )

    assert row["experiment"] == "E5M-H4"
    assert row["sample_count"] == 2
    assert row["filename_recall@1"] == pytest.approx(0.5)
    assert row["doc_stage_recall@10"] == pytest.approx(0.5)
    assert row["candidate_recall@30"] == pytest.approx(0.5)
    assert row["rewrite_trigger_rate"] == pytest.approx(0.5)
    assert row["rewrite_helped_count"] == 1
    assert row["rewrite_hurt_count"] == 1
    assert row["rerank_rescued@10"] == 1
    assert row["rerank_damaged@10"] == 0
    assert row["global_fallback_count"] == 1
    assert row["same_company_confusion_count"] == 1
    assert row["metadata_filter_applied_count"] == 1
    assert row["rewrite_p50_latency_ms"] == pytest.approx(5.0)
    assert row["total_max_latency_ms"] == pytest.approx(55.0)


def test_build_blocked_summary_row_uses_na_placeholders() -> None:
    row = build_blocked_summary_row(
        experiment="E5M-H2",
        sample_count=118,
        blocked_reason="blocked",
    )

    assert row["experiment"] == "E5M-H2"
    assert row["status"] == "blocked_policy"
    assert row["sample_count"] == 118
    assert row["filename_recall@10"] == "N/A"
    assert row["blocked_reason"] == "blocked"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:11434", True),
        ("http://127.0.0.1:11436", True),
        ("https://dashscope.aliyuncs.com/compatible-mode/v1", False),
    ],
)
def test_is_local_base_url_recognizes_local_hosts(url: str, expected: bool) -> None:
    assert _is_local_base_url(url) is expected


def test_rewrite_policy_block_reason_blocks_non_local_rewrite_endpoint() -> None:
    settings = SimpleNamespace(
        query_rewrite=SimpleNamespace(
            provider="openai",
            model="qwen-plus",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    )

    reason = _rewrite_policy_block_reason(
        settings,
        ExperimentConfig("E5M-H2", rewrite_enabled=True, hierarchy_enabled=False, rerank_enabled=False),
    )

    assert reason is not None
    assert "non-local service" in reason
    assert "qwen-plus" in reason


def test_extract_same_company_counts_from_existing_report_shapes() -> None:
    e5large_report = "| Hybrid | 16 | 10 | 26 |"
    rerank_report = "| same_company_confusion | 145 |"

    assert _extract_e5large_same_company_count(e5large_report) == 26
    assert _extract_aggregate_same_company_count(rerank_report) == 145
