"""Focused tests for metadata-aware blending in CoreReranker."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.core.query_engine.reranker import CoreReranker, RerankConfig
from src.core.types import RetrievalResult
from src.libs.reranker.base_reranker import BaseReranker


class BlendFakeReranker(BaseReranker):
    """Return deterministic rerank scores for two candidates."""

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        score_map = {
            "mismatch": 0.92,
            "match": 0.73,
        }
        reranked = []
        for candidate in candidates:
            candidate_copy = candidate.copy()
            candidate_copy["rerank_score"] = score_map[candidate["id"]]
            reranked.append(candidate_copy)
        reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        return reranked


class MockSettings:
    """Tiny settings stub for CoreReranker."""

    def __init__(self):
        self.rerank = type(
            "RerankSettingsStub",
            (),
            {
                "enabled": True,
                "provider": "llm",
                "model": "mock-reranker",
                "top_k": 5,
                "score_blend": True,
                "retrieval_weight": 0.15,
                "rerank_weight": 0.25,
                "metadata_weight": 0.60,
            },
        )()


def test_rerank_metadata_blend_can_outweigh_raw_rerank_order():
    settings = MockSettings()
    reranker = CoreReranker(
        settings=settings,
        reranker=BlendFakeReranker(),
        config=RerankConfig(
            enabled=True,
            top_k=5,
            score_blend=True,
            retrieval_weight=0.15,
            rerank_weight=0.25,
            metadata_weight=0.60,
        ),
    )
    results = [
        RetrievalResult(
            chunk_id="mismatch",
            score=0.95,
            text="非目标公司的概览。",
            metadata={
                "source_path": "other.pdf",
                "company_name": "其他公司",
                "report_date": "2023-12-31",
                "section_title": "公司概览",
            },
        ),
        RetrievalResult(
            chunk_id="match",
            score=0.72,
            text="广联达盈利预测章节。",
            metadata={
                "source_path": "target.pdf",
                "company_name": "广联达",
                "report_date": "2024-03-31",
                "section_title": "盈利预测",
                "table_title": "盈利预测表",
            },
        ),
    ]

    rerank_result = reranker.rerank(query="广联达 2024 盈利预测趋势", results=results)

    assert rerank_result.results[0].chunk_id == "match"
    assert rerank_result.results[0].metadata["metadata_match_score"] > 0.5
    assert rerank_result.results[0].metadata["final_score"] == rerank_result.results[0].score
