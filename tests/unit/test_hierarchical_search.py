from typing import Any

from src.core.query_engine.hierarchical_search import HierarchicalSearch, HierarchicalSearchConfig
from src.core.query_engine.hybrid_search import HybridSearchResult
from src.core.types import RetrievalResult


class FakeDocumentRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results
        self.last_query = None
        self.last_top_k = None

    def retrieve(self, query: str, top_k: int, filters: dict[str, Any] | None = None, trace=None):
        self.last_query = query
        self.last_top_k = top_k
        return self.results


class FakeHybridSearch:
    def __init__(self, global_results: list[RetrievalResult] | None = None) -> None:
        self.calls = []
        self.global_results = global_results or []

    def search(self, query, top_k=None, filters=None, trace=None, return_details=False):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "filters": filters,
                "return_details": return_details,
            }
        )
        results = self.global_results if filters is None and self.global_results else [
            RetrievalResult(
                chunk_id="chunk_1",
                score=0.9,
                text="段落",
                metadata={"doc_id": "doc_a"},
            )
        ]
        if return_details:
            return HybridSearchResult(results=results)
        return results


def test_hierarchical_search_restricts_hybrid_search_to_candidate_doc_ids() -> None:
    doc_retriever = FakeDocumentRetriever(
        [
            RetrievalResult(
                chunk_id="doc_a",
                score=0.8,
                text="报告画像",
                metadata={"doc_id": "doc_a", "doc_hash": "hash_a", "company_name": "传音控股"},
            ),
            RetrievalResult(
                chunk_id="profile_doc_b",
                score=0.7,
                text="报告画像",
                metadata={"doc_id": "doc_b", "doc_hash": "hash_b"},
            ),
        ]
    )
    hybrid = FakeHybridSearch()
    search = HierarchicalSearch(
        document_retriever=doc_retriever,
        hybrid_search=hybrid,
        config=HierarchicalSearchConfig(enabled=True, doc_top_k=2),
    )

    results = search.search("传音控股投资评级", top_k=3)

    assert len(results) == 1
    assert doc_retriever.last_top_k == 2
    assert hybrid.calls == [
        {
            "query": "传音控股投资评级",
            "top_k": 3,
            "filters": {"doc_hash": {"$in": ["hash_a", "hash_b"]}},
            "return_details": False,
        }
    ]


def test_hierarchical_search_falls_back_to_doc_id_when_doc_hash_missing() -> None:
    doc_retriever = FakeDocumentRetriever(
        [
            RetrievalResult(
                chunk_id="doc_a",
                score=0.8,
                text="报告画像",
                metadata={"doc_id": "doc_a"},
            ),
        ]
    )
    hybrid = FakeHybridSearch()
    search = HierarchicalSearch(
        document_retriever=doc_retriever,
        hybrid_search=hybrid,
        config=HierarchicalSearchConfig(enabled=True, doc_top_k=1),
    )

    search.search("旧索引兼容", top_k=2)

    assert hybrid.calls[0]["filters"] == {"doc_id": {"$in": ["doc_a"]}}


def test_hierarchical_search_falls_back_to_global_hybrid_when_doc_stage_empty() -> None:
    doc_retriever = FakeDocumentRetriever([])
    hybrid = FakeHybridSearch()
    search = HierarchicalSearch(
        document_retriever=doc_retriever,
        hybrid_search=hybrid,
        config=HierarchicalSearchConfig(
            enabled=True,
            doc_top_k=2,
            allow_global_chunk_search_when_doc_stage_empty=True,
        ),
    )

    search.search("没有画像命中", top_k=5)

    assert hybrid.calls[0]["filters"] is None


def test_hierarchical_search_candidate_union_keeps_global_hit_outside_doc_candidates() -> None:
    doc_retriever = FakeDocumentRetriever(
        [
            RetrievalResult(
                chunk_id="doc_a",
                score=0.8,
                text="报告画像",
                metadata={"doc_id": "doc_a", "doc_hash": "hash_a"},
            ),
        ]
    )
    global_results = [
        RetrievalResult(
            chunk_id="chunk_doc_b",
            score=0.88,
            text="全局命中",
            metadata={"doc_id": "doc_b"},
        ),
    ]
    hybrid = FakeHybridSearch(global_results=global_results)
    search = HierarchicalSearch(
        document_retriever=doc_retriever,
        hybrid_search=hybrid,
        config=HierarchicalSearchConfig(
            enabled=True,
            doc_top_k=1,
            chunk_stage_mode="candidate_union",
            global_fallback_top_k=2,
            doc_candidate_boost=0.05,
        ),
    )

    results = search.search("候选并集", top_k=3)

    assert [result.chunk_id for result in results] == ["chunk_1", "chunk_doc_b"]
    assert results[0].metadata["candidate_source"] == "doc_restricted"
    assert results[0].metadata["doc_stage_hit"] is True
    assert results[1].metadata["candidate_source"] == "global_flat"
    assert hybrid.calls == [
        {
            "query": "候选并集",
            "top_k": 3,
            "filters": {"doc_hash": {"$in": ["hash_a"]}},
            "return_details": True,
        },
        {
            "query": "候选并集",
            "top_k": 2,
            "filters": None,
            "return_details": True,
        },
    ]


def test_hierarchical_search_can_be_disabled() -> None:
    doc_retriever = FakeDocumentRetriever([])
    hybrid = FakeHybridSearch()
    search = HierarchicalSearch(
        document_retriever=doc_retriever,
        hybrid_search=hybrid,
        config=HierarchicalSearchConfig(enabled=False),
    )

    search.search("旧链路", top_k=5, filters={"collection": "demo"})

    assert doc_retriever.last_query is None
    assert hybrid.calls[0]["filters"] == {"collection": "demo"}
