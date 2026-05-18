from typing import Any

from src.core.query_engine.hierarchical_search import HierarchicalSearch, HierarchicalSearchConfig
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
    def __init__(self) -> None:
        self.calls = []

    def search(self, query, top_k=None, filters=None, trace=None, return_details=False):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "filters": filters,
                "return_details": return_details,
            }
        )
        return [
            RetrievalResult(
                chunk_id="chunk_1",
                score=0.9,
                text="段落",
                metadata={"doc_id": "doc_a"},
            )
        ]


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
