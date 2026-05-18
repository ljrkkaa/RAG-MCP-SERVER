"""Two-stage document-profile then paragraph-hybrid retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.core.types import RetrievalResult


@dataclass
class HierarchicalSearchConfig:
    enabled: bool = False
    doc_top_k: int = 10
    restrict_to_candidate_docs: bool = True
    allow_global_chunk_search_when_doc_stage_empty: bool = True
    candidate_filter_key: str | None = None


class HierarchicalSearch:
    """Run document-level dense retrieval before existing paragraph HybridSearch."""

    def __init__(
        self,
        document_retriever: Any,
        hybrid_search: Any,
        config: HierarchicalSearchConfig | None = None,
    ) -> None:
        self.document_retriever = document_retriever
        self.hybrid_search = hybrid_search
        self.config = config or HierarchicalSearchConfig()

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
        return_details: bool = False,
    ):
        if not self.config.enabled or not self.config.restrict_to_candidate_docs:
            return self.hybrid_search.search(
                query=query,
                top_k=top_k,
                filters=filters,
                trace=trace,
                return_details=return_details,
            )

        doc_results = self.document_retriever.retrieve(
            query=query,
            top_k=self.config.doc_top_k,
            filters=None,
            trace=trace,
        )
        filter_key, candidate_doc_ids = self._candidate_filter_values(doc_results)
        if not candidate_doc_ids or not filter_key:
            fallback_filters = (
                filters
                if self.config.allow_global_chunk_search_when_doc_stage_empty
                else {"doc_id": {"$in": []}}
            )
            return self.hybrid_search.search(
                query=query,
                top_k=top_k,
                filters=fallback_filters,
                trace=trace,
                return_details=return_details,
            )

        restricted_filters = self._merge_doc_filter(filters, filter_key, candidate_doc_ids)
        return self.hybrid_search.search(
            query=query,
            top_k=top_k,
            filters=restricted_filters,
            trace=trace,
            return_details=return_details,
        )

    def _candidate_filter_values(self, doc_results: list[RetrievalResult]) -> tuple[str | None, list[str]]:
        preferred_keys = (
            [self.config.candidate_filter_key]
            if self.config.candidate_filter_key
            else ["doc_hash", "doc_id"]
        )
        for key in preferred_keys:
            ids: list[str] = []
            if key is None:
                continue
            for result in doc_results:
                value = result.metadata.get(key)
                if key == "doc_id" and not value:
                    value = result.chunk_id
                if value and value not in ids:
                    ids.append(str(value))
            if ids:
                return key, ids

        ids = []
        for result in doc_results:
            doc_id = result.metadata.get("doc_id") or result.chunk_id
            if doc_id and doc_id not in ids:
                ids.append(str(doc_id))
        return ("doc_id", ids) if ids else (None, [])

    def _merge_doc_filter(
        self,
        filters: dict[str, Any] | None,
        filter_key: str,
        candidate_doc_ids: list[str],
    ) -> dict[str, Any]:
        merged = dict(filters or {})
        merged[filter_key] = {"$in": candidate_doc_ids}
        return merged


def wrap_hybrid_search_with_hierarchy(
    settings: Any,
    embedding_client: Any,
    hybrid_search: Any,
) -> Any:
    """Wrap HybridSearch with document-stage retrieval when configured."""
    hierarchical = getattr(settings, "hierarchical_retrieval", None)
    if not hierarchical or not hierarchical.enabled or not hierarchical.doc_stage.enabled:
        return hybrid_search

    from src.core.query_engine.dense_retriever import create_dense_retriever
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    doc_vector_store = VectorStoreFactory.create(
        settings,
        collection_name=hierarchical.doc_stage.collection_name,
    )
    document_retriever = create_dense_retriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=doc_vector_store,
    )
    return HierarchicalSearch(
        document_retriever=document_retriever,
        hybrid_search=hybrid_search,
        config=HierarchicalSearchConfig(
            enabled=True,
            doc_top_k=hierarchical.doc_stage.top_k,
            restrict_to_candidate_docs=hierarchical.chunk_stage.restrict_to_candidate_docs,
            allow_global_chunk_search_when_doc_stage_empty=(
                hierarchical.fallback.allow_global_chunk_search_when_doc_stage_empty
            ),
        ),
    )
