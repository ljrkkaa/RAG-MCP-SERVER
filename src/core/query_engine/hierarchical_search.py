"""Two-stage document-profile then paragraph-hybrid retrieval."""

from __future__ import annotations

from collections.abc import Iterable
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
    chunk_stage_mode: str = "hard_filter"
    global_fallback_top_k: int = 10
    doc_candidate_boost: float = 0.05
    per_doc_cap: int = 2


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

        if self.config.chunk_stage_mode == "candidate_union":
            return self._search_candidate_union(
                query=query,
                top_k=top_k,
                filters=filters,
                trace=trace,
                return_details=return_details,
                filter_key=filter_key,
                candidate_doc_ids=candidate_doc_ids,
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

    def _search_candidate_union(
        self,
        query: str,
        top_k: int | None,
        filters: dict[str, Any] | None,
        trace: Any | None,
        return_details: bool,
        filter_key: str,
        candidate_doc_ids: list[str],
    ):
        effective_top_k = top_k
        restricted_filters = self._merge_doc_filter(filters, filter_key, candidate_doc_ids)
        restricted_detail = self.hybrid_search.search(
            query=query,
            top_k=effective_top_k,
            filters=restricted_filters,
            trace=trace,
            return_details=True,
        )
        global_detail = self.hybrid_search.search(
            query=query,
            top_k=self.config.global_fallback_top_k,
            filters=filters,
            trace=trace,
            return_details=True,
        )

        merged_results = self._merge_candidate_union_results(
            restricted_results=self._extract_results(restricted_detail),
            global_results=self._extract_results(global_detail),
            candidate_doc_ids=candidate_doc_ids,
            filter_key=filter_key,
            top_k=effective_top_k,
        )

        if return_details and hasattr(restricted_detail, "results"):
            restricted_detail.results = merged_results
            return restricted_detail
        return merged_results

    def _extract_results(self, result_or_detail: Any) -> list[RetrievalResult]:
        if hasattr(result_or_detail, "results"):
            return list(result_or_detail.results)
        return list(result_or_detail or [])

    def _merge_candidate_union_results(
        self,
        restricted_results: Iterable[RetrievalResult],
        global_results: Iterable[RetrievalResult],
        candidate_doc_ids: list[str],
        filter_key: str,
        top_k: int | None,
    ) -> list[RetrievalResult]:
        by_chunk_id: dict[str, RetrievalResult] = {}
        source_map: dict[str, set[str]] = {}
        candidate_id_set = {str(value) for value in candidate_doc_ids}

        def register(result: RetrievalResult, source: str) -> None:
            cloned = RetrievalResult(
                chunk_id=result.chunk_id,
                score=float(result.score),
                text=result.text,
                metadata=dict(result.metadata or {}),
            )
            if cloned.chunk_id not in by_chunk_id:
                by_chunk_id[cloned.chunk_id] = cloned
                source_map[cloned.chunk_id] = {source}
                return

            source_map[cloned.chunk_id].add(source)
            if cloned.score > by_chunk_id[cloned.chunk_id].score:
                by_chunk_id[cloned.chunk_id] = cloned

        for result in restricted_results:
            register(result, "doc_restricted")
        for result in global_results:
            register(result, "global_flat")

        ranked: list[RetrievalResult] = []
        for chunk_id, result in by_chunk_id.items():
            sources = source_map[chunk_id]
            source_label = "both" if len(sources) > 1 else next(iter(sources))
            metadata = dict(result.metadata or {})
            candidate_keys = [filter_key, "doc_hash", "doc_id"]
            doc_stage_hit = source_label in {"doc_restricted", "both"} or any(
                metadata.get(key) is not None and str(metadata.get(key)) in candidate_id_set
                for key in candidate_keys
            )
            if doc_stage_hit:
                result.score += self.config.doc_candidate_boost
            metadata["candidate_source"] = source_label
            metadata["doc_stage_hit"] = doc_stage_hit
            ranked.append(
                RetrievalResult(
                    chunk_id=result.chunk_id,
                    score=result.score,
                    text=result.text,
                    metadata=metadata,
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)
        capped = self._apply_per_doc_cap(ranked)
        return capped[:top_k] if top_k is not None else capped

    def _apply_per_doc_cap(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        counts: dict[str, int] = {}
        capped: list[RetrievalResult] = []
        for result in results:
            doc_key = str(
                result.metadata.get("doc_hash")
                or result.metadata.get("doc_id")
                or result.chunk_id
            )
            count = counts.get(doc_key, 0)
            if count >= self.config.per_doc_cap:
                continue
            counts[doc_key] = count + 1
            capped.append(result)
        return capped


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
            chunk_stage_mode=hierarchical.chunk_stage.mode,
            global_fallback_top_k=hierarchical.chunk_stage.global_fallback_top_k,
            doc_candidate_boost=hierarchical.chunk_stage.doc_candidate_boost,
            per_doc_cap=hierarchical.chunk_stage.per_doc_cap,
        ),
    )
