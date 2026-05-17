"""Vector upsert support for document-level retrieval profiles."""

from __future__ import annotations

from typing import Any

from src.core.types import DocumentProfile


class DocumentVectorUpserter:
    """Embed and store one vector per source document."""

    def __init__(
        self,
        settings: Any | None = None,
        collection_name: str | None = None,
        embedding_client: Any | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self.embedding_client = embedding_client
        self.vector_store = vector_store

        if self.embedding_client is None:
            if settings is None:
                raise ValueError("settings is required when embedding_client is not provided")
            from src.libs.embedding.embedding_factory import EmbeddingFactory

            self.embedding_client = EmbeddingFactory.create(settings)

        if self.vector_store is None:
            if settings is None:
                raise ValueError("settings is required when vector_store is not provided")
            from src.libs.vector_store.vector_store_factory import VectorStoreFactory

            kwargs = {"collection_name": collection_name} if collection_name else {}
            self.vector_store = VectorStoreFactory.create(settings, **kwargs)

    def upsert(
        self,
        profiles: list[DocumentProfile],
        trace: Any | None = None,
    ) -> list[str]:
        if not profiles:
            return []

        vectors = self.embedding_client.embed([profile.text for profile in profiles], trace=trace)
        records = []
        ids: list[str] = []
        for profile, vector in zip(profiles, vectors):
            ids.append(profile.doc_id)
            records.append(
                {
                    "id": profile.doc_id,
                    "vector": vector,
                    "metadata": {
                        **profile.metadata,
                        "text": profile.text,
                        "profile_id": profile.doc_id,
                    },
                }
            )

        self.vector_store.upsert(records, trace=trace)
        return ids
