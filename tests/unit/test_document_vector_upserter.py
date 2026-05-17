from src.core.types import DocumentProfile
from src.ingestion.storage.document_vector_upserter import DocumentVectorUpserter


class FakeEmbedding:
    def __init__(self) -> None:
        self.inputs = []

    def embed(self, texts, trace=None):
        self.inputs.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeVectorStore:
    def __init__(self) -> None:
        self.records = []

    def upsert(self, records, trace=None):
        self.records.extend(records)


def test_document_vector_upserter_writes_profile_text_and_metadata() -> None:
    embedding = FakeEmbedding()
    vector_store = FakeVectorStore()
    profile = DocumentProfile(
        doc_id="doc_123",
        text="报告标题：测试\n摘要：测试摘要",
        metadata={
            "doc_id": "doc_123",
            "cache_doc_id": "cache_abc",
            "document_title": "测试",
            "abstract": "测试摘要",
        },
    )

    upserter = DocumentVectorUpserter(
        embedding_client=embedding,
        vector_store=vector_store,
    )

    ids = upserter.upsert([profile])

    assert ids == ["doc_123"]
    assert embedding.inputs == [profile.text]
    assert vector_store.records == [
        {
            "id": "doc_123",
            "vector": [0.1, 0.2, 0.3],
            "metadata": {
                "doc_id": "doc_123",
                "cache_doc_id": "cache_abc",
                "document_title": "测试",
                "abstract": "测试摘要",
                "text": profile.text,
                "profile_id": "doc_123",
            },
        }
    ]
