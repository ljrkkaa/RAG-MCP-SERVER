from src.libs.vector_store.chroma_store import ChromaStore


def test_build_where_clause_preserves_in_operator() -> None:
    where = ChromaStore._build_where_clause(
        None,
        {"doc_id": {"$in": ["doc_a", "doc_b"]}, "collection": "demo"},
    )

    assert where == {
        "$and": [
            {"doc_id": {"$in": ["doc_a", "doc_b"]}},
            {"collection": "demo"},
        ]
    }
