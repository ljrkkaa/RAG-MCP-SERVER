"""Unit tests for SemanticSplitter."""

import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

import src.libs.splitter.semantic_splitter as semantic_splitter_module
from src.libs.splitter.semantic_splitter import SemanticSplitter
from src.libs.splitter.splitter_factory import SplitterFactory


def create_mock_settings(
    chunk_size: int = 120,
    chunk_overlap: int = 20,
    splitter: str = "semantic",
    semantic_chunking: Optional[Dict[str, Any]] = None,
) -> Any:
    """Create a minimal settings object for splitter tests."""
    return SimpleNamespace(
        ingestion=SimpleNamespace(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            splitter=splitter,
            semantic_chunking=semantic_chunking or {},
        ),
        embedding=SimpleNamespace(provider="fake"),
    )


class FakeEmbedding:
    """Deterministic embedding stub for semantic chunking tests."""

    def __init__(self, mapping: Dict[str, List[float]]) -> None:
        self.mapping = mapping
        self.calls: List[List[str]] = []

    def embed(self, texts: List[str], trace: Any = None, **kwargs: Any) -> List[List[float]]:
        del trace, kwargs
        self.calls.append(list(texts))
        return [self.mapping[text] for text in texts]


def patch_embedding_factory(monkeypatch, fake_embedding: FakeEmbedding) -> None:
    """Patch the semantic splitter's embedding factory path deterministically."""
    fake_factory = SimpleNamespace(create=lambda settings: fake_embedding)
    monkeypatch.setattr(
        semantic_splitter_module,
        "EmbeddingFactory",
        fake_factory,
        raising=False,
    )


def extract_sentences(text: str) -> List[str]:
    """Extract normalized sentence strings with trailing punctuation preserved."""
    return [sentence.strip() for sentence in re.findall(r"[^.!?]+[.!?]", text)]


def test_factory_creates_semantic_splitter():
    """Semantic splitter should be available through the factory."""
    settings = create_mock_settings(splitter="semantic")

    splitter = SplitterFactory.create(settings)

    assert isinstance(splitter, SemanticSplitter)


def test_semantic_splitter_builds_context_windows_from_buffer_size(monkeypatch):
    """Semantic chunking should embed sentence windows based on buffer_size."""
    fake_embedding = FakeEmbedding(
        {
            "Alpha one. Alpha two.": [1.0, 0.0],
            "Alpha one. Alpha two. Alpha three.": [1.0, 0.0],
            "Alpha two. Alpha three. Beta one.": [0.0, 1.0],
            "Alpha three. Beta one. Beta two.": [0.0, 1.0],
            "Beta one. Beta two.": [0.0, 1.0],
        }
    )
    patch_embedding_factory(monkeypatch, fake_embedding)
    splitter = SemanticSplitter(
        settings=create_mock_settings(
            chunk_size=500,
            semantic_chunking={
                "buffer_size": 1,
                "breakpoint_threshold_type": "percentile",
                "breakpoint_threshold_amount": 95,
                "min_chunk_sentences": 1,
            },
        )
    )

    splitter.split_text("Alpha one. Alpha two. Alpha three. Beta one. Beta two.")

    assert len(fake_embedding.calls) == 1
    assert len(fake_embedding.calls[0]) == 5
    assert "Alpha one. Alpha two." in fake_embedding.calls[0]
    assert "Alpha two. Alpha three. Beta one." in fake_embedding.calls[0]
    assert "Beta one. Beta two." in fake_embedding.calls[0]


def test_semantic_splitter_percentile_breaks_at_topic_shift(monkeypatch):
    """Percentile breakpoints should split a clear semantic topic shift."""
    fake_embedding = FakeEmbedding(
        {
            "Alpha one. Alpha two.": [1.0, 0.0],
            "Alpha one. Alpha two. Alpha three.": [1.0, 0.0],
            "Alpha two. Alpha three. Beta one.": [0.0, 1.0],
            "Alpha three. Beta one. Beta two.": [0.0, 1.0],
            "Beta one. Beta two.": [0.0, 1.0],
        }
    )
    patch_embedding_factory(monkeypatch, fake_embedding)
    settings = create_mock_settings(
        chunk_size=500,
        chunk_overlap=0,
        semantic_chunking={
            "buffer_size": 1,
            "breakpoint_threshold_type": "percentile",
            "breakpoint_threshold_amount": 90,
            "min_chunk_sentences": 1,
        },
    )
    splitter = SemanticSplitter(settings=settings)

    chunks = splitter.split_text("Alpha one. Alpha two. Alpha three. Beta one. Beta two.")

    assert chunks == [
        "Alpha one. Alpha two. Alpha three.",
        "Beta one. Beta two.",
    ]


def test_semantic_splitter_standard_deviation_breaks_at_outlier(monkeypatch):
    """Standard deviation mode should split at a single semantic outlier jump."""
    settings = create_mock_settings(
        chunk_size=500,
        chunk_overlap=0,
        semantic_chunking={
            "breakpoint_threshold_type": "standard_deviation",
            "breakpoint_threshold_amount": 1.0,
            "buffer_size": 1,
            "min_chunk_sentences": 1,
        }
    )
    fake_embedding = FakeEmbedding(
        {
            "Alpha one. Alpha two.": [1.0, 0.0],
            "Alpha one. Alpha two. Alpha three.": [1.0, 0.0],
            "Alpha two. Alpha three. Beta one.": [0.0, 1.0],
            "Alpha three. Beta one. Beta two.": [0.0, 1.0],
            "Beta one. Beta two.": [0.0, 1.0],
        }
    )
    patch_embedding_factory(monkeypatch, fake_embedding)
    splitter = SemanticSplitter(settings=settings)

    chunks = splitter.split_text("Alpha one. Alpha two. Alpha three. Beta one. Beta two.")

    assert chunks == [
        "Alpha one. Alpha two. Alpha three.",
        "Beta one. Beta two.",
    ]


def test_semantic_splitter_interquartile_breaks_at_outlier(monkeypatch):
    """Interquartile mode should split at a single semantic outlier jump."""
    settings = create_mock_settings(
        chunk_size=500,
        chunk_overlap=0,
        semantic_chunking={
            "breakpoint_threshold_type": "interquartile",
            "breakpoint_threshold_amount": 1.5,
            "buffer_size": 1,
            "min_chunk_sentences": 1,
        }
    )
    fake_embedding = FakeEmbedding(
        {
            "Alpha one. Alpha two.": [1.0, 0.0],
            "Alpha one. Alpha two. Alpha three.": [1.0, 0.0],
            "Alpha two. Alpha three. Beta one.": [0.0, 1.0],
            "Alpha three. Beta one. Beta two.": [0.0, 1.0],
            "Beta one. Beta two.": [0.0, 1.0],
        }
    )
    patch_embedding_factory(monkeypatch, fake_embedding)
    splitter = SemanticSplitter(settings=settings)

    chunks = splitter.split_text("Alpha one. Alpha two. Alpha three. Beta one. Beta two.")

    assert chunks == [
        "Alpha one. Alpha two. Alpha three.",
        "Beta one. Beta two.",
    ]


def test_semantic_splitter_gradient_breaks_at_turning_point(monkeypatch):
    """Gradient mode should split at a semantic turning point."""
    settings = create_mock_settings(
        chunk_size=500,
        chunk_overlap=0,
        semantic_chunking={
            "breakpoint_threshold_type": "gradient",
            "breakpoint_threshold_amount": 90,
            "buffer_size": 1,
            "min_chunk_sentences": 1,
        }
    )
    fake_embedding = FakeEmbedding(
        {
            "Alpha one. Alpha two.": [1.0, 0.0],
            "Alpha one. Alpha two. Alpha three.": [0.99, 0.01],
            "Alpha two. Alpha three. Beta one.": [0.95, 0.05],
            "Alpha three. Beta one. Beta two.": [0.10, 0.90],
            "Beta one. Beta two.": [0.05, 0.95],
        }
    )
    patch_embedding_factory(monkeypatch, fake_embedding)
    splitter = SemanticSplitter(settings=settings)

    chunks = splitter.split_text("Alpha one. Alpha two. Alpha three. Beta one. Beta two.")

    assert chunks == [
        "Alpha one. Alpha two. Alpha three.",
        "Beta one. Beta two.",
    ]


def test_semantic_splitter_splits_oversized_semantic_chunk(monkeypatch):
    """Semantic chunks larger than chunk_size should be split down deterministically."""
    fake_embedding = FakeEmbedding(
        {
            "A one. A two. A three.": [1.0, 0.0],
            "A one. A two. A three. A four.": [1.0, 0.0],
            "A two. A three. A four.": [1.0, 0.0],
            "A three. A four.": [1.0, 0.0],
        }
    )
    patch_embedding_factory(monkeypatch, fake_embedding)
    splitter = SemanticSplitter(
        settings=create_mock_settings(
            chunk_size=18,
            chunk_overlap=0,
            semantic_chunking={
                "buffer_size": 1,
                "breakpoint_threshold_type": "percentile",
                "breakpoint_threshold_amount": 95,
                "min_chunk_sentences": 10,
            },
        ),
    )

    chunks = splitter.split_text("A one. A two. A three. A four.")

    assert chunks == [
        "A one. A two.",
        "A three. A four.",
    ]
    assert extract_sentences(chunks[0]) == ["A one.", "A two."]
    assert extract_sentences(chunks[1]) == ["A three.", "A four."]
    assert all(len(chunk) <= 18 for chunk in chunks)


def test_semantic_splitter_applies_overlap_context(monkeypatch):
    """chunk_overlap should carry prior context into later semantic chunks."""
    fake_embedding = FakeEmbedding(
        {
            "Alpha one. Alpha two.": [1.0, 0.0],
            "Alpha one. Alpha two. Beta one.": [1.0, 0.0],
            "Alpha two. Beta one. Beta two.": [0.0, 1.0],
            "Beta one. Beta two.": [0.0, 1.0],
        }
    )
    patch_embedding_factory(monkeypatch, fake_embedding)
    splitter = SemanticSplitter(
        settings=create_mock_settings(
            chunk_size=500,
            chunk_overlap=10,
            semantic_chunking={
                "buffer_size": 1,
                "breakpoint_threshold_type": "percentile",
                "breakpoint_threshold_amount": 90,
                "min_chunk_sentences": 1,
            },
        ),
    )

    chunks = splitter.split_text("Alpha one. Alpha two. Beta one. Beta two.")

    assert chunks == [
        "Alpha one. Alpha two.",
        "Alpha two. Beta one. Beta two.",
    ]
    assert extract_sentences(chunks[0]) == ["Alpha one.", "Alpha two."]
    assert extract_sentences(chunks[1]) == ["Alpha two.", "Beta one.", "Beta two."]
    assert chunks[1].startswith("Alpha two.")


def test_semantic_splitter_preserves_paragraph_structure_without_semantic_breaks():
    """Chunks should preserve original paragraph and line structure when kept together."""
    splitter = SemanticSplitter(
        settings=create_mock_settings(
            chunk_size=500,
            chunk_overlap=0,
            semantic_chunking={
                "buffer_size": 1,
                "breakpoint_threshold_type": "percentile",
                "breakpoint_threshold_amount": 95,
                "min_chunk_sentences": 10,
            },
        ),
    )
    text = "Alpha one.\nAlpha two.\n\nBeta one.\nBeta two."

    chunks = splitter.split_text(text)

    assert chunks == [text]


def test_semantic_splitter_rejects_invalid_breakpoint_threshold_type():
    """Unsupported breakpoint_threshold_type should fail validation."""
    settings = create_mock_settings(
        semantic_chunking={
            "breakpoint_threshold_type": "unknown",
            "buffer_size": 1,
            "breakpoint_threshold_amount": 95,
            "min_chunk_sentences": 1,
        }
    )

    with pytest.raises(ValueError, match="Unsupported breakpoint_threshold_type"):
        SemanticSplitter(settings=settings)


def test_semantic_splitter_rejects_empty_text():
    """Empty input should fail validation consistently with BaseSplitter."""
    splitter = SemanticSplitter(settings=create_mock_settings())

    with pytest.raises(ValueError, match="cannot be empty"):
        splitter.split_text("   ")
