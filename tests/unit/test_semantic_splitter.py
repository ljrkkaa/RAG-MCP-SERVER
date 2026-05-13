"""Unit tests for SemanticSplitter."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from src.libs.splitter.splitter_factory import SplitterFactory


def create_mock_settings(
    chunk_size: int = 120,
    chunk_overlap: int = 20,
    splitter: str = "semantic",
) -> Any:
    """Create a minimal mock settings object for splitter tests."""
    settings = MagicMock()
    settings.ingestion = MagicMock()
    settings.ingestion.chunk_size = chunk_size
    settings.ingestion.chunk_overlap = chunk_overlap
    settings.ingestion.splitter = splitter
    return settings


def test_factory_creates_semantic_splitter():
    """Semantic splitter should be available through the factory."""
    from src.libs.splitter.semantic_splitter import SemanticSplitter

    settings = create_mock_settings(splitter="semantic")

    splitter = SplitterFactory.create(settings)

    assert isinstance(splitter, SemanticSplitter)


def test_semantic_splitter_prefers_sentence_boundaries():
    """Chunks should prefer complete sentence boundaries over raw character cuts."""
    from src.libs.splitter.semantic_splitter import SemanticSplitter

    settings = create_mock_settings(chunk_size=80, chunk_overlap=0)
    splitter = SemanticSplitter(settings=settings)

    text = (
        "RAG combines retrieval with generation. It improves factual grounding. "
        "Chunking quality affects recall. Bad splits often hurt reranking."
    )

    chunks = splitter.split_text(text)

    assert len(chunks) >= 2
    assert chunks[0].endswith(".")
    assert "generation." in chunks[0]
    assert "Chunking quality affects recall." in chunks[1]


def test_semantic_splitter_preserves_paragraph_boundaries_when_possible():
    """Paragraph-sized sections should remain intact when they fit in a chunk."""
    from src.libs.splitter.semantic_splitter import SemanticSplitter

    settings = create_mock_settings(chunk_size=120, chunk_overlap=0)
    splitter = SemanticSplitter(settings=settings)

    text = (
        "Intro paragraph explains the goal.\n\n"
        "Second paragraph expands on implementation details.\n\n"
        "Final paragraph summarizes tradeoffs."
    )

    chunks = splitter.split_text(text)

    assert len(chunks) >= 2
    assert "Intro paragraph explains the goal." in chunks[0]
    assert "Second paragraph expands on implementation details." in chunks[0]
    assert "Final paragraph summarizes tradeoffs." in chunks[-1]


def test_semantic_splitter_applies_overlap_context():
    """Later chunks should include a small amount of context from the previous chunk."""
    from src.libs.splitter.semantic_splitter import SemanticSplitter

    settings = create_mock_settings(chunk_size=60, chunk_overlap=18)
    splitter = SemanticSplitter(settings=settings)

    text = (
        "Sentence one introduces the topic. "
        "Sentence two adds important context. "
        "Sentence three starts the next idea."
    )

    chunks = splitter.split_text(text)

    assert len(chunks) >= 2
    assert "important context" in chunks[0]
    assert "important context" in chunks[1]


def test_semantic_splitter_rejects_empty_text():
    """Empty input should fail validation consistently with BaseSplitter."""
    from src.libs.splitter.semantic_splitter import SemanticSplitter

    settings = create_mock_settings()
    splitter = SemanticSplitter(settings=settings)

    with pytest.raises(ValueError, match="cannot be empty"):
        splitter.split_text("   ")
