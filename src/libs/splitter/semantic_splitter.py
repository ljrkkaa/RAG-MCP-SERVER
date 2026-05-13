"""Semantic-aware text splitter.

This splitter uses simple paragraph and sentence boundaries to keep related
content together more often than a raw character splitter. It does not require
extra model dependencies, so the ``semantic`` strategy is available in the
default project environment.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

from src.libs.splitter.base_splitter import BaseSplitter


class SemanticSplitter(BaseSplitter):
    """Semantic-aware splitter based on paragraphs and sentences."""

    _PARAGRAPH_RE = re.compile(r"\n\s*\n+")
    _SENTENCE_RE = re.compile(r"[^.!?。！？]+(?:[.!?。！？]+|$)", re.UNICODE)

    def __init__(
        self,
        settings: Any,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        sentence_tolerance: int = 20,
        **kwargs: Any,
    ) -> None:
        """Initialize the splitter from ingestion settings."""
        del kwargs

        self.settings = settings
        try:
            ingestion_config = settings.ingestion
            self.chunk_size = chunk_size if chunk_size is not None else ingestion_config.chunk_size
            self.chunk_overlap = (
                chunk_overlap if chunk_overlap is not None else ingestion_config.chunk_overlap
            )
        except AttributeError as exc:
            raise ValueError(
                "Missing ingestion configuration in settings. "
                "Expected settings.ingestion.chunk_size and settings.ingestion.chunk_overlap"
            ) from exc

        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got: {self.chunk_size}")

        if not isinstance(self.chunk_overlap, int) or self.chunk_overlap < 0:
            raise ValueError(
                f"chunk_overlap must be a non-negative integer, got: {self.chunk_overlap}"
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

        self.sentence_tolerance = max(0, min(sentence_tolerance, self.chunk_size // 2))

    def split_text(
        self,
        text: str,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Split text while preferring paragraph and sentence boundaries."""
        del trace, kwargs
        self.validate_text(text)

        try:
            base_chunks = self._build_semantic_chunks(text)
            chunks = self._apply_overlap(base_chunks)
            self.validate_chunks(chunks)
            return chunks
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"SemanticSplitter failed to split text: {exc}. "
                f"Text length: {len(text)}, chunk_size: {self.chunk_size}, "
                f"chunk_overlap: {self.chunk_overlap}"
            ) from exc

    def _build_semantic_chunks(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in self._PARAGRAPH_RE.split(text) if p.strip()]
        if not paragraphs:
            return [text.strip()]

        chunks: List[str] = []
        current = ""
        soft_limit = self.chunk_size + self.sentence_tolerance

        for paragraph in paragraphs:
            units = self._paragraph_to_units(paragraph)
            for index, unit in enumerate(units):
                is_paragraph_start = index == 0
                separator = "\n\n" if is_paragraph_start and current else " " if current else ""
                candidate = f"{current}{separator}{unit}" if current else unit
                limit = self.chunk_size if is_paragraph_start and current else soft_limit

                if current and len(candidate) > limit:
                    chunks.append(current.strip())
                    current = unit
                else:
                    current = candidate

        if current.strip():
            chunks.append(current.strip())

        return chunks or [text.strip()]

    def _paragraph_to_units(self, paragraph: str) -> List[str]:
        normalized = re.sub(r"\s+", " ", paragraph).strip()
        if len(normalized) <= self.chunk_size:
            return [normalized]

        sentences = [s.strip() for s in self._SENTENCE_RE.findall(normalized) if s.strip()]
        if not sentences:
            return self._split_oversized_text(normalized)

        units: List[str] = []
        for sentence in sentences:
            if len(sentence) <= self.chunk_size:
                units.append(sentence)
            else:
                units.extend(self._split_oversized_text(sentence))
        return units

    def _split_oversized_text(self, text: str) -> List[str]:
        words = text.split()
        if len(words) <= 1:
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        chunks: List[str] = []
        current_words: List[str] = []

        for word in words:
            if len(word) > self.chunk_size:
                if current_words:
                    chunks.append(" ".join(current_words).strip())
                    current_words = []
                chunks.extend(
                    word[i : i + self.chunk_size] for i in range(0, len(word), self.chunk_size)
                )
                continue

            candidate = " ".join(current_words + [word]).strip()
            if current_words and len(candidate) > self.chunk_size:
                chunks.append(" ".join(current_words).strip())
                current_words = [word]
            else:
                current_words.append(word)

        if current_words:
            chunks.append(" ".join(current_words).strip())

        return chunks

    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        if self.chunk_overlap == 0 or len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]
        previous = chunks[0]

        for chunk in chunks[1:]:
            prefix = self._extract_overlap_tail(previous)
            overlapped.append(f"{prefix} {chunk}".strip() if prefix else chunk)
            previous = chunk

        return overlapped

    def _extract_overlap_tail(self, text: str) -> str:
        if len(text) <= self.chunk_overlap:
            return text.strip()

        return text[-self.chunk_overlap :].strip()
