"""Embedding-driven semantic text splitter."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any, List, Optional, Sequence

from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.splitter.base_splitter import BaseSplitter


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Compute a percentile using linear interpolation."""
    if not values:
        raise ValueError("Cannot compute percentile for empty values")

    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]

    rank = (len(ordered) - 1) * (percentile / 100.0)
    lower_index = int(math.floor(rank))
    upper_index = int(math.ceil(rank))
    if lower_index == upper_index:
        return ordered[lower_index]

    weight = rank - lower_index
    return ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * weight


class SemanticSplitter(BaseSplitter):
    """Embedding-driven semantic splitter."""

    DEFAULT_BUFFER_SIZE = 1
    DEFAULT_BREAKPOINT_TYPE = "percentile"
    DEFAULT_BREAKPOINT_AMOUNT = 95.0
    DEFAULT_MIN_CHUNK_SENTENCES = 1
    SUPPORTED_BREAKPOINT_TYPES = {
        "percentile",
        "standard_deviation",
        "interquartile",
        "gradient",
    }
    _SENTENCE_RE = re.compile(r"[^.!?。！？]+(?:[.!?。！？]+|$)", re.UNICODE)

    def __init__(
        self,
        settings: Any,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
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

        semantic_config = getattr(ingestion_config, "semantic_chunking", None) or {}
        self.buffer_size = int(semantic_config.get("buffer_size", self.DEFAULT_BUFFER_SIZE))
        self.breakpoint_threshold_type = str(
            semantic_config.get(
                "breakpoint_threshold_type",
                self.DEFAULT_BREAKPOINT_TYPE,
            )
        ).lower()
        self.breakpoint_threshold_amount = float(
            semantic_config.get(
                "breakpoint_threshold_amount",
                self.DEFAULT_BREAKPOINT_AMOUNT,
            )
        )
        self.min_chunk_sentences = int(
            semantic_config.get(
                "min_chunk_sentences",
                self.DEFAULT_MIN_CHUNK_SENTENCES,
            )
        )

        if self.buffer_size < 0:
            raise ValueError(f"buffer_size must be >= 0, got: {self.buffer_size}")
        if self.breakpoint_threshold_type not in self.SUPPORTED_BREAKPOINT_TYPES:
            raise ValueError(
                "Unsupported breakpoint_threshold_type: "
                f"{self.breakpoint_threshold_type}"
            )
        if self.min_chunk_sentences < 1:
            raise ValueError(
                f"min_chunk_sentences must be >= 1, got: {self.min_chunk_sentences}"
            )
        if not math.isfinite(self.breakpoint_threshold_amount):
            raise ValueError(
                "breakpoint_threshold_amount must be a finite number, got: "
                f"{self.breakpoint_threshold_amount}"
            )
        if self.breakpoint_threshold_type in {"percentile", "gradient"}:
            if not 0.0 <= self.breakpoint_threshold_amount <= 100.0:
                raise ValueError(
                    "breakpoint_threshold_amount must be between 0 and 100 for "
                    f"{self.breakpoint_threshold_type}, got: {self.breakpoint_threshold_amount}"
                )
        elif self.breakpoint_threshold_amount < 0.0:
            raise ValueError(
                "breakpoint_threshold_amount must be >= 0 for "
                f"{self.breakpoint_threshold_type}, got: {self.breakpoint_threshold_amount}"
            )

        self._embedding = None

    def split_text(
        self,
        text: str,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Split text into embedding-aware semantic chunks."""
        del kwargs
        self.validate_text(text)

        try:
            sentences = self._split_sentences(text)
            if len(sentences) < 2:
                chunks = self._split_oversized_chunks(sentences)
                chunks = self._apply_overlap(chunks)
                self.validate_chunks(chunks)
                return chunks
            if len(sentences) < 2 * self.min_chunk_sentences:
                chunks = self._split_oversized_chunks([self._join_sentences(sentences)])
                chunks = self._apply_overlap(chunks)
                self.validate_chunks(chunks)
                return chunks

            windows = self._build_context_windows(sentences)
            vectors = self._get_embedding().embed(windows, trace=trace)
            if len(vectors) != len(windows):
                raise RuntimeError(
                    f"Embedding output length mismatch: expected {len(windows)}, got "
                    f"{len(vectors)}"
                )

            distances = [
                self._cosine_distance(vectors[index], vectors[index + 1])
                for index in range(len(vectors) - 1)
            ]
            breakpoints = self._detect_breakpoints(distances, len(sentences))
            chunks = self._merge_sentences(sentences, breakpoints)
            chunks = self._split_oversized_chunks(chunks)
            chunks = self._apply_overlap(chunks)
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

    def _split_sentences(self, text: str) -> List[str]:
        sentences = self._SENTENCE_RE.findall(text)
        sentences = [sentence for sentence in sentences if sentence]
        return sentences or [text.strip()]

    def _normalize_sentence(self, sentence: str) -> str:
        return re.sub(r"\s+", " ", sentence).strip()

    def _join_sentences(self, sentences: List[str]) -> str:
        return "".join(sentences).strip()

    def _build_context_windows(self, sentences: List[str]) -> List[str]:
        windows: List[str] = []
        for index in range(len(sentences)):
            start = max(0, index - self.buffer_size)
            end = min(len(sentences), index + self.buffer_size + 1)
            windows.append(
                " ".join(
                    self._normalize_sentence(sentence) for sentence in sentences[start:end]
                ).strip()
            )
        return windows

    def _get_embedding(self) -> Any:
        if self._embedding is None:
            self._embedding = EmbeddingFactory.create(self.settings)
        return self._embedding

    def _cosine_distance(self, left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right):
            raise ValueError(
                "Embedding vectors must have the same dimension, got "
                f"{len(left)} and {len(right)}"
            )

        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0

        similarity = dot / (left_norm * right_norm)
        similarity = max(-1.0, min(1.0, similarity))
        return 1.0 - similarity

    def _detect_breakpoints(self, distances: List[float], sentence_count: int) -> List[int]:
        if not distances:
            return []
        if self.breakpoint_threshold_type in {"standard_deviation", "interquartile"}:
            if len(distances) < 2:
                return []
        if self.breakpoint_threshold_type == "gradient":
            if len(distances) < 2:
                return []
            gradients = [
                current - previous for previous, current in zip(distances, distances[1:])
            ]
            threshold = _percentile(gradients, self.breakpoint_threshold_amount)
            flagged = [index for index, gradient in enumerate(gradients) if gradient > threshold]
        else:
            threshold = self._distance_threshold(distances)
            flagged = [index for index, distance in enumerate(distances) if distance > threshold]

        return self._normalize_breakpoints(flagged, sentence_count)

    def _distance_threshold(self, distances: List[float]) -> float:
        if self.breakpoint_threshold_type == "percentile":
            return _percentile(distances, self.breakpoint_threshold_amount)
        if self.breakpoint_threshold_type == "standard_deviation":
            mean = statistics.mean(distances)
            stdev = statistics.pstdev(distances)
            return mean + self.breakpoint_threshold_amount * stdev
        if self.breakpoint_threshold_type == "interquartile":
            first_quartile = _percentile(distances, 25.0)
            third_quartile = _percentile(distances, 75.0)
            interquartile_range = third_quartile - first_quartile
            return third_quartile + self.breakpoint_threshold_amount * interquartile_range
        raise ValueError(
            "Unsupported breakpoint_threshold_type: "
            f"{self.breakpoint_threshold_type}"
        )

    def _normalize_breakpoints(self, flagged: List[int], sentence_count: int) -> List[int]:
        if not flagged:
            return []

        breakpoints: List[int] = []
        last_breakpoint = 0
        for index in sorted(set(flagged)):
            interval_start = index + 1
            interval_end = min(sentence_count - 1, interval_start + self.buffer_size)
            min_position = max(last_breakpoint + self.min_chunk_sentences, interval_start)
            max_position = min(sentence_count - self.min_chunk_sentences, interval_end)
            if min_position > max_position:
                continue

            target_position = interval_end
            if (
                target_position > min_position
                and sentence_count - target_position < self.buffer_size + self.min_chunk_sentences
            ):
                target_position -= 1
            chosen = min(max(target_position, min_position), max_position)

            if chosen <= last_breakpoint:
                continue

            breakpoints.append(chosen)
            last_breakpoint = chosen

        return breakpoints

    def _merge_sentences(self, sentences: List[str], breakpoints: List[int]) -> List[str]:
        if not breakpoints:
            return [self._join_sentences(sentences)]

        chunks: List[str] = []
        start = 0
        for breakpoint in breakpoints:
            chunk = self._join_sentences(sentences[start:breakpoint])
            if chunk:
                chunks.append(chunk)
            start = breakpoint

        tail = self._join_sentences(sentences[start:])
        if tail:
            chunks.append(tail)
        return chunks

    def _split_oversized_chunks(self, chunks: List[str]) -> List[str]:
        split_chunks: List[str] = []
        for chunk in chunks:
            if len(chunk) <= self.chunk_size:
                split_chunks.append(chunk)
                continue

            sentences = self._split_sentences(chunk)
            split_chunks.extend(self._split_sentences_by_size(sentences))
        return split_chunks

    def _split_sentences_by_size(self, sentences: List[str]) -> List[str]:
        chunks: List[str] = []
        current_sentences: List[str] = []

        for sentence in sentences:
            if len(sentence) > self.chunk_size:
                if current_sentences:
                    chunks.append(self._join_sentences(current_sentences))
                    current_sentences = []
                chunks.extend(self._split_oversized_text(sentence))
                continue

            candidate_sentences = current_sentences + [sentence]
            candidate_text = self._join_sentences(candidate_sentences)
            if current_sentences and len(candidate_text) > self.chunk_size:
                chunks.append(self._join_sentences(current_sentences))
                current_sentences = [sentence]
            else:
                current_sentences = candidate_sentences

        if current_sentences:
            chunks.append(self._join_sentences(current_sentences))

        return chunks

    def _split_oversized_text(self, text: str) -> List[str]:
        words = text.split()
        if len(words) <= 1:
            return [text[index : index + self.chunk_size] for index in range(0, len(text), self.chunk_size)]

        chunks: List[str] = []
        current_words: List[str] = []

        for word in words:
            if len(word) > self.chunk_size:
                if current_words:
                    chunks.append(" ".join(current_words).strip())
                    current_words = []
                chunks.extend(
                    word[index : index + self.chunk_size]
                    for index in range(0, len(word), self.chunk_size)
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
        previous_original = chunks[0]
        for chunk in chunks[1:]:
            prefix = self._extract_overlap_tail(previous_original)
            overlapped.append(f"{prefix} {chunk}".strip() if prefix else chunk)
            previous_original = chunk

        return overlapped

    def _extract_overlap_tail(self, text: str) -> str:
        if len(text) <= self.chunk_overlap:
            return text.strip()

        sentences = self._split_sentences(text)
        selected: List[str] = []
        total_length = 0

        for sentence in reversed(sentences):
            added_length = len(sentence) if not selected else len(sentence)
            if selected and total_length + added_length > self.chunk_overlap:
                break
            if not selected and len(sentence) > self.chunk_overlap:
                break
            selected.insert(0, sentence)
            total_length += added_length

        if selected:
            return self._join_sentences(selected)

        return text[-self.chunk_overlap :].strip()
