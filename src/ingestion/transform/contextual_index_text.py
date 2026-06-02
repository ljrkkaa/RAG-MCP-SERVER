"""Build contextual index text for retrieval-only encoding paths."""

from __future__ import annotations

from typing import Any

from src.core.types import Chunk

UNKNOWN_VALUES = {"", "未明确", None}


class ContextualIndexTextBuilder:
    """Attach a bounded metadata prefix for indexing while keeping raw chunk text intact."""

    def __init__(
        self,
        prefix_max_chars: int = 600,
        caption_max_chars: int = 200,
        version: str = "contextual_v1",
    ) -> None:
        self.prefix_max_chars = prefix_max_chars
        self.caption_max_chars = caption_max_chars
        self.version = version

    def transform(self, chunks: list[Chunk]) -> list[Chunk]:
        return [self.build_for_chunk(chunk) for chunk in chunks]

    def build_for_chunk(self, chunk: Chunk) -> Chunk:
        metadata = dict(chunk.metadata or {})
        fields = [
            ("company", metadata.get("company_name")),
            ("title", metadata.get("document_title") or metadata.get("title")),
            ("date", metadata.get("report_date")),
            ("report_type", metadata.get("report_type")),
            ("broker", metadata.get("broker_name")),
            ("section", metadata.get("section_title")),
            ("page", metadata.get("page") or metadata.get("page_num")),
            ("table", self._first_available(metadata, "table_title", "table_caption")),
            ("figure", self._first_available(metadata, "figure_title", "figure_caption")),
        ]
        prefix_parts: list[str] = []
        current_chars = 0
        for label, value in fields:
            normalized = self._normalize_value(value)
            if not normalized:
                continue
            line = f"{label}: {normalized}"
            if current_chars + len(line) > self.prefix_max_chars:
                break
            prefix_parts.append(line)
            current_chars += len(line)

        index_text = chunk.text
        if prefix_parts:
            index_text = "\n".join(prefix_parts) + "\n\n" + chunk.text
        metadata["index_text"] = index_text
        metadata["index_text_version"] = self.version
        return Chunk(
            id=chunk.id,
            text=chunk.text,
            metadata=metadata,
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset,
            source_ref=chunk.source_ref,
        )

    def _first_available(self, metadata: dict[str, Any], *keys: str) -> Any:
        for key in keys:
            value = metadata.get(key)
            if value not in UNKNOWN_VALUES:
                return value
        captions = metadata.get("image_captions") or {}
        if isinstance(captions, dict):
            for value in captions.values():
                if value not in UNKNOWN_VALUES:
                    return str(value)[: self.caption_max_chars]
        return None

    def _normalize_value(self, value: Any) -> str:
        if value in UNKNOWN_VALUES:
            return ""
        text = str(value).strip()
        if not text or text in UNKNOWN_VALUES:
            return ""
        return text[: self.caption_max_chars]
