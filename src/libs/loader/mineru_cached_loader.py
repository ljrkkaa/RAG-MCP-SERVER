"""MinerU cached PDF loader.

This loader reads documents from a MinerU preparse cache and converts them
into the project's standard Document contract. It never invokes MinerU itself.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader


class MinerUCachedLoader(BaseLoader):
    """Load a PDF from MinerU-generated Markdown/content_list cache."""

    def __init__(
        self,
        output_dir: str | Path,
        backend: str = "hybrid-auto-engine",
        method: str = "auto",
        model: str = "MinerU2.5-Pro-2604-1.2B",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.backend = backend
        self.method = method
        self.model = model

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() in {".json", ".md"}:
            return self._load_cache_output(path)
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"File is not a PDF or MinerU cache output: {path}")

        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"
        mineru_doc_dir = self._mineru_doc_dir(path)
        content_list_path = mineru_doc_dir / f"{path.stem}_content_list_v2.json"
        markdown_path = mineru_doc_dir / f"{path.stem}.md"

        images: list[dict[str, Any]] = []
        page_count: int | None = None
        if content_list_path.exists():
            text, images, page_count = self._load_content_list(content_list_path, doc_hash)
        elif markdown_path.exists():
            text = markdown_path.read_text(encoding="utf-8")
        else:
            raise RuntimeError(
                "MinerU cache not found for "
                f"{path}. Run scripts/preparse_mineru.py before ingestion. "
                f"Expected {content_list_path} or {markdown_path}."
            )

        metadata: dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "pdf",
            "loader": "mineru_cached",
            "doc_hash": doc_hash,
            "mineru_backend": self.backend,
            "mineru_model": self.model,
            "mineru_output_dir": str(mineru_doc_dir.resolve()),
            "page_count": page_count,
        }
        title = self._extract_title(text)
        if title:
            metadata["title"] = title
        if images:
            metadata["images"] = images

        return Document(id=doc_id, text=text, metadata=metadata)

    def _load_cache_output(self, path: Path) -> Document:
        cache_dir = path.parent
        content_list_path: Path | None = None
        markdown_path: Path | None = None

        if path.suffix.lower() == ".json":
            content_list_path = path
            markdown_path = self._sibling_markdown_path(path)
        else:
            markdown_path = path

        origin_pdf_path = self._origin_pdf_path(cache_dir)
        source_path = origin_pdf_path or path
        doc_hash = self._compute_file_hash(source_path)
        doc_id = f"doc_{doc_hash[:16]}"

        images: list[dict[str, Any]] = []
        page_count: int | None = None
        if content_list_path is not None and content_list_path.exists():
            text, images, page_count = self._load_content_list(content_list_path, doc_hash)
        elif markdown_path is not None and markdown_path.exists():
            text = markdown_path.read_text(encoding="utf-8")
        else:
            raise RuntimeError(f"MinerU cache output not found for {path}")

        metadata: dict[str, Any] = {
            "source_path": str(source_path.resolve()),
            "doc_type": "pdf" if origin_pdf_path is not None else path.suffix.lower().lstrip("."),
            "loader": "mineru_cached",
            "doc_hash": doc_hash,
            "mineru_backend": self.backend,
            "mineru_model": self.model,
            "mineru_output_dir": str(cache_dir.resolve()),
            "page_count": page_count,
        }
        title = self._extract_title(text)
        if title:
            metadata["title"] = title
        if images:
            metadata["images"] = images

        return Document(id=doc_id, text=text, metadata=metadata)

    def _mineru_doc_dir(self, pdf_path: Path) -> Path:
        return self.output_dir / pdf_path.stem / self._method_dir_name()

    def _method_dir_name(self) -> str:
        normalized_backend = self.backend.replace("-", "_")
        if normalized_backend.startswith("hybrid"):
            return f"hybrid_{self.method}"
        return self.method

    @staticmethod
    def _origin_pdf_path(cache_dir: Path) -> Path | None:
        for path in sorted(cache_dir.glob("*_origin.pdf")):
            return path.resolve()
        return None

    @staticmethod
    def _sibling_markdown_path(content_list_path: Path) -> Path | None:
        suffix = "_content_list_v2"
        if content_list_path.stem.endswith(suffix):
            markdown_path = content_list_path.with_name(
                f"{content_list_path.stem.removesuffix(suffix)}.md"
            )
            if markdown_path.exists():
                return markdown_path
        return None

    def _load_content_list(
        self,
        content_list_path: Path,
        doc_hash: str,
    ) -> tuple[str, list[dict[str, Any]], int | None]:
        raw = json.loads(content_list_path.read_text(encoding="utf-8"))
        items = raw.get("content_list", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise RuntimeError(f"Invalid MinerU content list format: {content_list_path}")

        text_parts: list[str] = []
        images: list[dict[str, Any]] = []
        seen_pages: set[int] = set()
        last_page: int | None = None
        image_sequence = 0

        for item, inferred_page in self._iter_content_items(items):
            if not isinstance(item, dict):
                continue
            page = self._extract_page(item) or inferred_page
            if page is not None:
                seen_pages.add(page)
                if page != last_page:
                    text_parts.append(f"<!-- page: {page} -->")
                    last_page = page

            item_type = str(item.get("type") or item.get("content_type") or "").lower()
            image_path = self._extract_image_path(item)
            if image_path or item_type in {"image", "img"}:
                image_sequence += 1
                image_id = self._image_id(doc_hash, page, image_sequence)
                placeholder = f"[IMAGE: {image_id}]"
                offset = len("\n\n".join(text_parts))
                if text_parts:
                    offset += 2
                text_parts.append(placeholder)
                if image_path:
                    images.append(
                        self._build_image_metadata(
                            image_id=image_id,
                            image_path=image_path,
                            content_list_path=content_list_path,
                            page=page,
                            text_offset=offset,
                            text_length=len(placeholder),
                            item=item,
                        )
                    )
                continue

            content = self._extract_text_content(item)
            if content:
                text_parts.append(content)

        text = "\n\n".join(part for part in text_parts if part).strip()
        page_count = max(seen_pages) if seen_pages else None
        return text, images, page_count

    def _build_image_metadata(
        self,
        image_id: str,
        image_path: str,
        content_list_path: Path,
        page: int | None,
        text_offset: int,
        text_length: int,
        item: dict[str, Any],
    ) -> dict[str, Any]:
        resolved_path = self._resolve_mineru_image_path(image_path, content_list_path.parent)
        return {
            "id": image_id,
            "path": str(resolved_path),
            "page": page or 0,
            "text_offset": text_offset,
            "text_length": text_length,
            "position": self._extract_position(item),
        }

    @staticmethod
    def _iter_content_items(items: list[Any]) -> list[tuple[dict[str, Any], int | None]]:
        flattened: list[tuple[dict[str, Any], int | None]] = []
        for page_index, item in enumerate(items, start=1):
            if isinstance(item, dict):
                flattened.append((item, None))
            elif isinstance(item, list):
                for page_item in item:
                    if isinstance(page_item, dict):
                        flattened.append((page_item, page_index))
        return flattened

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        sha256 = hashlib.sha256()
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    @staticmethod
    def _extract_title(text: str) -> str | None:
        for line in text.splitlines()[:20]:
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip()
        for line in text.splitlines()[:10]:
            stripped = line.strip()
            if stripped and not stripped.startswith("<!-- page:"):
                return stripped
        return None

    @staticmethod
    def _extract_page(item: dict[str, Any]) -> int | None:
        for key in ("page", "page_num", "page_number"):
            value = item.get(key)
            if isinstance(value, int):
                return value
        value = item.get("page_idx")
        if isinstance(value, int):
            return value + 1
        return None

    @staticmethod
    def _extract_text_content(item: dict[str, Any]) -> str:
        for key in (
            "text",
            "content",
            "markdown",
            "table_body",
            "table",
            "html",
            "latex",
        ):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return MinerUCachedLoader._extract_text_from_value(item.get("content"))

    @staticmethod
    def _extract_text_from_value(value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            parts = [MinerUCachedLoader._extract_text_from_value(item) for item in value]
            return " ".join(part for part in parts if part).strip()
        if isinstance(value, dict):
            parts: list[str] = []
            for key in (
                "text",
                "content",
                "markdown",
                "table_body",
                "table",
                "html",
                "latex",
                "title_content",
                "paragraph_content",
                "equation",
                "latex_content",
                "table_caption",
                "table_footnote",
            ):
                if key in value:
                    content = MinerUCachedLoader._extract_text_from_value(value[key])
                    if content:
                        parts.append(content)
            return " ".join(parts).strip()
        return ""

    @staticmethod
    def _extract_image_path(item: dict[str, Any]) -> str | None:
        for key in ("img_path", "image_path", "path", "src"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
        content = item.get("content")
        if isinstance(content, dict):
            image_source = content.get("image_source")
            if isinstance(image_source, dict):
                for key in ("path", "img_path", "image_path", "src"):
                    value = image_source.get(key)
                    if isinstance(value, str) and value.strip():
                        return value
        return None

    @staticmethod
    def _extract_position(item: dict[str, Any]) -> dict[str, Any]:
        position: dict[str, Any] = {}
        for key in ("bbox", "position", "width", "height"):
            if key in item:
                position[key] = item[key]
        return position

    @staticmethod
    def _resolve_mineru_image_path(image_path: str, mineru_doc_dir: Path) -> Path:
        path = Path(image_path)
        if not path.is_absolute():
            path = mineru_doc_dir / path
        return path.resolve()

    @staticmethod
    def _image_id(doc_hash: str, page: int | None, sequence: int) -> str:
        page_part = page if page is not None else 0
        return f"{doc_hash[:8]}_{page_part}_{sequence}"
