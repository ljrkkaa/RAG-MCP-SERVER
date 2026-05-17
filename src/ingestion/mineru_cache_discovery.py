"""Discovery utilities for MinerU cache-only ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MinerUCacheEntry:
    """A single already-processed MinerU document cache."""

    cache_dir: Path
    markdown_path: Path | None = None
    content_list_path: Path | None = None
    origin_pdf_path: Path | None = None


def discover_mineru_cache(
    cache_root: str | Path,
    method_dir: str = "hybrid_auto",
) -> list[MinerUCacheEntry]:
    """Find MinerU cache directories that contain Markdown or content_list output."""
    root = Path(cache_root)
    if not root.exists():
        return []

    entries: list[MinerUCacheEntry] = []
    for cache_dir in sorted(root.glob(f"*/{method_dir}")):
        if not cache_dir.is_dir():
            continue

        content_list_path = _first(cache_dir.glob("*_content_list_v2.json"))
        markdown_path = _first(cache_dir.glob("*.md"))
        if content_list_path is None and markdown_path is None:
            continue

        entries.append(
            MinerUCacheEntry(
                cache_dir=cache_dir,
                markdown_path=markdown_path,
                content_list_path=content_list_path,
                origin_pdf_path=_first(cache_dir.glob("*_origin.pdf")),
            )
        )

    return entries


def _first(paths) -> Path | None:
    for path in sorted(paths):
        return path
    return None
