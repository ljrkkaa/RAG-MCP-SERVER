"""Factory for document loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.settings import Settings, resolve_path
from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.mineru_cached_loader import MinerUCachedLoader
from src.libs.loader.pdf_loader import PdfLoader


def create_loader(settings: Settings, collection: str) -> BaseLoader:
    """Create the configured document loader.

    Defaults to PdfLoader to preserve existing ingestion behavior.
    """
    ingestion = settings.ingestion
    loader_name = (ingestion.loader if ingestion is not None else "pdf").lower()

    if loader_name == "pdf":
        return PdfLoader(
            extract_images=True,
            image_storage_dir=str(resolve_path(f"data/images/{collection}")),
        )

    if loader_name == "mineru_cached":
        mineru_config: dict[str, Any] = {}
        if ingestion is not None and ingestion.mineru is not None:
            mineru_config = ingestion.mineru
        output_dir = mineru_config.get("output_dir")
        if not output_dir:
            output_dir = f"data/mineru/{collection}"
        return MinerUCachedLoader(
            output_dir=_resolve_loader_path(output_dir),
            backend=str(mineru_config.get("backend", "hybrid-auto-engine")),
            method=str(mineru_config.get("method", "auto")),
            model=str(mineru_config.get("model", "MinerU2.5-Pro-2604-1.2B")),
        )

    raise ValueError(f"Unsupported ingestion.loader: {loader_name}")


def _resolve_loader_path(path: str | Path) -> Path:
    return resolve_path(path)
