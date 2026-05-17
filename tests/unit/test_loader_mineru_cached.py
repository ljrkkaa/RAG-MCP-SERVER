"""Tests for MinerU cached loader and loader factory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.settings import Settings
from src.libs.loader.loader_factory import create_loader
from src.libs.loader.mineru_cached_loader import MinerUCachedLoader
from src.libs.loader.pdf_loader import PdfLoader


def _write_pdf(path: Path) -> None:
    path.write_bytes(b"%PDF-1.4\nfake test pdf\n")


def _base_settings(ingestion: dict | None = None) -> Settings:
    data = {
        "llm": {
            "provider": "openai",
            "model": "gpt-4o",
            "temperature": 0.0,
            "max_tokens": 1024,
        },
        "embedding": {
            "provider": "ollama",
            "model": "qwen3-embedding:0.6b",
            "dimensions": 1024,
        },
        "vector_store": {
            "provider": "chroma",
            "persist_directory": "./data/db/chroma/test",
            "collection_name": "test",
        },
        "retrieval": {
            "dense_top_k": 20,
            "sparse_top_k": 20,
            "fusion_top_k": 10,
            "rrf_k": 60,
        },
        "rerank": {
            "enabled": False,
            "provider": "none",
            "model": "none",
            "top_k": 5,
        },
        "evaluation": {
            "enabled": False,
            "provider": "custom",
            "metrics": ["hit_rate"],
        },
        "observability": {
            "log_level": "INFO",
            "trace_enabled": False,
            "trace_file": "./logs/test.jsonl",
            "structured_logging": True,
        },
        "ingestion": ingestion
        or {
            "chunk_size": 1400,
            "chunk_overlap": 220,
            "splitter": "semantic",
            "batch_size": 128,
        },
    }
    return Settings.from_dict(data)


def test_loads_content_list_v2_as_document_with_images(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    cache_dir = tmp_path / "mineru"
    output_dir = cache_dir / "sample" / "hybrid_auto"
    images_dir = output_dir / "images"
    _write_pdf(pdf_path)
    images_dir.mkdir(parents=True)
    (images_dir / "chart.png").write_bytes(b"png")
    (output_dir / "sample_content_list_v2.json").write_text(
        json.dumps(
            [
                {"type": "text", "text": "公司收入增长", "page_idx": 0},
                {"type": "table", "table_body": "| 年份 | 收入 |\n| 2025 | 10 |", "page_idx": 1},
                {"type": "image", "img_path": "images/chart.png", "page_idx": 1},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    doc = MinerUCachedLoader(output_dir=cache_dir).load(pdf_path)

    assert doc.text
    assert "公司收入增长" in doc.text
    assert "| 年份 | 收入 |" in doc.text
    assert "[IMAGE:" in doc.text
    assert doc.metadata["source_path"] == str(pdf_path.resolve())
    assert doc.metadata["loader"] == "mineru_cached"
    assert doc.metadata["mineru_backend"] == "hybrid-auto-engine"
    assert doc.metadata["mineru_model"] == "MinerU2.5-Pro-2604-1.2B"
    assert doc.metadata["page_count"] == 2
    assert doc.metadata["mineru_output_dir"] == str(output_dir.resolve())
    assert doc.metadata["images"][0]["path"] == str((images_dir / "chart.png").resolve())
    assert doc.metadata["images"][0]["page"] == 2


def test_loads_nested_mineru_v2_content_blocks(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    cache_dir = tmp_path / "mineru"
    output_dir = cache_dir / "sample" / "hybrid_auto"
    images_dir = output_dir / "images"
    _write_pdf(pdf_path)
    images_dir.mkdir(parents=True)
    (images_dir / "figure.jpg").write_bytes(b"jpg")
    (output_dir / "sample_content_list_v2.json").write_text(
        json.dumps(
            [
                [
                    {
                        "type": "title",
                        "content": {
                            "title_content": [
                                {"type": "text", "content": "Sample Document "}
                            ],
                            "level": 1,
                        },
                        "bbox": [112, 65, 460, 97],
                    },
                    {
                        "type": "paragraph",
                        "content": {
                            "paragraph_content": [
                                {"type": "text", "content": "Nested paragraph text. "}
                            ]
                        },
                    },
                    {
                        "type": "image",
                        "content": {
                            "image_source": {"path": "images/figure.jpg"},
                            "content": "A blue square.",
                        },
                        "bbox": [114, 207, 354, 300],
                    },
                ]
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    doc = MinerUCachedLoader(output_dir=cache_dir).load(pdf_path)

    assert "Sample Document" in doc.text
    assert "Nested paragraph text." in doc.text
    assert "[IMAGE:" in doc.text
    assert doc.metadata["page_count"] == 1
    assert doc.metadata["images"][0]["path"] == str((images_dir / "figure.jpg").resolve())
    assert doc.metadata["images"][0]["page"] == 1
    assert doc.metadata["images"][0]["position"]["bbox"] == [114, 207, 354, 300]


def test_falls_back_to_markdown_when_content_list_is_missing(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    output_dir = tmp_path / "mineru" / "sample" / "hybrid_auto"
    _write_pdf(pdf_path)
    output_dir.mkdir(parents=True)
    (output_dir / "sample.md").write_text("# 标题\n\nMarkdown 内容", encoding="utf-8")

    doc = MinerUCachedLoader(output_dir=tmp_path / "mineru").load(pdf_path)

    assert doc.text == "# 标题\n\nMarkdown 内容"
    assert doc.metadata["page_count"] is None


def test_loads_direct_content_list_cache_path(tmp_path: Path) -> None:
    cache_dir = tmp_path / "mineru" / "sample" / "hybrid_auto"
    cache_dir.mkdir(parents=True)
    content_list_path = cache_dir / "sample_content_list_v2.json"
    origin_pdf_path = cache_dir / "sample_origin.pdf"
    origin_pdf_path.write_bytes(b"%PDF-1.4\nfake test pdf\n")
    content_list_path.write_text(
        json.dumps([{"type": "text", "text": "缓存正文", "page_idx": 0}], ensure_ascii=False),
        encoding="utf-8",
    )

    doc = MinerUCachedLoader(output_dir=tmp_path / "mineru").load(content_list_path)

    assert "缓存正文" in doc.text
    assert doc.metadata["source_path"] == str(origin_pdf_path.resolve())
    assert doc.metadata["mineru_output_dir"] == str(cache_dir.resolve())


def test_loads_direct_markdown_cache_path(tmp_path: Path) -> None:
    cache_dir = tmp_path / "mineru" / "sample" / "hybrid_auto"
    cache_dir.mkdir(parents=True)
    markdown_path = cache_dir / "sample.md"
    markdown_path.write_text("# 缓存标题\n\nMarkdown 正文", encoding="utf-8")

    doc = MinerUCachedLoader(output_dir=tmp_path / "mineru").load(markdown_path)

    assert doc.text == "# 缓存标题\n\nMarkdown 正文"
    assert doc.metadata["source_path"] == str(markdown_path.resolve())
    assert doc.metadata["mineru_output_dir"] == str(cache_dir.resolve())


def test_missing_cache_raises_clear_preparse_hint(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _write_pdf(pdf_path)

    with pytest.raises(RuntimeError, match="scripts/preparse_mineru.py"):
        MinerUCachedLoader(output_dir=tmp_path / "mineru").load(pdf_path)


def test_loader_factory_defaults_to_pdf_loader(tmp_path: Path) -> None:
    settings = _base_settings()

    loader = create_loader(settings=settings, collection="factory_default")

    assert isinstance(loader, PdfLoader)


def test_loader_factory_creates_mineru_cached_loader(tmp_path: Path) -> None:
    settings = _base_settings(
        {
            "loader": "mineru_cached",
            "chunk_size": 1400,
            "chunk_overlap": 220,
            "splitter": "semantic",
            "batch_size": 128,
            "mineru": {
                "output_dir": str(tmp_path / "mineru"),
                "backend": "hybrid-auto-engine",
                "model": "MinerU2.5-Pro-2604-1.2B",
                "method": "auto",
            },
        }
    )

    loader = create_loader(settings=settings, collection="factory_mineru")

    assert isinstance(loader, MinerUCachedLoader)
    assert loader.output_dir == tmp_path / "mineru"


def test_loader_factory_rejects_unknown_loader() -> None:
    settings = _base_settings(
        {
            "loader": "unknown",
            "chunk_size": 1400,
            "chunk_overlap": 220,
            "splitter": "semantic",
            "batch_size": 128,
        }
    )

    with pytest.raises(ValueError, match="Unsupported ingestion.loader"):
        create_loader(settings=settings, collection="bad")
