from pathlib import Path

from scripts.ingest import discover_files
from src.core.settings import Settings


def _settings(loader: str = "mineru_cached", mineru: dict | None = None) -> Settings:
    return Settings.from_dict(
        {
            "llm": {
                "provider": "ollama",
                "model": "qcwind/qwen3-8b-instruct-Q4-K-M",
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
            "ingestion": {
                "loader": loader,
                "chunk_size": 1400,
                "chunk_overlap": 220,
                "splitter": "semantic",
                "batch_size": 128,
                "mineru": mineru or {"method": "auto"},
            },
        }
    )


def test_discover_files_uses_mineru_cache_outputs_for_mineru_cached_loader(tmp_path: Path) -> None:
    cache_dir = tmp_path / "香农芯创-公司研究报告-25071523页" / "hybrid_auto"
    cache_dir.mkdir(parents=True)
    content_list = cache_dir / "香农芯创-公司研究报告-25071523页_content_list_v2.json"
    origin_pdf = cache_dir / "香农芯创-公司研究报告-25071523页_origin.pdf"
    layout_pdf = cache_dir / "香农芯创-公司研究报告-25071523页_layout.pdf"
    content_list.write_text("[]", encoding="utf-8")
    origin_pdf.write_bytes(b"%PDF")
    layout_pdf.write_bytes(b"%PDF")

    files = discover_files(str(tmp_path), settings=_settings())

    assert files == [content_list]


def test_discover_files_falls_back_to_markdown_when_mineru_content_list_missing(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "广联达-二次创业关键节点-21102062页" / "hybrid_auto"
    cache_dir.mkdir(parents=True)
    markdown = cache_dir / "广联达-二次创业关键节点-21102062页.md"
    markdown.write_text("# 标题", encoding="utf-8")

    files = discover_files(str(tmp_path), settings=_settings())

    assert files == [markdown]
