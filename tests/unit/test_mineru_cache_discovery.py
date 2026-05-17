from src.ingestion.mineru_cache_discovery import discover_mineru_cache


def test_discover_mineru_cache_finds_processed_documents(tmp_path) -> None:
    doc_dir = tmp_path / "传音控股-公司研究报告-25071636页" / "hybrid_auto"
    doc_dir.mkdir(parents=True)
    markdown_path = doc_dir / "传音控股-公司研究报告-25071636页.md"
    content_list_path = doc_dir / "传音控股-公司研究报告-25071636页_content_list_v2.json"
    origin_pdf_path = doc_dir / "传音控股-公司研究报告-25071636页_origin.pdf"
    markdown_path.write_text("# 标题", encoding="utf-8")
    content_list_path.write_text("[]", encoding="utf-8")
    origin_pdf_path.write_bytes(b"%PDF")

    entries = discover_mineru_cache(tmp_path)

    assert len(entries) == 1
    assert entries[0].cache_dir == doc_dir
    assert entries[0].markdown_path == markdown_path
    assert entries[0].content_list_path == content_list_path
    assert entries[0].origin_pdf_path == origin_pdf_path


def test_discover_mineru_cache_skips_missing_markdown_and_content_list(tmp_path) -> None:
    (tmp_path / "empty_doc" / "hybrid_auto").mkdir(parents=True)

    assert discover_mineru_cache(tmp_path) == []
