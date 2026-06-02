"""Unit tests for contextual index text enrichment."""

from src.core.types import Chunk
from src.ingestion.transform.contextual_index_text import ContextualIndexTextBuilder


class TestContextualIndexTextBuilder:
    """Validate metadata-aware index text formatting."""

    def test_builds_financial_metadata_prefix(self):
        builder = ContextualIndexTextBuilder(version="financial_contextual_v1")
        chunk = Chunk(
            id="chunk_001",
            text="主营业务收入同比增长。",
            metadata={
                "source_path": "report.pdf",
                "company_name": "广联达",
                "document_title": "广联达：数字建筑平台龙头",
                "report_date": "2024-03-31",
                "report_type": "公司深度",
                "broker_name": "中信证券",
                "section_title": "盈利预测",
                "page_num": 12,
                "table_title": "表1：盈利预测",
                "figure_title": "图2：收入趋势",
            },
        )

        result = builder.build_for_chunk(chunk)
        index_text = result.metadata["index_text"]

        assert "company: 广联达" in index_text
        assert "title: 广联达：数字建筑平台龙头" in index_text
        assert "date: 2024-03-31" in index_text
        assert "report_type: 公司深度" in index_text
        assert "broker: 中信证券" in index_text
        assert "section: 盈利预测" in index_text
        assert "page: 12" in index_text
        assert "table: 表1：盈利预测" in index_text
        assert "figure: 图2：收入趋势" in index_text
        assert index_text.endswith("主营业务收入同比增长。")
        assert result.metadata["index_text_version"] == "financial_contextual_v1"

    def test_skips_unknown_values_without_hallucination(self):
        builder = ContextualIndexTextBuilder()
        chunk = Chunk(
            id="chunk_002",
            text="原文内容",
            metadata={
                "source_path": "report.pdf",
                "company_name": "未明确",
                "document_title": "",
                "report_date": None,
                "report_type": "",
            },
        )

        result = builder.build_for_chunk(chunk)
        assert result.metadata["index_text"] == "原文内容"
