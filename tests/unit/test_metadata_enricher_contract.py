"""Contract tests for MetadataEnricher transform."""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path

from src.ingestion.transform.metadata_enricher import MetadataEnricher
from src.core.types import Chunk
from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.libs.llm.base_llm import Message


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def mock_settings_llm_disabled():
    """Settings with LLM disabled."""
    settings = Mock(spec=Settings)
    settings.ingestion = Mock()
    settings.ingestion.metadata_enricher = {'use_llm': False}
    return settings


@pytest.fixture
def mock_settings_llm_enabled():
    """Settings with LLM enabled."""
    settings = Mock(spec=Settings)
    settings.ingestion = Mock()
    settings.ingestion.metadata_enricher = {'use_llm': True}
    settings.llm = Mock()
    settings.llm.provider = 'openai'
    return settings


@pytest.fixture
def sample_chunk_simple():
    """Simple text chunk."""
    return Chunk(
        id="chunk_001",
        text="This is a test document about Python programming. It covers basic concepts.",
        metadata={"source_path": "test.pdf"},
        source_ref="test.pdf#page1"
    )


@pytest.fixture
def sample_chunk_with_heading():
    """Chunk with markdown heading."""
    return Chunk(
        id="chunk_002",
        text="# Introduction to Machine Learning\n\nMachine learning is a subset of artificial intelligence. It enables systems to learn from data.",
        metadata={"source_path": "ml.pdf"},
        source_ref="ml.pdf#page1"
    )


@pytest.fixture
def sample_chunk_with_code():
    """Chunk with code identifiers."""
    return Chunk(
        id="chunk_003",
        text="The getUserById function retrieves user data. It uses async_fetch and handles errors gracefully.",
        metadata={"source_path": "code.md"},
        source_ref="code.md#section2"
    )


@pytest.fixture
def temp_prompt_file(tmp_path):
    """Create temporary prompt file."""
    prompt_file = tmp_path / "test_prompt.txt"
    prompt_file.write_text(
        "Analyze this text:\n{chunk_text}\n\n"
        "Title: <title>\nSummary: <summary>\nTags: <tags>"
    )
    return str(prompt_file)


# ============================================================================
# Rule-Based Enrichment Tests
# ============================================================================

class TestRuleBasedEnrichment:
    """Test rule-based metadata extraction."""
    
    def test_extract_title_from_heading(self, mock_settings_llm_disabled, sample_chunk_with_heading):
        """Should extract title from markdown heading."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([sample_chunk_with_heading])
        
        assert len(result) == 1
        assert result[0].metadata['title'] == "Introduction to Machine Learning"
        assert result[0].metadata['enriched_by'] == "rule"
    
    def test_extract_title_from_first_line(self, mock_settings_llm_disabled):
        """Should use first line as title if short and appropriate."""
        chunk = Chunk(
            id="chunk_004",
            text="Quick Start Guide\n\nFollow these steps to get started.",
            metadata={"source_path": "guide.md"},
            source_ref="guide.md"
        )
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([chunk])
        
        assert result[0].metadata['title'] == "Quick Start Guide"
    
    def test_extract_title_from_sentence(self, mock_settings_llm_disabled, sample_chunk_simple):
        """Should extract first sentence as title."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([sample_chunk_simple])
        
        # Title should be first sentence without trailing period
        assert result[0].metadata['title'] == "This is a test document about Python programming"
    
    def test_extract_summary_from_text(self, mock_settings_llm_disabled, sample_chunk_with_heading):
        """Should generate summary from first few sentences."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([sample_chunk_with_heading])
        
        assert result[0].metadata['summary']
        assert len(result[0].metadata['summary']) > 0
        assert "Machine learning" in result[0].metadata['summary']
    
    def test_extract_tags_from_capitalized_words(self, mock_settings_llm_disabled, sample_chunk_with_heading):
        """Should extract capitalized words as tags."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([sample_chunk_with_heading])
        
        assert 'tags' in result[0].metadata
        tags = result[0].metadata['tags']
        assert isinstance(tags, list)
        # Should find "Machine" or "Learning" or "Introduction"
        assert any(tag in ['Machine', 'Learning', 'Introduction'] for tag in tags)
    
    def test_extract_tags_from_code_identifiers(self, mock_settings_llm_disabled, sample_chunk_with_code):
        """Should extract code identifiers as tags."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([sample_chunk_with_code])
        
        tags = result[0].metadata['tags']
        # Should find async_fetch
        assert 'async_fetch' in tags or 'getUserById' in tags
    
    def test_metadata_preserved(self, mock_settings_llm_disabled, sample_chunk_simple):
        """Should preserve existing metadata."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([sample_chunk_simple])
        
        assert result[0].metadata['source_path'] == "test.pdf"
        assert 'title' in result[0].metadata
        assert 'summary' in result[0].metadata
        assert 'tags' in result[0].metadata
    
    def test_empty_text_handling(self, mock_settings_llm_disabled):
        """Should handle empty text gracefully."""
        chunk = Chunk(
            id="chunk_empty",
            text="",
            metadata={"source_path": "empty.txt"},
            source_ref="empty.txt"
        )
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([chunk])
        
        assert len(result) == 1
        assert result[0].metadata['title'] == "Untitled"
        assert result[0].metadata['summary'] == ""
        assert result[0].metadata['tags'] == []

    def test_extract_financial_report_metadata_from_filename_and_text(
        self, mock_settings_llm_disabled
    ):
        """Should derive generic financial metadata from inherited metadata and chunk text."""
        chunk = Chunk(
            id="chunk_finance_001",
            text=(
                "<!-- page: 12 -->\n"
                "# 盈利预测\n\n"
                "广联达2024年一季度收入增长稳健。中信证券预计利润率改善。"
            ),
            metadata={
                "source_path": "/tmp/广联达-2024-03-31-公司深度-中信证券.pdf",
                "title": "广联达：数字建筑平台龙头，盈利能力持续修复",
            },
            source_ref="doc_finance",
        )
        enricher = MetadataEnricher(mock_settings_llm_disabled)

        result = enricher.transform([chunk])
        metadata = result[0].metadata

        assert metadata["company_name"] == "广联达"
        assert metadata["report_date"] == "2024-03-31"
        assert metadata["report_type"] == "公司深度"
        assert metadata["broker_name"] == "中信证券"
        assert metadata["document_title"] == "广联达：数字建筑平台龙头，盈利能力持续修复"
        assert metadata["section_title"] == "盈利预测"
        assert metadata["page_num"] == 12
        assert metadata["metadata_schema_version"] == "financial_report_metadata_v1"
        assert metadata["metadata_extractor_provider"] == "rule"
        assert metadata["metadata_evidence"]["company_name"]
        assert metadata["metadata_evidence"]["report_date"]
        assert metadata["doc_profile"]

    def test_financial_llm_json_without_evidence_clears_unsafe_fields(
        self, mock_settings_llm_enabled, sample_chunk_simple, temp_prompt_file
    ):
        """Should not persist unsupported structured fields without evidence in source text."""
        mock_llm = Mock()
        mock_llm.chat.return_value = (
            "{"
            "\"company_name\": \"不存在公司\", "
            "\"report_date\": \"2024-03-31\", "
            "\"report_type\": \"公司深度\", "
            "\"broker_name\": \"未知券商\", "
            "\"document_title\": \"不存在标题\", "
            "\"doc_profile\": \"候选摘要\", "
            "\"evidence\": {"
            "\"company_name\": \"不存在公司\", "
            "\"report_date\": \"2024-03-31\", "
            "\"report_type\": \"公司深度\", "
            "\"broker_name\": \"未知券商\", "
            "\"document_title\": \"不存在标题\""
            "}"
            "}"
        )
        mock_settings_llm_enabled.ingestion.metadata_enricher = {
            "use_llm": True,
            "schema_version": "financial_report_metadata_v1",
        }

        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file,
        )

        result = enricher.transform([sample_chunk_simple])
        metadata = result[0].metadata

        assert metadata["company_name"] in {"", "未明确"}
        assert metadata["broker_name"] in {"", "未明确"}
        assert metadata["document_title"]
        assert metadata["doc_profile"]

    def test_llm_semantic_fields_override_rule_when_evidence_valid(
        self, mock_settings_llm_enabled, temp_prompt_file
    ):
        """Should let LLM override semantic financial fields when evidence is grounded."""
        chunk = Chunk(
            id="chunk_finance_llm_override",
            text=(
                "<!-- page: 3 -->\n"
                "# 核心观点\n\n"
                "伊利股份发布2024年03月31日财报点评。"
                "华泰证券认为公司经营韧性较强。"
            ),
            metadata={
                "source_path": "/tmp/公司研究伊利股份-22022246-更新报告-据华经产业研究院.pdf",
                "title": "公司研究伊利股份：平台化发展未来可期",
            },
            source_ref="finance.pdf#3",
        )
        mock_llm = Mock()
        mock_llm.chat.return_value = (
            "{"
            "\"company_name\": \"伊利股份\", "
            "\"report_date\": \"2024-03-31\", "
            "\"report_type\": \"财报点评\", "
            "\"broker_name\": \"华泰证券\", "
            "\"document_title\": \"伊利股份：平台化发展未来可期\", "
            "\"doc_profile\": \"伊利股份 2024-03-31 财报点评，华泰证券覆盖。\", "
            "\"evidence\": {"
            "\"company_name\": \"伊利股份\", "
            "\"report_date\": \"2024年03月31日\", "
            "\"report_type\": \"财报点评\", "
            "\"broker_name\": \"华泰证券\", "
            "\"document_title\": \"伊利股份：平台化发展未来可期\""
            "}"
            "}"
        )

        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file,
        )

        result = enricher.transform([chunk])
        metadata = result[0].metadata

        assert metadata["company_name"] == "伊利股份"
        assert metadata["report_date"] == "2024-03-31"
        assert metadata["report_type"] == "财报点评"
        assert metadata["doc_profile"] == "伊利股份 2024-03-31 财报点评，华泰证券覆盖。"
        assert metadata["section_title"] == "核心观点"
        assert metadata["page_num"] == 3
        assert metadata["metadata_extractor_provider"] == "rule+llm"

    def test_llm_broker_and_title_require_evidence_validation(
        self, mock_settings_llm_enabled, temp_prompt_file
    ):
        """Should reject unsupported LLM broker/title and keep safe rule values."""
        chunk = Chunk(
            id="chunk_finance_llm_validate",
            text=(
                "<!-- page: 8 -->\n"
                "# 投资建议\n\n"
                "广联达2024年03月31日公司深度。中信证券维持积极判断。"
            ),
            metadata={
                "source_path": "/tmp/广联达-2024-03-31-公司深度-中信证券.pdf",
                "title": "广联达：数字建筑平台龙头，盈利能力持续修复",
            },
            source_ref="finance.pdf#8",
        )
        mock_llm = Mock()
        mock_llm.chat.return_value = (
            "{"
            "\"company_name\": \"广联达\", "
            "\"report_date\": \"2024-03-31\", "
            "\"report_type\": \"公司深度\", "
            "\"broker_name\": \"张三分析师\", "
            "\"document_title\": \"[Table_Rank] 评级：买入\", "
            "\"doc_profile\": \"广联达 2024-03-31 公司深度。\", "
            "\"evidence\": {"
            "\"company_name\": \"广联达\", "
            "\"report_date\": \"2024年03月31日\", "
            "\"report_type\": \"公司深度\", "
            "\"broker_name\": \"张三分析师\", "
            "\"document_title\": \"[Table_Rank] 评级：买入\""
            "}"
            "}"
        )

        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file,
        )

        result = enricher.transform([chunk])
        metadata = result[0].metadata

        assert metadata["broker_name"] == "中信证券"
        assert metadata["document_title"] == "广联达：数字建筑平台龙头，盈利能力持续修复"
        assert metadata["company_name"] == "广联达"
        assert metadata["report_date"] == "2024-03-31"
        assert metadata["report_type"] == "公司深度"
        assert metadata["section_title"] == "投资建议"
        assert metadata["page_num"] == 8


# ============================================================================
# Transform Pipeline Tests
# ============================================================================

class TestTransformPipeline:
    """Test the complete transform pipeline."""
    
    def test_transform_single_chunk(self, mock_settings_llm_disabled, sample_chunk_simple):
        """Should enrich a single chunk."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([sample_chunk_simple])
        
        assert len(result) == 1
        assert result[0].id == sample_chunk_simple.id
        assert result[0].text == sample_chunk_simple.text  # Text unchanged
        assert 'title' in result[0].metadata
        assert 'summary' in result[0].metadata
        assert 'tags' in result[0].metadata
        assert result[0].metadata['enriched_by'] == "rule"
    
    def test_transform_multiple_chunks(self, mock_settings_llm_disabled):
        """Should enrich multiple chunks independently."""
        chunks = [
            Chunk(id=f"chunk_{i}", text=f"Content {i}", metadata={"source_path": f"doc{i}.txt"}, source_ref=f"doc{i}.txt")
            for i in range(5)
        ]
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform(chunks)
        
        assert len(result) == 5
        for i, chunk in enumerate(result):
            assert chunk.id == f"chunk_{i}"
            assert 'title' in chunk.metadata
            assert 'summary' in chunk.metadata
            assert 'tags' in chunk.metadata
    
    def test_transform_empty_list(self, mock_settings_llm_disabled):
        """Should handle empty chunk list."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        result = enricher.transform([])
        
        assert result == []
    
    def test_trace_recording(self, mock_settings_llm_disabled, sample_chunk_simple):
        """Should record processing info in trace context."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        trace = TraceContext(trace_id="test_trace")
        
        enricher.transform([sample_chunk_simple], trace=trace)
        
        # Check trace was recorded
        assert len(trace.stages) > 0
        stage_data = trace.get_stage_data('metadata_enricher')
        assert stage_data is not None
        assert stage_data['total_chunks'] == 1
        assert stage_data['success_count'] == 1


# ============================================================================
# LLM Enhancement Tests
# ============================================================================

class TestLLMEnhancement:
    """Test LLM-based metadata enrichment."""
    
    def test_llm_success_path(self, mock_settings_llm_enabled, sample_chunk_simple, temp_prompt_file):
        """Should use LLM when enabled and successful."""
        mock_llm = Mock()
        mock_llm.chat.return_value = (
            "Title: Python Programming Guide\n"
            "Summary: A comprehensive guide to Python programming covering basic concepts and syntax.\n"
            "Tags: Python, programming, basics, tutorial"
        )
        
        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file
        )
        
        result = enricher.transform([sample_chunk_simple])
        
        assert len(result) == 1
        assert result[0].metadata['title'] == "Python Programming Guide"
        assert "comprehensive guide" in result[0].metadata['summary']
        assert "Python" in result[0].metadata['tags']
        assert result[0].metadata['enriched_by'] == "llm"
        mock_llm.chat.assert_called_once()
    
    def test_llm_fallback_on_failure(self, mock_settings_llm_enabled, sample_chunk_simple, temp_prompt_file):
        """Should fallback to rule-based on LLM failure."""
        mock_llm = Mock()
        mock_llm.chat.side_effect = Exception("API Error")
        
        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file
        )
        
        result = enricher.transform([sample_chunk_simple])
        
        assert len(result) == 1
        assert result[0].metadata['enriched_by'] == "rule"
        assert 'enrich_fallback_reason' in result[0].metadata
        assert result[0].metadata['enrich_fallback_reason'] == "llm_failed"
        # Should still have valid metadata from rule-based
        assert result[0].metadata['title']
        assert result[0].metadata['summary']
    
    def test_llm_fallback_on_empty_response(self, mock_settings_llm_enabled, sample_chunk_simple, temp_prompt_file):
        """Should fallback to rule-based when LLM returns empty response."""
        mock_llm = Mock()
        mock_llm.chat.return_value = ""
        
        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file
        )
        
        result = enricher.transform([sample_chunk_simple])
        
        assert result[0].metadata['enriched_by'] == "rule"
        assert 'enrich_fallback_reason' in result[0].metadata
    
    def test_llm_trace_recording(self, mock_settings_llm_enabled, sample_chunk_simple, temp_prompt_file):
        """Should record LLM calls in trace context."""
        mock_llm = Mock()
        mock_llm.chat.return_value = (
            "Title: Test\nSummary: Test summary\nTags: test"
        )
        
        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file
        )
        trace = TraceContext(trace_id="test_llm_trace")
        
        enricher.transform([sample_chunk_simple], trace=trace)
        
        # Should have both llm_enrich and metadata_enricher stages
        assert trace.get_stage_data('llm_enrich') is not None
        assert trace.get_stage_data('metadata_enricher') is not None

    def test_llm_prompt_sanitizes_image_placeholders(
        self, mock_settings_llm_enabled, temp_prompt_file
    ):
        """Should remove image placeholder noise before sending text to the LLM."""
        chunk = Chunk(
            id="chunk_img_noise",
            text=(
                "[IMAGE: img_001]\n\n"
                "公司聚焦数字能源业务。\n\n"
                "[IMAGE: img_002]\n"
                "2024年收入保持增长。"
            ),
            metadata={"source_path": "report.json", "title": "某公司研究报告"},
            source_ref="report#1",
        )
        mock_llm = Mock()
        mock_llm.chat.return_value = (
            "Title: 某公司数字能源业务\n"
            "Summary: 分析公司数字能源业务与收入增长。\n"
            "Tags: 数字能源, 收入增长"
        )

        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            llm=mock_llm,
            prompt_path=temp_prompt_file
        )

        enricher.transform([chunk])

        sent_prompt = mock_llm.chat.call_args.args[0][0].content
        assert "[IMAGE:" not in sent_prompt
        assert "公司聚焦数字能源业务" in sent_prompt
        assert "2024年收入保持增长" in sent_prompt


# ============================================================================
# Prompt Loading Tests
# ============================================================================

class TestPromptLoading:
    """Test prompt template loading."""
    
    def test_load_existing_prompt(self, mock_settings_llm_enabled, temp_prompt_file):
        """Should load prompt from file."""
        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            prompt_path=temp_prompt_file
        )
        
        prompt = enricher._load_prompt()
        
        assert prompt
        assert "{chunk_text}" in prompt
    
    def test_prompt_cached_after_first_load(self, mock_settings_llm_enabled, temp_prompt_file):
        """Should cache prompt after first load."""
        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            prompt_path=temp_prompt_file
        )
        
        prompt1 = enricher._load_prompt()
        prompt2 = enricher._load_prompt()
        
        assert prompt1 is prompt2  # Same object (cached)
    
    def test_missing_prompt_file(self, mock_settings_llm_enabled):
        """Should raise FileNotFoundError for missing prompt."""
        enricher = MetadataEnricher(
            mock_settings_llm_enabled,
            prompt_path="/nonexistent/prompt.txt"
        )
        
        with pytest.raises(FileNotFoundError):
            enricher._load_prompt()

    def test_prompt_path_from_settings_is_honored(self, mock_settings_llm_enabled, temp_prompt_file):
        """Should read prompt path from metadata enricher config when not passed explicitly."""
        mock_settings_llm_enabled.ingestion.metadata_enricher = {
            "use_llm": True,
            "prompt_path": temp_prompt_file,
        }
        enricher = MetadataEnricher(mock_settings_llm_enabled)

        prompt = enricher._load_prompt()

        assert prompt.startswith("Analyze this text:")


# ============================================================================
# Atomic Processing Tests
# ============================================================================

class TestAtomicProcessing:
    """Test that failures in one chunk don't affect others."""
    
    def test_exception_in_one_chunk_preserves_minimal_metadata(self, mock_settings_llm_disabled):
        """Should provide minimal metadata for failed chunks."""
        chunks = [
            Chunk(id="chunk_good", text="Valid content", metadata={"source_path": "good.txt"}, source_ref="good.txt"),
            Chunk(id="chunk_bad", text=None, metadata={"source_path": "bad.txt"}, source_ref="bad.txt"),  # Will cause error
            Chunk(id="chunk_good2", text="More valid content", metadata={"source_path": "good2.txt"}, source_ref="good2.txt"),
        ]
        
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        # Should not raise exception
        result = enricher.transform(chunks)
        
        assert len(result) == 3
        # First and third should be enriched normally
        assert result[0].metadata['enriched_by'] == "rule"
        assert result[2].metadata['enriched_by'] == "rule"
        # Second should have error metadata
        assert result[1].metadata['enriched_by'] == "error"
        assert 'enrich_error' in result[1].metadata
        assert result[1].metadata['title'] == 'Untitled'


# ============================================================================
# Configuration Tests
# ============================================================================

class TestConfiguration:
    """Test configuration handling."""
    
    def test_use_llm_disabled_by_default(self):
        """Should default to rule-based when LLM not configured."""
        settings = Mock(spec=Settings)
        settings.ingestion = Mock()
        settings.ingestion.metadata_enricher = {}
        
        enricher = MetadataEnricher(settings)
        
        assert enricher.use_llm is False
    
    def test_lazy_llm_initialization(self, mock_settings_llm_enabled):
        """Should initialize LLM lazily when first accessed."""
        with patch('src.ingestion.transform.metadata_enricher.LLMFactory.create') as mock_create:
            mock_llm = Mock()
            mock_create.return_value = mock_llm
            
            enricher = MetadataEnricher(mock_settings_llm_enabled)
            
            # Should not create LLM yet
            mock_create.assert_not_called()
            
            # Access llm property
            _ = enricher.llm
            
            # Now should create
            mock_create.assert_called_once()
    
    def test_llm_init_failure_disables_llm(self, mock_settings_llm_enabled):
        """Should disable LLM on initialization failure."""
        with patch('src.ingestion.transform.metadata_enricher.LLMFactory.create') as mock_create:
            mock_create.side_effect = Exception("Init failed")
            
            enricher = MetadataEnricher(mock_settings_llm_enabled)
            
            # Access llm property (will trigger init)
            _ = enricher.llm
            
            # Should disable LLM after failure
            assert enricher.use_llm is False


# ============================================================================
# Response Parsing Tests
# ============================================================================

class TestResponseParsing:
    """Test LLM response parsing."""
    
    def test_parse_well_formatted_response(self, mock_settings_llm_disabled):
        """Should parse properly formatted LLM response."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        response = (
            "Title: Data Science Fundamentals\n"
            "Summary: An introduction to data science covering statistics, machine learning, and data visualization.\n"
            "Tags: data science, statistics, machine learning, visualization"
        )
        
        metadata = enricher._parse_llm_response(response)
        
        assert metadata['title'] == "Data Science Fundamentals"
        assert "introduction to data science" in metadata['summary']
        assert "data science" in metadata['tags']
        assert len(metadata['tags']) == 4
    
    def test_parse_missing_fields(self, mock_settings_llm_disabled):
        """Should handle missing fields gracefully."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        response = "Title: Just a Title"
        
        metadata = enricher._parse_llm_response(response)
        
        assert metadata['title'] == "Just a Title"
        assert metadata['summary']  # Should have fallback
        assert isinstance(metadata['tags'], list)

    def test_parse_fenced_json_financial_response(self, mock_settings_llm_disabled):
        """Should parse JSON payloads wrapped in markdown fences."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)

        response = (
            "```json\n"
            "{\n"
            '  "company_name": "广联达",\n'
            '  "report_date": "2024-03-31",\n'
            '  "report_type": "公司深度",\n'
            '  "broker_name": "中信证券",\n'
            '  "document_title": "广联达：数字建筑平台龙头",\n'
            '  "doc_profile": "分析广联达数字建筑平台业务与盈利修复。",\n'
            '  "tags": ["数字建筑", "SaaS"],\n'
            '  "evidence": {\n'
            '    "company_name": "广联达",\n'
            '    "report_date": "2024年03月31日",\n'
            '    "report_type": "公司深度",\n'
            '    "broker_name": "中信证券",\n'
            '    "document_title": "广联达：数字建筑平台龙头"\n'
            "  }\n"
            "}\n"
            "```"
        )

        metadata = enricher._parse_llm_response(
            response,
            source_text="广联达2024年03月31日公司深度。中信证券覆盖。",
            source_metadata={"title": "广联达：数字建筑平台龙头"},
        )

        assert metadata["title"] == "广联达：数字建筑平台龙头"
        assert metadata["summary"] == "分析广联达数字建筑平台业务与盈利修复。"
        assert metadata["tags"] == ["数字建筑", "SaaS"]
        assert metadata["company_name"] == "广联达"
        assert metadata["broker_name"] == "中信证券"
    
    def test_parse_malformed_response(self, mock_settings_llm_disabled):
        """Should handle malformed response."""
        enricher = MetadataEnricher(mock_settings_llm_disabled)
        
        response = "This is not formatted correctly at all"
        
        metadata = enricher._parse_llm_response(response)
        
        assert metadata['title'] == "Untitled"  # Fallback
        assert metadata['summary']  # Should use raw response as summary
        assert isinstance(metadata['tags'], list)
