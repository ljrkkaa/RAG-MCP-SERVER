from pathlib import Path

from src.core.types import Document
from src.ingestion.transform.document_profiler import DocumentProfiler
from src.libs.llm.base_llm import ChatResponse


class FakeProfileLLM:
    def __init__(self, content: str) -> None:
        self.content = content
        self.messages = []
        self.kwargs = []

    def chat(self, messages, trace=None, **kwargs):
        self.messages.append(messages)
        self.kwargs.append(kwargs)
        return ChatResponse(content=self.content, model="fake-profile-llm")


def test_document_profiler_uses_pdf_filename_for_title_and_date() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "传音控股",
          "report_date": "2025-07-16",
          "report_type": "公司研究报告",
          "toc_keywords": "全球化布局, 多元化品类扩张, 风险提示",
          "abstract": "报告总结传音控股全球化布局、多元化品类扩张和生态链延伸带来的成长空间。",
          "key_metrics": "主营收入, 净利润, ROE, CAGR"
        }
        """
    )
    source_path = Path("data/mineru/report/hybrid_auto/传音控股-公司研究报告-25071636页_origin.pdf")
    document = Document(
        id="doc_test",
        text=(
            "# “非洲手机领军者”多元化布局，品类扩张+生态链延伸打开成长空间\n\n"
            "2025 年 07 月 16 日\n\n"
            "传音控股(688036.SH)\n\n"
            "# 内容目录\n\n"
            "1. 全球化布局\n\n2. 多元化品类扩张\n\n3. 风险提示\n\n"
        ),
        metadata={
            "source_path": str(source_path),
            "mineru_output_dir": "data/mineru/report/hybrid_auto",
            "doc_hash": "abc123",
            "loader": "mineru_cached",
        },
    )

    profile = DocumentProfiler(llm=llm, use_llm_fallback=True).build(document)

    assert profile.doc_id == "doc_test"
    assert profile.metadata["cache_doc_id"].startswith("cache_")
    assert profile.metadata["document_title"] == "传音控股-公司研究报告-25071636页"
    assert profile.metadata["report_date"] == "2025-07-16"
    assert profile.metadata["company_name"] == "传音控股"
    assert profile.metadata["report_type"] == "公司研究报告"
    assert profile.metadata["report_year"] == "2025"
    assert profile.metadata["toc_keywords"] == "全球化布局, 多元化品类扩张, 风险提示"
    assert profile.metadata["key_metrics"] == "主营收入, 净利润, ROE, CAGR"
    assert profile.text.splitlines()[0] == "报告标题：传音控股-公司研究报告-25071636页"
    assert "公司：传音控股" in profile.text
    assert "报告类型：公司研究报告" in profile.text


def test_document_profiler_uses_markdown_filename_for_title() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "广联达",
          "report_date": "2025-06-03",
          "report_type": "公司动态报告",
          "toc_keywords": "造价云化, 施工产品, AI应用",
          "abstract": "报告概括广联达业务触底反转以及 AI 对软件产品矩阵的拉动。",
          "key_metrics": "营业收入, 毛利率"
        }
        """
    )
    source_path = Path("data/mineru/广联达-公司动态报告触底反转向AI而生-25060315页.md")
    document = Document(
        id="doc_markdown",
        text="# 正文标题不应作为画像标题\n\n2020 年 01 月 01 日\n\n正文内容",
        metadata={"source_path": str(source_path), "mineru_output_dir": "data/mineru/广联达"},
    )

    profile = DocumentProfiler(llm=llm, use_llm_fallback=True).build(document)

    assert profile.metadata["document_title"] == "广联达-公司动态报告触底反转向AI而生-25060315页"
    assert profile.metadata["report_date"] == "2025-06-03"
    assert profile.metadata["file_name"] == source_path.name
    assert "正文标题不应作为画像标题" not in profile.text.splitlines()[0]


def test_document_profiler_extracts_month_date_from_filename_title() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "",
          "report_date": "2018年10月",
          "report_type": "指数报告",
          "toc_keywords": "消费升级, 食品消费, 城市消费",
          "abstract": "报告总结伊利中国消费升级指数，覆盖食品饮料、品质消费和城市消费结构。",
          "key_metrics": "消费升级指数, 消费指数"
        }
        """
    )
    source_path = Path(
        "data/mineru/aisumercamp/财新2018年10月伊利中国消费升级指数报告18页_origin.pdf"
    )
    document = Document(
        id="doc_caixin",
        text="# 伊利中国消费升级指数\n\n正文里的标题不会覆盖文件名标题。",
        metadata={"source_path": str(source_path), "mineru_output_dir": "data/mineru/caixin"},
    )

    profile = DocumentProfiler(llm=llm, use_llm_fallback=True).build(document)

    assert profile.metadata["document_title"] == "财新2018年10月伊利中国消费升级指数报告18页"
    assert profile.metadata["report_date"] == "2018-10"
    assert profile.metadata["company_name"] == "未明确"
    assert profile.metadata["report_type"] == "指数报告"
    assert profile.metadata["toc_keywords"] == "消费升级, 食品消费, 城市消费"


def test_document_profiler_uses_llm_business_fields_with_normalization() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "  传音控股  ",
          "report_date": "2025年07月16日",
          "report_type": "  公司研究报告  ",
          "toc_keywords": "模型关键词",
          "abstract": "模型摘要",
          "key_metrics": "模型指标"
        }
        """
    )
    document = Document(
        id="doc_model_first",
        text="2025 年 07 月 16 日\n\n传音控股(688036.SH)\n\n# 内容目录\n\n1. 全球化布局\n",
        metadata={
            "source_path": "data/mineru/report/hybrid_auto/传音控股-公司研究报告-25071636页_origin.pdf"
        },
    )

    profile = DocumentProfiler(llm=llm, use_llm_fallback=True).build(document)

    assert profile.metadata["company_name"] == "传音控股"
    assert profile.metadata["report_date"] == "2025-07-16"
    assert profile.metadata["report_type"] == "公司研究报告"
    assert profile.metadata["report_year"] == "2025"
    assert profile.metadata["toc_keywords"] == "模型关键词"
    assert profile.metadata["abstract"] == "模型摘要"
    assert profile.metadata["key_metrics"] == "模型指标"


def test_document_profiler_limits_llm_prompt_to_first_window() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "",
          "report_date": "",
          "report_type": "专题观察",
          "toc_keywords": "大模型训练, 推理芯片, 数据中心",
          "abstract": "报告围绕大模型训练、推理芯片和数据中心能耗，概括算力基础设施建设节奏。",
          "key_metrics": "算力需求, 能耗, 服务器集群"
        }
        """
    )
    document = Document(
        id="doc_llm",
        text=(
            "# AI算力专题观察\n\n"
            "本文围绕大模型训练、推理芯片、服务器集群和数据中心能耗展开。"
            + "前文内容" * 600
            + "超过两千字后不应进入提示。" * 300
        ),
        metadata={"source_path": "data/mineru/topic/hybrid_auto/AI算力专题观察.pdf"},
    )

    profile = DocumentProfiler(llm=llm, use_llm_fallback=True).build(document)

    assert profile.metadata["document_title"] == "AI算力专题观察"
    assert profile.metadata["report_date"] == "未明确"
    assert profile.metadata["toc_keywords"] == "大模型训练, 推理芯片, 数据中心"
    assert "超过两千字后不应进入提示" not in llm.messages[0][1].content
    assert "文件名常见模式可能包含以下线索" in llm.messages[0][1].content
    assert "company_name" in llm.messages[0][1].content
    assert list(_business_profile_keys(profile.metadata)) == [
        "report_type",
        "document_title",
        "toc_keywords",
        "abstract",
        "key_metrics",
    ]


def test_document_profiler_disables_thinking_and_uses_configured_token_budget() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "",
          "report_date": "",
          "report_type": "",
          "toc_keywords": "关键词",
          "abstract": "摘要",
          "key_metrics": "指标"
        }
        """
    )
    document = Document(
        id="doc_prompt",
        text="# 正文",
        metadata={"source_path": "data/mineru/topic/hybrid_auto/AI算力专题观察.pdf"},
    )

    DocumentProfiler(
        llm=llm,
        use_llm_fallback=True,
        llm_max_tokens=2048,
    ).build(document)

    assert llm.messages[0][0].content.startswith("/no_think")
    assert llm.messages[0][1].content.startswith("/no_think")
    assert llm.kwargs[0]["max_tokens"] == 2048


def test_document_profiler_falls_back_when_llm_is_unavailable() -> None:
    document = Document(
        id="doc_no_llm",
        text=(
            "# AI算力专题观察\n\n"
            "本文围绕大模型训练、推理芯片、服务器集群和数据中心能耗展开，讨论算力基础设施。"
        ),
        metadata={"source_path": "data/mineru/topic/hybrid_auto/AI算力专题观察.pdf"},
    )

    profile = DocumentProfiler().build(document)

    assert profile.metadata["document_title"] == "AI算力专题观察"
    assert profile.metadata["report_date"] == "未明确"
    assert profile.metadata["toc_keywords"] == "未明确"
    assert profile.metadata["abstract"] == "未明确"
    assert profile.metadata["key_metrics"] == "未明确"
    assert "公司：" not in profile.text


def test_document_profiler_does_not_rule_fill_missing_llm_fields() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "",
          "report_date": "",
          "report_type": "",
          "abstract": "模型只返回摘要，其余字段应该保持未明确。"
        }
        """
    )
    document = Document(
        id="doc_partial_llm",
        text=(
            "# 内容目录\n\n"
            "1. 全球化布局\n\n"
            "2. 多元化品类扩张\n\n"
            "主营收入 净利润 每股收益 市盈率 市净率 ROE CAGR\n"
        ),
        metadata={
            "source_path": "data/mineru/report/hybrid_auto/传音控股-公司研究报告-25071636页_origin.pdf"
        },
    )

    profile = DocumentProfiler(llm=llm, use_llm_fallback=True).build(document)

    assert profile.metadata["document_title"] == "传音控股-公司研究报告-25071636页"
    assert profile.metadata["report_date"] == "未明确"
    assert profile.metadata["company_name"] == "未明确"
    assert profile.metadata["report_type"] == "未明确"
    assert profile.metadata["report_year"] == "未明确"
    assert profile.metadata["abstract"] == "模型只返回摘要，其余字段应该保持未明确。"
    assert profile.metadata["toc_keywords"] == "未明确"
    assert profile.metadata["key_metrics"] == "未明确"


def test_document_profiler_normalizes_compact_structured_date() -> None:
    llm = FakeProfileLLM(
        """
        {
          "company_name": "广联达",
          "report_date": "20200821",
          "report_type": "公司研究报告",
          "toc_keywords": "产品矩阵, 数字建造, SaaS",
          "abstract": "摘要",
          "key_metrics": "收入, 利润"
        }
        """
    )
    document = Document(
        id="doc_compact_date",
        text="# 正文",
        metadata={
            "source_path": "data/mineru/sample/hybrid_auto/公司研究广联达-波士顿产品矩阵接力成长-2020082139页.pdf"
        },
    )

    profile = DocumentProfiler(llm=llm, use_llm_fallback=True).build(document)

    assert profile.metadata["company_name"] == "广联达"
    assert profile.metadata["report_type"] == "公司研究报告"
    assert profile.metadata["report_date"] == "2020-08-21"
    assert profile.metadata["report_year"] == "2020"


def _business_profile_keys(metadata: dict) -> list[str]:
    internal = {
        "doc_id",
        "cache_doc_id",
        "doc_hash",
        "cache_dir",
        "source_path",
        "file_name",
        "loader",
        "mineru_output_dir",
        "profile_version",
    }
    ordered = [
        "company_name",
        "report_year",
        "report_type",
        "document_title",
        "report_date",
        "toc_keywords",
        "abstract",
        "key_metrics",
        "stock_code",
        "broker_name",
    ]
    return [
        key
        for key in ordered
        if key in metadata and key not in internal and metadata.get(key) != "未明确"
    ]
