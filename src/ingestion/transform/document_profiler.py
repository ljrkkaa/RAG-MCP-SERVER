"""Build compact document-level retrieval profiles."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.core.types import Document, DocumentProfile
from src.libs.llm.base_llm import Message

UNKNOWN = "未明确"


class DocumentProfiler:
    """Build a document profile from filename context plus Ollama summaries."""

    _llm_profile_keys = (
        "company_name",
        "report_date",
        "report_type",
        "toc_keywords",
        "abstract",
        "key_metrics",
    )

    def __init__(
        self,
        llm: Any | None = None,
        use_llm_fallback: bool = False,
        fallback_source_chars: int = 2000,
        llm_max_tokens: int = 2048,
    ) -> None:
        self.llm = llm
        self.use_llm_fallback = use_llm_fallback
        self.fallback_source_chars = fallback_source_chars
        self.llm_max_tokens = llm_max_tokens

    def build(self, document: Document) -> DocumentProfile:
        source_path = str(document.metadata.get("source_path", ""))
        source = Path(source_path) if source_path else Path(document.id)
        cache_dir = str(document.metadata.get("mineru_output_dir") or source.parent)
        file_name = source.name
        source_window = (document.text or "")[: self.fallback_source_chars].strip()
        document_title = self._extract_title_from_filename(source)
        evidence_text = "\n".join(part for part in (document_title, source_window) if part)

        llm_profile = self._build_llm_profile(source_window, document_title)
        company_name = self._normalize_profile_field(
            llm_profile.get("company_name"),
            evidence_text,
        )
        report_date = self._normalize_report_date(
            llm_profile.get("report_date"),
            evidence_text,
        )
        report_type = self._normalize_profile_field(
            llm_profile.get("report_type"),
            evidence_text,
        )
        report_year = self._extract_report_year(report_date)

        metadata: dict[str, Any] = {
            "doc_id": document.id,
            "cache_doc_id": self._cache_doc_id(cache_dir, source_path, document.id),
            "doc_hash": document.metadata.get("doc_hash", document.id),
            "cache_dir": cache_dir,
            "source_path": source_path,
            "file_name": file_name,
            "document_title": document_title,
            "company_name": company_name,
            "report_date": report_date,
            "report_year": report_year,
            "report_type": report_type,
            "stock_code": self._extract_stock_code(document_title),
            "broker_name": self._extract_broker_name(document_title),
            "toc_keywords": self._profile_value(llm_profile, "toc_keywords"),
            "abstract": self._profile_value(llm_profile, "abstract"),
            "key_metrics": self._profile_value(llm_profile, "key_metrics"),
            "loader": document.metadata.get("loader", ""),
            "mineru_output_dir": cache_dir,
            "profile_version": "filename_ollama_v3",
        }

        profile_text = self._format_profile_text(metadata)
        return DocumentProfile(doc_id=document.id, text=profile_text, metadata=metadata)

    def _extract_title_from_filename(self, source: Path) -> str:
        title = source.stem or source.name
        return title.removesuffix("_origin").strip() or source.name

    def _build_llm_profile(self, source_window: str, document_title: str) -> dict[str, str]:
        if not self.use_llm_fallback or self.llm is None or not source_window:
            return {}

        prompt = (
            "/no_think\n"
            "你是文档画像结构化提取器。只根据给定文件名标题和 Markdown 前文输出紧凑 JSON，"
            "禁止编造未出现或无法合理判断的信息。"
            "文件名常见模式可能包含以下线索，但不是必须命中："
            "1. 可能形如“公司名-报告类型-标题-YYMMDDxx页”；"
            "1a. 也可能形如“公司研究公司名-标题-YYMMDDxx页”这类省略连接符的形式；"
            "2. 也可能包含“YYYY年MM月”或“YYYY年MM月DD日”；"
            "3. 页码、扫描批次号、cache 后缀不是报告日期或公司名。"
            "请结合文件名和正文前文，提取 company_name、report_date、report_type、"
            "toc_keywords、abstract、key_metrics。"
            "report_date 仅在能判断时输出，优先用 YYYY-MM-DD，其次 YYYY-MM；"
            "report_type 请尽量输出完整类别短语，如“公司研究报告”“公司动态报告”“行业报告”"
            "“专题报告”“专题观察”；若文件名是“公司研究公司名-标题”这类省略写法，"
            "可以规范化为“公司研究报告”。不要只输出“公司研究”“行业”等截断词，"
            "除非原文确实只有该短语且无法合理补全。"
            f"无法确认的字段输出“{UNKNOWN}”。"
            "toc_keywords 输出 3 到 8 个主题关键词；"
            "abstract 输出 100 到 180 字摘要；"
            "key_metrics 输出文中出现的指标、指数、比率、维度、统计口径或关键观察项。"
            "只输出 JSON，不要 Markdown，不要额外解释。"
            f"\n\n文件名标题：{document_title}\n\nMarkdown 前文：\n{source_window}"
        )
        try:
            response = self.llm.chat(
                [
                    Message(role="system", content="/no_think\n你只输出合法 JSON。"),
                    Message(role="user", content=prompt),
                ],
                temperature=0.0,
                max_tokens=self.llm_max_tokens,
            )
            return self._parse_llm_profile(response.content)
        except Exception:
            return {}

    def _parse_llm_profile(self, content: str) -> dict[str, str]:
        text = content.strip()
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            text = match.group(0)

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return {}
        if not isinstance(data, dict):
            return {}

        parsed: dict[str, str] = {}
        for key in self._llm_profile_keys:
            value = data.get(key)
            if isinstance(value, list):
                value = ", ".join(str(item).strip() for item in value if str(item).strip())
            if isinstance(value, str) and value.strip():
                parsed[key] = value.strip()
        return parsed

    def _profile_value(self, llm_profile: dict[str, str], key: str) -> str:
        value = llm_profile.get(key, "").strip()
        return value if value else UNKNOWN

    def _normalize_profile_field(self, value: str | None, evidence_text: str) -> str:
        normalized = self._normalize_unknownable_text(value)
        if normalized == UNKNOWN:
            return UNKNOWN
        return normalized if self._context_contains_phrase(evidence_text, normalized) else UNKNOWN

    def _normalize_report_date(self, value: str | None, evidence_text: str) -> str:
        normalized = self._normalize_unknownable_text(value)
        if normalized == UNKNOWN:
            return UNKNOWN

        text = re.sub(r"\s+", "", normalized)
        normalized_date = self._match_normalized_date(text)
        if normalized_date == UNKNOWN:
            return UNKNOWN
        supported_dates = self._extract_supported_dates(evidence_text)
        return normalized_date if normalized_date in supported_dates else UNKNOWN

    def _normalize_unknownable_text(self, value: str | None) -> str:
        if not value:
            return UNKNOWN

        text = value.strip()
        if not text or text in {UNKNOWN, "未知", "不明确", "N/A", "NA", "None", "null", "-"}:
            return UNKNOWN
        return text

    def _match_normalized_date(self, compact: str) -> str:
        patterns = (
            (r"^(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})(?:日)?$", 3),
            (r"^(20\d{2})[-/.年](\d{1,2})(?:月)?$", 2),
            (r"^(20\d{2})(\d{2})(\d{2})$", 3),
            (r"^(20\d{2})(\d{2})$", 2),
        )
        for pattern, parts in patterns:
            match = re.match(pattern, compact)
            if not match:
                continue
            year = int(match.group(1))
            month = int(match.group(2))
            if not 1 <= month <= 12:
                return UNKNOWN
            if parts == 2:
                return f"{year:04d}-{month:02d}"
            day = int(match.group(3))
            if not 1 <= day <= 31:
                return UNKNOWN
            return f"{year:04d}-{month:02d}-{day:02d}"
        return UNKNOWN

    def _context_contains_phrase(self, evidence_text: str, phrase: str) -> bool:
        compact_evidence = re.sub(r"\s+", "", evidence_text)
        compact_phrase = re.sub(r"\s+", "", phrase)
        return bool(compact_phrase) and compact_phrase in compact_evidence

    def _extract_supported_dates(self, evidence_text: str) -> set[str]:
        supported: set[str] = set()
        compact = re.sub(r"\s+", "", evidence_text)

        for year, month, day in re.findall(r"(20\d{2})年(\d{1,2})月(\d{1,2})日", compact):
            supported.add(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
        for year, month in re.findall(r"(20\d{2})年(\d{1,2})月", compact):
            supported.add(f"{int(year):04d}-{int(month):02d}")
        for year, month, day in re.findall(r"(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})", compact):
            supported.add(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
        for year, month in re.findall(r"(20\d{2})[-/.](\d{1,2})(?![-/.\\d])", compact):
            supported.add(f"{int(year):04d}-{int(month):02d}")
        for year, month, day in re.findall(r"(20\d{2})(\d{2})(\d{2})(?:\d{1,3}页)?", compact):
            supported.add(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
        for year, month, day in re.findall(r"(?<!\d)(\d{2})(\d{2})(\d{2})(?:\d{1,3}页)?", compact):
            supported.add(f"20{int(year):02d}-{int(month):02d}-{int(day):02d}")

        return supported

    def _format_profile_text(self, metadata: dict[str, Any]) -> str:
        lines = [f"报告标题：{metadata['document_title']}"]
        if metadata.get("company_name") and metadata["company_name"] != UNKNOWN:
            lines.append(f"公司：{metadata['company_name']}")
        if metadata.get("report_type") and metadata["report_type"] != UNKNOWN:
            lines.append(f"报告类型：{metadata['report_type']}")
        lines.extend(
            [
                f"发布日期：{metadata['report_date']}",
                f"目录关键词：{metadata['toc_keywords']}",
                f"摘要：{metadata['abstract']}",
                f"高频指标：{metadata['key_metrics']}",
            ]
        )
        return "\n".join(lines)

    def _extract_report_year(self, report_date: str) -> str:
        if report_date and report_date != UNKNOWN and report_date[:4].isdigit():
            return report_date[:4]
        return UNKNOWN

    def _extract_stock_code(self, title: str) -> str:
        match = re.search(r"\((\d{6}\.(?:SH|SZ|BJ))\)", title, flags=re.IGNORECASE)
        return match.group(1) if match else UNKNOWN

    def _extract_broker_name(self, title: str) -> str:
        match = re.search(r"([^\-]+证券)", title)
        return match.group(1).strip() if match else UNKNOWN

    def _cache_doc_id(self, cache_dir: str, source_path: str, doc_id: str) -> str:
        raw = cache_dir or source_path or doc_id
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"cache_{digest}"
