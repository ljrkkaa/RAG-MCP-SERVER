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
    """Build a document profile from filename metadata plus Ollama summaries."""

    _llm_profile_keys = ("toc_keywords", "abstract", "key_metrics")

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
        report_date = self._extract_date_from_filename(document_title) or UNKNOWN
        llm_profile = self._build_llm_profile(source_window, document_title)

        metadata: dict[str, Any] = {
            "doc_id": document.id,
            "cache_doc_id": self._cache_doc_id(cache_dir, source_path, document.id),
            "doc_hash": document.metadata.get("doc_hash", document.id),
            "cache_dir": cache_dir,
            "source_path": source_path,
            "file_name": file_name,
            "document_title": document_title,
            "report_date": report_date,
            "toc_keywords": self._profile_value(llm_profile, "toc_keywords"),
            "abstract": self._profile_value(llm_profile, "abstract"),
            "key_metrics": self._profile_value(llm_profile, "key_metrics"),
            "loader": document.metadata.get("loader", ""),
            "mineru_output_dir": cache_dir,
            "profile_version": "filename_ollama_v1",
        }

        profile_text = self._format_profile_text(metadata)
        return DocumentProfile(doc_id=document.id, text=profile_text, metadata=metadata)

    def _extract_title_from_filename(self, source: Path) -> str:
        title = source.stem or source.name
        return title.removesuffix("_origin").strip() or source.name

    def _extract_date_from_filename(self, title: str) -> str | None:
        match = re.search(r"(20\d{2})年(\d{1,2})月", title)
        if match:
            year, month = match.groups()
            return f"{int(year):04d}-{int(month):02d}"

        match = re.search(r"(\d{2})(\d{2})(\d{2})(?:\d{1,2}页)?", title)
        if not match:
            return None

        year, month, day = match.groups()
        return f"20{int(year):02d}-{int(month):02d}-{int(day):02d}"

    def _build_llm_profile(self, source_window: str, document_title: str) -> dict[str, str]:
        if not self.use_llm_fallback or self.llm is None or not source_window:
            return {}

        prompt = (
            "/no_think\n"
            "你是文档画像总结器。只根据给定 Markdown 前文生成紧凑 JSON，禁止编造未出现的信息。"
            "不要抽取公司名、股票代码或发布日期；这些字段不需要输出。"
            "字段含义：toc_keywords=3到8个主题关键词；abstract=100到180字摘要；"
            "key_metrics=文中出现的指标、指数、比率、维度、统计口径或关键观察项。"
            "只输出 JSON，不要 Markdown。"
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

    def _format_profile_text(self, metadata: dict[str, Any]) -> str:
        return "\n".join(
            [
                f"报告标题：{metadata['document_title']}",
                f"发布日期：{metadata['report_date']}",
                f"目录关键词：{metadata['toc_keywords']}",
                f"摘要：{metadata['abstract']}",
                f"高频指标：{metadata['key_metrics']}",
            ]
        )

    def _cache_doc_id(self, cache_dir: str, source_path: str, doc_id: str) -> str:
        raw = cache_dir or source_path or doc_id
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"cache_{digest}"
