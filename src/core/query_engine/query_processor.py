"""Query Processor for preprocessing user queries.

This module provides query preprocessing functionality including:
- Keyword extraction using rule-based tokenization
- Optional stopword filtering (configured externally via settings)
- Filter parsing from query syntax (e.g., "collection:docs")
- Query normalization and cleaning
- Optional LLM-based query rewriting

Design Principles:
- Rule-based first: Use simple, deterministic rules for reliability
- LLM-augmented: Complex tasks (rewrite, intent) delegated to LLM
- Extensible: Easy to add synonym expansion or LLM-based processing later
- Configuration-driven: All parameters configurable via settings
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Set

import jieba

from src.libs.llm.base_llm import BaseLLM, Message
from src.core.types import ProcessedQuery


# Pattern for filter syntax: key:value
FILTER_PATTERN: Pattern = re.compile(r'(\w+):([^\s]+)')
CHINESE_STOPWORDS: Set[str] = {
    "的", "了", "和", "是", "在", "与", "及", "请", "问", "如何", "什么", "哪些",
}
ENGLISH_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "for", "how", "in", "is", "of", "on", "or", "the",
    "to", "what", "which",
}
DEFAULT_STOPWORDS: Set[str] = CHINESE_STOPWORDS | ENGLISH_STOPWORDS


@dataclass
class QueryProcessorConfig:
    """Configuration for QueryProcessor.

    Attributes:
        stopwords: Set of words to filter out. Empty by default; populate via
            settings (e.g. from a stopwords file) when needed.
        min_keyword_length: Minimum length for a keyword to be included.
        max_keywords: Maximum number of keywords to extract.
        enable_filter_parsing: Whether to parse filter syntax from query.
        allowed_filter_keys: Whitelist of metadata filter keys accepted from
            LLM rewrite output. None means accept all keys.
        rewrite_enabled: Whether to enable LLM-based query rewriting.
        max_sub_queries: Maximum number of sub-queries to generate.
        prompt_path: Path to the rewrite prompt template file.
    """
    stopwords: Set[str] = field(default_factory=lambda: set(DEFAULT_STOPWORDS))
    min_keyword_length: int = 1
    max_keywords: int = 20
    enable_filter_parsing: bool = True
    allowed_filter_keys: Optional[Set[str]] = None
    rewrite_enabled: bool = False
    max_sub_queries: int = 2
    prompt_path: str = ""


class QueryProcessor:
    """Preprocesses user queries for retrieval.
    
    Extracts keywords, filters stopwords, and parses filter syntax
    to prepare queries for Dense and Sparse retrievers.
    
    Example:
        >>> processor = QueryProcessor()
        >>> result = processor.process("如何配置 Azure OpenAI？")
        >>> print(result.keywords)
        ['配置', 'Azure', 'OpenAI']
    """
    
    def __init__(
        self,
        config: Optional[QueryProcessorConfig] = None,
        llm: Optional[BaseLLM] = None,
    ):
        """Initialize QueryProcessor.
        
        Args:
            config: Optional configuration. Uses defaults if not provided.
        """
        self.config = config or QueryProcessorConfig()
        self.llm = llm
        self._prompt_template: Optional[str] = None
    
    def process(
        self,
        query: str,
        retrieval_diagnostics: Optional[Dict[str, Any]] = None,
    ) -> ProcessedQuery:
        """Process a user query into structured format.
        
        Args:
            query: Raw user query string
            
        Returns:
            ProcessedQuery with extracted keywords and filters
        """
        if not query or not query.strip():
            return ProcessedQuery(
                original_query=query or "",
                keywords=[],
                filters={},
                retrieval_diagnostics=retrieval_diagnostics or {},
            )
        
        # Normalize query
        normalized = self._normalize(query)
        
        # Extract filters from query (e.g., "collection:docs")
        filters, query_without_filters = self._extract_filters(normalized)
        original_tokens = self._tokenize(query_without_filters)
        original_keywords = self._filter_keywords(original_tokens)

        rewrite_result = self._maybe_rewrite(
            query=normalized,
            query_without_filters=query_without_filters,
            current_filters=filters,
            retrieval_diagnostics=retrieval_diagnostics or {},
        )
        working_sparse_query = rewrite_result.get("sparse_query", query_without_filters)
        rewrite_filters = rewrite_result.get("metadata_filters", {})
        query_intent = str(
            rewrite_result.get("query_intent")
            or rewrite_filters.get("intent")
            or "general"
        )
        merged_filters = {**filters, **rewrite_filters}
        
        rewrite_tokens = self._tokenize(working_sparse_query)
        rewrite_keywords = self._filter_keywords(rewrite_tokens)
        
        return ProcessedQuery(
            original_query=query,
            original_keywords=original_keywords,
            original_filters=filters,
            keywords=original_keywords,
            filters=merged_filters,
            dense_query=rewrite_result.get("dense_query", query_without_filters),
            sparse_query=working_sparse_query,
            rewrite_keywords=rewrite_keywords,
            rewrite_applied=bool(rewrite_result.get("rewrite_applied", False)),
            rewrite_reason=str(rewrite_result.get("reason", "")),
            rewrite_metadata_filters=rewrite_filters,
            sub_queries=rewrite_result.get("sub_queries", []),
            query_intent=query_intent,
            retrieval_diagnostics=retrieval_diagnostics or {},
        )

    def _maybe_rewrite(
        self,
        query: str,
        query_without_filters: str,
        current_filters: Dict[str, Any],
        retrieval_diagnostics: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self.config.rewrite_enabled or self.llm is None:
            return {
                "dense_query": query_without_filters,
                "sparse_query": query_without_filters,
                "metadata_filters": {},
                "sub_queries": [],
                "query_intent": "general",
                "reason": "",
                "rewrite_applied": False,
            }

        payload = self._call_rewrite_llm(
            query_without_filters,
            current_filters,
            retrieval_diagnostics,
        )
        if not payload.get("rewrite_needed"):
            return {
                "dense_query": query_without_filters,
                "sparse_query": query_without_filters,
                "metadata_filters": {},
                "sub_queries": [],
                "query_intent": str(
                    payload.get("intent")
                    or (payload.get("metadata_filters") or {}).get("intent")
                    or "general"
                ),
                "reason": str(payload.get("reason", "")),
                "rewrite_applied": False,
            }

        metadata_filters = payload.get("metadata_filters") if isinstance(
            payload.get("metadata_filters"), dict
        ) else {}
        allowed_filter_keys = self.config.allowed_filter_keys
        sanitized_filters = {
            key: value
            for key, value in metadata_filters.items()
            if (allowed_filter_keys is None or key in allowed_filter_keys)
            and isinstance(value, str) and value.strip()
        }
        sub_queries = payload.get("sub_queries") if isinstance(payload.get("sub_queries"), list) else []
        sub_queries = [str(item).strip() for item in sub_queries if str(item).strip()][: self.config.max_sub_queries]
        return {
            "dense_query": str(payload.get("dense_query") or query_without_filters).strip(),
            "sparse_query": str(payload.get("sparse_query") or query_without_filters).strip(),
            "metadata_filters": sanitized_filters,
            "sub_queries": sub_queries,
            "query_intent": str(
                payload.get("intent")
                or sanitized_filters.get("intent")
                or "general"
            ),
            "reason": str(payload.get("reason", "")),
            "rewrite_applied": True,
        }

    def _call_rewrite_llm(
        self,
        query: str,
        current_filters: Dict[str, Any],
        retrieval_diagnostics: Dict[str, Any],
    ) -> Dict[str, Any]:
        prompt = self._load_rewrite_prompt().format(
            query=query,
            current_filters=json.dumps(current_filters, ensure_ascii=False),
            diagnostics=json.dumps(retrieval_diagnostics, ensure_ascii=False),
        )
        response = self.llm.chat([Message(role="user", content=prompt)])
        content = response.content if hasattr(response, "content") else str(response)
        try:
            payload = json.loads(content)
        except Exception:
            return {"rewrite_needed": False, "reason": "invalid_json"}
        if not isinstance(payload, dict):
            return {"rewrite_needed": False, "reason": "invalid_payload"}
        return payload

    def _load_rewrite_prompt(self) -> str:
        if self._prompt_template is not None:
            return self._prompt_template
        if self.config.prompt_path:
            path = Path(self.config.prompt_path)
            if path.exists():
                self._prompt_template = path.read_text(encoding="utf-8")
                return self._prompt_template
        self._prompt_template = (
            "Rewrite the RAG query into JSON with keys: "
            "rewrite_needed (bool), dense_query (str), sparse_query (str), "
            "metadata_filters (dict), sub_queries (list[str]), intent (str), reason (str).\n"
            "Query: {query}\n"
            "Current filters: {current_filters}\n"
            "Diagnostics: {diagnostics}"
        )
        return self._prompt_template
    
    def _normalize(self, query: str) -> str:
        """Normalize query string.
        
        - Strip whitespace
        - Normalize unicode
        - Convert to consistent format
        
        Args:
            query: Raw query string
            
        Returns:
            Normalized query string
        """
        # Strip and normalize whitespace
        normalized = " ".join(query.split())
        return normalized
    
    def _extract_filters(self, query: str) -> tuple[Dict[str, Any], str]:
        """Extract filter syntax from query.
        
        Supports syntax like: "collection:api-docs keyword1 keyword2"
        
        Args:
            query: Normalized query string
            
        Returns:
            Tuple of (filters dict, query without filter syntax)
        """
        if not self.config.enable_filter_parsing:
            return {}, query
        
        filters: Dict[str, Any] = {}
        
        # Find all filter patterns
        matches = FILTER_PATTERN.findall(query)
        for key, value in matches:
            # Support common filter keys
            key_lower = key.lower()
            if key_lower in ("collection", "col", "c"):
                filters["collection"] = value
            elif key_lower in ("type", "doc_type", "t"):
                filters["doc_type"] = value
            elif key_lower in ("source", "src", "s"):
                filters["source_path"] = value
            elif key_lower in ("tag", "tags"):
                # Tags can be comma-separated
                if "tags" not in filters:
                    filters["tags"] = []
                filters["tags"].extend(value.split(","))
            else:
                # Generic filter
                filters[key] = value
        
        # Remove filter patterns from query
        query_without_filters = FILTER_PATTERN.sub("", query).strip()
        query_without_filters = " ".join(query_without_filters.split())
        
        return filters, query_without_filters
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words/terms.
        
        Uses jieba for Chinese text segmentation, consistent with the
        index-side tokenizer (SparseEncoder) so BM25 matching works.
        English text is handled natively by jieba (preserved as-is).
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        tokens: List[str] = []
        raw_tokens: List[str]
        if any(ch.isspace() for ch in text):
            raw_tokens = [part for part in text.split() if part.strip()]
        else:
            raw_tokens = jieba.lcut(text)

        for token in raw_tokens:
            token = token.strip()
            if not token:
                continue
            if ":" in token:
                split_parts = [part.strip() for part in token.split(":") if part.strip()]
                if len(split_parts) > 1:
                    tokens.extend(split_parts)
                    continue
            # Skip pure punctuation / whitespace
            if re.fullmatch(r'[\s\W]+', token, re.UNICODE):
                continue
            tokens.append(token)
        
        return tokens
    
    def _filter_keywords(self, tokens: List[str]) -> List[str]:
        """Filter tokens to get meaningful keywords.
        
        - Remove stopwords
        - Apply minimum length constraint
        - Deduplicate while preserving order
        - Apply maximum count limit
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of filtered keywords
        """
        seen: Set[str] = set()
        keywords: List[str] = []
        
        for token in tokens:
            # Normalize for comparison
            token_lower = token.lower()
            
            # Skip if already seen (case-insensitive dedup)
            if token_lower in seen:
                continue
            
            # Skip stopwords (check both original and lowercase)
            if token in self.config.stopwords or token_lower in self.config.stopwords:
                continue
            
            # Skip if too short
            if len(token) < self.config.min_keyword_length:
                continue
            
            # Add keyword (preserve original case)
            seen.add(token_lower)
            keywords.append(token)
            
            # Stop if we have enough
            if len(keywords) >= self.config.max_keywords:
                break
        
        return keywords
    
    def add_stopwords(self, words: Set[str]) -> None:
        """Add words to stopword set.
        
        Args:
            words: Set of words to add
        """
        self.config.stopwords.update(words)
    
    def remove_stopwords(self, words: Set[str]) -> None:
        """Remove words from stopword set.
        
        Args:
            words: Set of words to remove
        """
        self.config.stopwords -= words


def create_query_processor(
    stopwords: Optional[Set[str]] = None,
    min_keyword_length: int = 1,
    max_keywords: int = 20,
    enable_filter_parsing: bool = True,
    allowed_filter_keys: Optional[Set[str]] = None,
) -> QueryProcessor:
    """Factory function to create QueryProcessor.

    Args:
        stopwords: Custom stopwords set. Defaults to empty (no filtering).
        min_keyword_length: Minimum keyword length.
        max_keywords: Maximum keywords to extract.
        enable_filter_parsing: Whether to parse filter syntax.
        allowed_filter_keys: Whitelist for LLM rewrite metadata keys. None = all.

    Returns:
        Configured QueryProcessor instance.
    """
    config = QueryProcessorConfig(
        stopwords=stopwords if stopwords is not None else set(DEFAULT_STOPWORDS),
        min_keyword_length=min_keyword_length,
        max_keywords=max_keywords,
        enable_filter_parsing=enable_filter_parsing,
        allowed_filter_keys=allowed_filter_keys,
    )
    return QueryProcessor(config)
