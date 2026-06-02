"""Metadata enrichment transform: rule-based + optional LLM enhancement."""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

from src.core.settings import Settings, resolve_path
from src.core.types import Chunk
from src.core.trace.trace_context import TraceContext
from src.ingestion.transform.base_transform import BaseTransform
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.base_llm import BaseLLM, Message
from src.observability.logger import get_logger

logger = get_logger(__name__)

# Default max parallel workers for LLM calls
DEFAULT_MAX_WORKERS = 5
UNKNOWN_METADATA_VALUE = "未明确"
FINANCIAL_METADATA_SCHEMA_VERSION = "financial_report_metadata_v1"
REPORT_TYPE_CANDIDATES = (
    "公司深度",
    "首次覆盖",
    "点评",
    "财报点评",
    "财报",
    "行业专题",
    "行业深度",
    "更新报告",
)
LLM_PRIMARY_FIELDS = ("company_name", "report_date", "report_type", "doc_profile")
LLM_EVIDENCE_GATED_FIELDS = ("broker_name", "document_title")
STRUCTURAL_RULE_FIELDS = ("section_title", "page_num")
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[IMAGE:\s*[^\]]+\]")


class MetadataEnricher(BaseTransform):
    """Enriches chunk metadata with title, summary, and tags.
    
    Processing Pipeline:
        1. Rule-based enrichment: Extract basic metadata from content
        2. (Optional) LLM enrichment: Generate semantic-rich metadata
        3. On LLM failure: Gracefully fallback to rule-based metadata
    
    Output Metadata:
        - title: Brief title/heading for the chunk
        - summary: Concise summary of the content
        - tags: List of relevant keywords/topics
        - enriched_by: "rule" or "llm"
    
    Configuration (via settings.yaml):
        - ingestion.metadata_enricher.use_llm: bool - Enable LLM enhancement
        - ingestion.metadata_enricher.prompt_path: str - Custom prompt file path
    
    Design Principles:
        - Graceful Degradation: LLM errors don't block ingestion
        - Atomic Processing: Each chunk processed independently
        - Observable: Records enriched_by in metadata
    """
    
    def __init__(
        self,
        settings: Settings,
        llm: Optional[BaseLLM] = None,
        prompt_path: Optional[str] = None
    ):
        """Initialize MetadataEnricher.
        
        Args:
            settings: Application settings
            llm: Optional LLM instance (for testing; auto-created if None)
            prompt_path: Optional custom prompt file path
        """
        self.settings = settings
        self._llm = llm
        self._prompt_template: Optional[str] = None
        
        # Determine if LLM should be used
        enricher_config = {}
        if hasattr(settings, 'ingestion') and settings.ingestion is not None:
            ingestion_config = settings.ingestion
            # Check if ingestion has metadata_enricher attribute (dataclass) or dict
            if hasattr(ingestion_config, 'metadata_enricher') and ingestion_config.metadata_enricher:
                enricher_config = ingestion_config.metadata_enricher
            elif isinstance(ingestion_config, dict):
                enricher_config = ingestion_config.get('metadata_enricher', {})
        
        self.use_llm = enricher_config.get('use_llm', False) if enricher_config else False
        self.schema_version = str(
            enricher_config.get("schema_version", FINANCIAL_METADATA_SCHEMA_VERSION)
        )
        configured_prompt_path = enricher_config.get("prompt_path") if enricher_config else None
        self._prompt_path = (
            prompt_path
            or configured_prompt_path
            or str(resolve_path("config/prompts/metadata_enrichment.txt"))
        )
        
    @property
    def llm(self) -> Optional[BaseLLM]:
        """Lazy-load LLM instance."""
        if self.use_llm and self._llm is None:
            try:
                self._llm = LLMFactory.create(self.settings)
                logger.info("LLM initialized for metadata enrichment")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {e}. Falling back to rule-based only.")
                self.use_llm = False
        return self._llm
    
    def transform(
        self,
        chunks: List[Chunk],
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """Transform chunks by enriching their metadata.
        
        Args:
            chunks: List of chunks to enrich
            trace: Optional trace context
            
        Returns:
            List of enriched chunks (same length as input)
        """
        if not chunks:
            return []
        
        # Process chunks in parallel if LLM is enabled
        if self.use_llm and self.llm:
            return self._transform_parallel(chunks, trace)
        else:
            return self._transform_sequential(chunks, trace)
    
    def _enrich_single_chunk(
        self, 
        chunk: Chunk, 
        trace: Optional[TraceContext] = None
    ) -> Tuple[Chunk, str, Optional[str]]:
        """Enrich a single chunk. Thread-safe.
        
        Args:
            chunk: Chunk to enrich
            trace: Optional trace context
            
        Returns:
            Tuple of (enriched_chunk, enriched_by, error_message)
        """
        try:
            # Step 1: Rule-based enrichment
            rule_metadata = self._rule_based_enrich(chunk)
            
            # Step 2: LLM enhancement
            if self.use_llm and self.llm:
                llm_metadata = self._llm_enrich(chunk, trace)
                
                if llm_metadata:
                    enriched_metadata = self._merge_llm_and_rule_metadata(rule_metadata, llm_metadata)
                    enriched_by = "llm"
                    enriched_metadata["metadata_extractor_provider"] = "rule+llm"
                else:
                    enriched_metadata = rule_metadata
                    enriched_by = "rule"
                    enriched_metadata['enrich_fallback_reason'] = "llm_failed"
            else:
                enriched_metadata = rule_metadata
                enriched_by = "rule"
            
            final_metadata = {
                **(chunk.metadata or {}),
                **enriched_metadata,
                'enriched_by': enriched_by
            }
            
            enriched_chunk = Chunk(
                id=chunk.id,
                text=chunk.text,
                metadata=final_metadata,
                source_ref=chunk.source_ref
            )
            return (enriched_chunk, enriched_by, None)
            
        except Exception as e:
            logger.error(f"Failed to enrich chunk {chunk.id}: {e}")
            text_preview = ""
            if chunk.text:
                text_preview = chunk.text[:100] + '...' if len(chunk.text) > 100 else chunk.text
            minimal_metadata = {
                **(chunk.metadata or {}),
                'title': 'Untitled',
                'summary': text_preview,
                'tags': [],
                'enriched_by': 'error',
                'enrich_error': str(e)
            }
            enriched_chunk = Chunk(
                id=chunk.id,
                text=chunk.text or "",
                metadata=minimal_metadata,
                source_ref=chunk.source_ref
            )
            return (enriched_chunk, "error", str(e))
    
    def _transform_parallel(
        self, 
        chunks: List[Chunk], 
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """Process chunks in parallel using ThreadPoolExecutor."""
        max_workers = min(DEFAULT_MAX_WORKERS, len(chunks))
        enriched_chunks = [None] * len(chunks)
        llm_enhanced_count = 0
        fallback_count = 0
        
        logger.debug(f"Processing {len(chunks)} chunks in parallel (max_workers={max_workers})")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self._enrich_single_chunk, chunk, trace): idx
                for idx, chunk in enumerate(chunks)
            }
            
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    enriched_chunk, enriched_by, error = future.result()
                    enriched_chunks[idx] = enriched_chunk
                    
                    if enriched_by == "llm":
                        llm_enhanced_count += 1
                    elif enriched_by == "rule" and error is None:
                        fallback_count += 1
                except Exception as e:
                    logger.error(f"Unexpected error in parallel enrichment: {e}")
                    enriched_chunks[idx] = chunks[idx]
        
        success_count = sum(1 for c in enriched_chunks if c is not None)
        
        if trace:
            trace.record_stage("metadata_enricher", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": True,
                "max_workers": max_workers
            })
        
        logger.info(
            f"Enriched {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, Fallback: {fallback_count})"
        )
        
        return enriched_chunks
    
    def _transform_sequential(
        self, 
        chunks: List[Chunk], 
        trace: Optional[TraceContext] = None
    ) -> List[Chunk]:
        """Process chunks sequentially (fallback when LLM disabled)."""
        enriched_chunks = []
        success_count = 0
        llm_enhanced_count = 0
        fallback_count = 0
        
        for chunk in chunks:
            try:
                # Step 1: Rule-based enrichment (always performed)
                rule_metadata = self._rule_based_enrich(chunk)
                
                # Step 2: Optional LLM enhancement
                if self.use_llm and self.llm:
                    llm_metadata = self._llm_enrich(chunk, trace)
                    
                    if llm_metadata:
                        # LLM success
                        enriched_metadata = self._merge_llm_and_rule_metadata(
                            rule_metadata, llm_metadata
                        )
                        enriched_by = "llm"
                        enriched_metadata["metadata_extractor_provider"] = "rule+llm"
                        llm_enhanced_count += 1
                    else:
                        # LLM failed, fallback to rule-based
                        enriched_metadata = rule_metadata
                        enriched_by = "rule"
                        fallback_count += 1
                        enriched_metadata['enrich_fallback_reason'] = "llm_failed"
                else:
                    # LLM disabled, use rule-based
                    enriched_metadata = rule_metadata
                    enriched_by = "rule"
                
                # Merge enriched metadata with existing metadata
                final_metadata = {
                    **(chunk.metadata or {}),
                    **enriched_metadata,
                    'enriched_by': enriched_by
                }
                
                # Create enriched chunk
                enriched_chunk = Chunk(
                    id=chunk.id,
                    text=chunk.text,
                    metadata=final_metadata,
                    source_ref=chunk.source_ref
                )
                enriched_chunks.append(enriched_chunk)
                success_count += 1
                
            except Exception as e:
                # Atomic failure: log and preserve original with minimal metadata
                logger.error(f"Failed to enrich chunk {chunk.id}: {e}")
                # Handle None text case
                text_preview = ""
                if chunk.text:
                    text_preview = chunk.text[:100] + '...' if len(chunk.text) > 100 else chunk.text
                minimal_metadata = {
                    **(chunk.metadata or {}),
                    'title': 'Untitled',
                    'summary': text_preview,
                    'tags': [],
                    'enriched_by': 'error',
                    'enrich_error': str(e)
                }
                enriched_chunk = Chunk(
                    id=chunk.id,
                    text=chunk.text or "",  # Ensure text is not None
                    metadata=minimal_metadata,
                    source_ref=chunk.source_ref
                )
                enriched_chunks.append(enriched_chunk)
        
        # Record trace
        if trace:
            trace.record_stage("metadata_enricher", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": False
            })
        
        logger.info(
            f"Enriched {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, Fallback: {fallback_count})"
        )
        
        return enriched_chunks
    
    def _rule_based_enrich(self, chunk: Chunk) -> Dict[str, Any]:
        """Extract metadata using rule-based heuristics.
        
        Args:
            chunk: Chunk to enrich
            
        Returns:
            Dictionary with title, summary, tags
            
        Raises:
            TypeError: If text is None
        """
        text = chunk.text
        if text is None:
            raise TypeError("Chunk text cannot be None")
        chunk_metadata = dict(chunk.metadata or {})
        
        # Extract title from first heading or first line
        title = self._extract_title(text)
        
        # Generate summary from first sentences
        summary = self._extract_summary(text)
        
        # Extract tags from common patterns
        tags = self._extract_tags(text)
        
        document_title = self._normalize_text(
            chunk_metadata.get("document_title") or chunk_metadata.get("title") or title
        )
        section_title = self._extract_section_title(text)
        page_num = self._extract_page_num(text, chunk_metadata)
        financial_metadata = self._extract_financial_metadata(
            text=text,
            metadata=chunk_metadata,
            fallback_title=document_title,
            fallback_section=section_title,
            fallback_page_num=page_num,
            fallback_summary=summary,
        )
        return {
            "title": title,
            "summary": summary,
            "tags": tags,
            "document_title": document_title,
            "section_title": section_title,
            "page_num": page_num,
            **financial_metadata,
        }

    def _extract_financial_metadata(
        self,
        text: str,
        metadata: Dict[str, Any],
        fallback_title: str,
        fallback_section: str,
        fallback_page_num: Optional[int],
        fallback_summary: str,
    ) -> Dict[str, Any]:
        source_path = str(metadata.get("source_path", ""))
        filename_stem = Path(source_path).stem if source_path else ""
        evidence_pool = "\n".join(
            part
            for part in (
                filename_stem,
                str(metadata.get("title", "")),
                str(metadata.get("document_title", "")),
                text[:2000],
            )
            if part
        )

        company_name, company_evidence = self._extract_company_name(
            metadata=metadata,
            filename_stem=filename_stem,
            document_title=fallback_title,
            text=text,
        )
        report_date, date_evidence = self._extract_report_date(
            metadata=metadata,
            filename_stem=filename_stem,
            text=text,
        )
        report_type, report_type_evidence = self._extract_report_type(
            metadata=metadata,
            filename_stem=filename_stem,
            text=text,
        )
        broker_name, broker_evidence = self._extract_broker_name(
            metadata=metadata,
            filename_stem=filename_stem,
            document_title=fallback_title,
            text=text,
        )
        doc_profile = self._build_doc_profile(
            company_name=company_name,
            document_title=fallback_title,
            report_date=report_date,
            report_type=report_type,
            broker_name=broker_name,
            section_title=fallback_section,
            page_num=fallback_page_num,
            summary=fallback_summary,
        )
        return {
            "company_name": company_name,
            "report_date": report_date,
            "report_type": report_type,
            "broker_name": broker_name,
            "doc_profile": doc_profile,
            "metadata_schema_version": self.schema_version,
            "metadata_extractor_provider": "rule",
            "metadata_evidence": {
                "company_name": company_evidence,
                "report_date": date_evidence,
                "report_type": report_type_evidence,
                "broker_name": broker_evidence,
                "document_title": fallback_title if fallback_title and fallback_title in evidence_pool else "",
            },
        }
    
    def _extract_title(self, text: str) -> str:
        """Extract title from text using heuristics.
        
        Priority:
            1. Markdown heading (# Title)
            2. First line if short enough
            3. First sentence
            4. First N characters
        """
        if not text:
            return "Untitled"
        
        # Check for markdown heading
        heading_match = re.match(r'^#{1,6}\s+(.+)$', text, re.MULTILINE)
        if heading_match:
            return heading_match.group(1).strip()
        
        # Use first line if it's short and looks like a title
        first_line = text.split('\n')[0].strip()
        if first_line and len(first_line) <= 100 and not first_line.endswith(('.', ',', ';')):
            return first_line
        
        # Use first sentence (without trailing punctuation)
        sentences = re.split(r'[.!?]\s+', text)
        if sentences and sentences[0]:
            title = sentences[0].strip()
            # Remove trailing punctuation if present
            title = re.sub(r'[.!?]+$', '', title)
            if len(title) <= 150:
                return title
            return title[:147] + "..."
        
        # Fallback: first 100 chars
        return text[:100].strip() + ("..." if len(text) > 100 else "")
    
    def _extract_summary(self, text: str, max_sentences: int = 3) -> str:
        """Extract summary from text using first N sentences.
        
        Args:
            text: Source text
            max_sentences: Maximum number of sentences to include
            
        Returns:
            Summary text
        """
        if not text:
            return ""
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Take first N sentences
        summary_sentences = sentences[:max_sentences]
        summary = ' '.join(summary_sentences).strip()
        
        # Limit length
        if len(summary) > 500:
            summary = summary[:497] + "..."
        
        return summary
    
    def _extract_tags(self, text: str, max_tags: int = 10) -> List[str]:
        """Extract tags using keyword extraction heuristics.
        
        Args:
            text: Source text
            max_tags: Maximum number of tags to extract
            
        Returns:
            List of tag strings
        """
        if not text:
            return []
        
        tags = set()
        
        # Extract capitalized words (potential proper nouns)
        capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        tags.update(capitalized[:5])
        
        # Extract code identifiers (camelCase, snake_case)
        identifiers = re.findall(r'\b[a-z]+(?:[A-Z][a-z]*)+\b|\b[a-z]+_[a-z_]+\b', text)
        tags.update(identifiers[:5])
        
        # Extract markdown bold/italic terms (potential keywords)
        markdown_keywords = re.findall(r'\*\*(.+?)\*\*|\*(.+?)\*|__(.+?)__|_(.+?)_', text)
        for match in markdown_keywords[:5]:
            for group in match:
                if group:
                    tags.add(group.strip())
        
        # Convert to list and limit
        tag_list = sorted(list(tags))[:max_tags]
        
        return tag_list
    
    def _llm_enrich(
        self,
        chunk: Chunk,
        trace: Optional[TraceContext] = None
    ) -> Optional[Dict[str, Any]]:
        """Enrich metadata using LLM.
        
        Args:
            text: Chunk text content
            trace: Optional trace context
            
        Returns:
            Dictionary with title, summary, tags, or None on failure
        """
        if not self.llm:
            return None
        
        try:
            # Load prompt template
            prompt = self._load_prompt()
            
            # Build prompt with text
            text = chunk.text or ""
            sanitized_text = self._prepare_text_for_llm(text)
            source_path = str((chunk.metadata or {}).get("source_path", ""))
            formatted_prompt = prompt.replace("{chunk_text}", sanitized_text[:2000])
            formatted_prompt = formatted_prompt.replace("{source_path}", source_path)
            formatted_prompt = formatted_prompt.replace(
                "{document_title}",
                str((chunk.metadata or {}).get("document_title") or (chunk.metadata or {}).get("title") or ""),
            )
            
            # Call LLM
            messages = [Message(role="user", content=formatted_prompt)]
            response = self.llm.chat(messages)
            
            if not response:
                logger.warning("LLM returned empty response for metadata enrichment")
                return None
            
            # Extract text from response (handle both string and ChatResponse object)
            response_text = response
            if hasattr(response, 'content'):
                response_text = response.content
            elif hasattr(response, 'text'):
                response_text = response.text
            elif not isinstance(response, str):
                response_text = str(response)
            
            # Parse LLM response
            metadata = self._parse_llm_response(
                response_text,
                source_text=text,
                source_metadata=chunk.metadata,
            )
            
            if trace:
                trace.record_stage("llm_enrich", {
                    "success": True,
                    "response_length": len(response_text)
                })
            
            return metadata
            
        except Exception as e:
            logger.warning(f"LLM enrichment failed: {e}")
            if trace:
                trace.record_stage("llm_enrich", {
                    "success": False,
                    "error": str(e)
                })
            return None
    
    def _load_prompt(self) -> str:
        """Load prompt template from file.
        
        Returns:
            Prompt template string
            
        Raises:
            FileNotFoundError: If prompt file doesn't exist
        """
        if self._prompt_template is not None:
            return self._prompt_template
        
        prompt_path = Path(self._prompt_path)
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {self._prompt_path}")
        
        self._prompt_template = prompt_path.read_text(encoding='utf-8')
        logger.info(f"Loaded metadata enrichment prompt from {self._prompt_path}")
        
        return self._prompt_template
    
    def _parse_llm_response(
        self,
        response: str,
        source_text: str = "",
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Parse LLM response into structured metadata.
        
        Expected format:
            Title: <title>
            Summary: <summary>
            Tags: <tag1>, <tag2>, <tag3>
        
        Args:
            response: LLM response text
            
        Returns:
            Dictionary with title, summary, tags
        """
        source_metadata = source_metadata or {}
        payload = self._parse_json_payload(response)

        if isinstance(payload, dict):
            return self._sanitize_financial_llm_metadata(
                payload,
                source_text=source_text,
                source_metadata=source_metadata,
            )

        metadata = {
            'title': '',
            'summary': '',
            'tags': []
        }
        
        # Extract title
        title_match = re.search(r'Title:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if title_match:
            metadata['title'] = title_match.group(1).strip()
        
        # Extract summary
        summary_match = re.search(r'Summary:\s*(.+?)(?:\n(?:Tags:|$))', response, re.IGNORECASE | re.DOTALL)
        if summary_match:
            metadata['summary'] = summary_match.group(1).strip()
        
        # Extract tags
        tags_match = re.search(r'Tags:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if tags_match:
            tags_text = tags_match.group(1).strip()
            # Split by comma and clean
            tags = [tag.strip() for tag in tags_text.split(',') if tag.strip()]
            metadata['tags'] = tags
        
        # Validation: ensure non-empty values
        if not metadata['title']:
            metadata['title'] = 'Untitled'
        if not metadata['summary']:
            metadata['summary'] = response[:500]  # Fallback to raw response
        
        return metadata

    def _prepare_text_for_llm(self, text: str) -> str:
        """Remove structural noise before prompting the LLM."""
        if not text:
            return ""
        sanitized = IMAGE_PLACEHOLDER_PATTERN.sub(" ", text)
        sanitized = re.sub(r"[ \t]+", " ", sanitized)
        sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)
        return sanitized.strip()

    def _parse_json_payload(self, response: str) -> Optional[Dict[str, Any]]:
        """Best-effort extraction of a JSON object from raw LLM output."""
        candidates = [response.strip()]
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL | re.IGNORECASE)
        if fenced:
            candidates.insert(0, fenced.group(1).strip())

        object_candidate = self._extract_first_json_object(response)
        if object_candidate:
            candidates.insert(0, object_candidate)

        for candidate in candidates:
            if not candidate:
                continue
            try:
                payload = json.loads(candidate)
            except Exception:
                continue
            if isinstance(payload, dict):
                return payload
        return None

    def _extract_first_json_object(self, text: str) -> Optional[str]:
        """Return the first balanced JSON object substring if present."""
        start = text.find("{")
        if start < 0:
            return None

        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            char = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:idx + 1]
        return None

    def _sanitize_financial_llm_metadata(
        self,
        payload: Dict[str, Any],
        source_text: str,
        source_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        evidence = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
        document_title = self._normalize_text(
            source_metadata.get("document_title")
            or source_metadata.get("title")
            or self._extract_title(source_text)
        )
        summary = self._normalize_text(payload.get("doc_profile")) or self._extract_summary(source_text)
        company_name = self._validated_candidate(
            payload.get("company_name"),
            evidence.get("company_name"),
            source_text,
            source_metadata,
            field_name="company_name",
        )
        report_date = self._validated_candidate(
            payload.get("report_date"),
            evidence.get("report_date"),
            source_text,
            source_metadata,
            field_name="report_date",
        )
        report_type = self._validated_candidate(
            payload.get("report_type"),
            evidence.get("report_type"),
            source_text,
            source_metadata,
            field_name="report_type",
        )
        broker_name = self._validated_candidate(
            payload.get("broker_name"),
            evidence.get("broker_name"),
            source_text,
            source_metadata,
            field_name="broker_name",
        )
        safe_title = self._validated_candidate(
            payload.get("document_title"),
            evidence.get("document_title"),
            source_text,
            source_metadata,
            field_name="document_title",
        )
        if safe_title and safe_title != UNKNOWN_METADATA_VALUE:
            document_title = safe_title

        return {
            "title": document_title or "Untitled",
            "summary": self._normalize_text(payload.get("summary")) or summary,
            "tags": payload.get("tags") if isinstance(payload.get("tags"), list) else [],
            "company_name": company_name,
            "report_date": report_date,
            "report_type": report_type,
            "broker_name": broker_name,
            "document_title": document_title,
            "doc_profile": summary or self._build_doc_profile(
                company_name=company_name,
                document_title=document_title,
                report_date=report_date,
                report_type=report_type,
                broker_name=broker_name,
                section_title="",
                page_num=None,
                summary=self._extract_summary(source_text),
            ),
            "metadata_schema_version": self.schema_version,
            "metadata_evidence": {
                "company_name": self._normalize_text(evidence.get("company_name")),
                "report_date": self._normalize_date(evidence.get("report_date")),
                "report_type": self._normalize_text(evidence.get("report_type")),
                "broker_name": self._normalize_text(evidence.get("broker_name")),
                "document_title": self._normalize_text(evidence.get("document_title")),
            },
        }

    def _merge_llm_and_rule_metadata(
        self,
        rule_metadata: Dict[str, Any],
        llm_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(rule_metadata)

        for field in LLM_PRIMARY_FIELDS:
            llm_value = llm_metadata.get(field)
            if self._has_meaningful_value(llm_value):
                merged[field] = llm_value

        for field in LLM_EVIDENCE_GATED_FIELDS:
            llm_value = llm_metadata.get(field)
            if self._has_meaningful_value(llm_value):
                merged[field] = llm_value

        merged["title"] = llm_metadata.get("title") or merged.get("document_title") or merged.get("title")
        merged["summary"] = llm_metadata.get("summary") or merged.get("summary", "")
        llm_tags = llm_metadata.get("tags")
        if isinstance(llm_tags, list) and llm_tags:
            merged["tags"] = llm_tags

        rule_evidence = merged.get("metadata_evidence", {})
        llm_evidence = llm_metadata.get("metadata_evidence", {})
        merged["metadata_evidence"] = {
            **rule_evidence,
            **{k: v for k, v in llm_evidence.items() if self._has_meaningful_value(v)},
        }
        merged["metadata_schema_version"] = llm_metadata.get(
            "metadata_schema_version", merged.get("metadata_schema_version", self.schema_version)
        )
        merged["doc_profile"] = self._normalize_text(merged.get("doc_profile")) or self._build_doc_profile(
            company_name=self._normalize_text(merged.get("company_name")),
            document_title=self._normalize_text(merged.get("document_title")),
            report_date=self._normalize_text(merged.get("report_date")),
            report_type=self._normalize_text(merged.get("report_type")),
            broker_name=self._normalize_text(merged.get("broker_name")),
            section_title=self._normalize_text(merged.get("section_title")),
            page_num=merged.get("page_num"),
            summary=self._normalize_text(merged.get("summary")),
        )
        for field in STRUCTURAL_RULE_FIELDS:
            merged[field] = rule_metadata.get(field)
        return merged

    def _extract_section_title(self, text: str) -> str:
        heading_match = re.search(r"^#{1,6}\s+(.+)$", text, re.MULTILINE)
        if heading_match:
            return heading_match.group(1).strip()
        return ""

    def _extract_page_num(self, text: str, metadata: Dict[str, Any]) -> Optional[int]:
        for key in ("page_num", "page"):
            value = metadata.get(key)
            if isinstance(value, int):
                return value
        page_marker = re.search(r"<!--\s*page:\s*(\d+)\s*-->", text)
        if page_marker:
            return int(page_marker.group(1))
        return None

    def _extract_company_name(
        self,
        metadata: Dict[str, Any],
        filename_stem: str,
        document_title: str,
        text: str,
    ) -> Tuple[str, str]:
        for candidate_source in (
            str(metadata.get("company_name", "")),
            filename_stem,
            document_title,
            text[:400],
        ):
            candidate = self._match_company_name(candidate_source)
            if candidate:
                return candidate, candidate
        return UNKNOWN_METADATA_VALUE, ""

    def _match_company_name(self, value: str) -> str:
        if not value:
            return ""
        match = re.search(r"([\u4e00-\u9fffA-Za-z]{2,20})(?:股份有限公司|集团|公司)?", value)
        if not match:
            return ""
        candidate = match.group(1).strip("-_ ：:()（）[]【】")
        if not re.search(r"[\u4e00-\u9fff]", candidate):
            return ""
        if self._looks_like_report_keyword(candidate):
            return ""
        return candidate

    def _extract_report_date(
        self,
        metadata: Dict[str, Any],
        filename_stem: str,
        text: str,
    ) -> Tuple[str, str]:
        for candidate_source in (
            str(metadata.get("report_date", "")),
            filename_stem,
            text[:500],
        ):
            normalized = self._normalize_date(candidate_source)
            if normalized:
                return normalized, normalized
        return UNKNOWN_METADATA_VALUE, ""

    def _normalize_date(self, value: str) -> str:
        text = self._normalize_text(value)
        if not text:
            return ""
        full = re.search(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})", text)
        if full:
            year, month, day = full.groups()
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        year_month = re.search(r"(20\d{2})[-/年.](\d{1,2})(?:月)?", text)
        if year_month:
            year, month = year_month.groups()
            return f"{int(year):04d}-{int(month):02d}"
        return ""

    def _extract_report_type(
        self,
        metadata: Dict[str, Any],
        filename_stem: str,
        text: str,
    ) -> Tuple[str, str]:
        existing = self._normalize_text(str(metadata.get("report_type", "")))
        if existing:
            return existing, existing
        evidence_pool = "\n".join((filename_stem, text[:500]))
        for candidate in REPORT_TYPE_CANDIDATES:
            if candidate in evidence_pool:
                return candidate, candidate
        return UNKNOWN_METADATA_VALUE, ""

    def _extract_broker_name(
        self,
        metadata: Dict[str, Any],
        filename_stem: str,
        document_title: str,
        text: str,
    ) -> Tuple[str, str]:
        existing = self._normalize_text(str(metadata.get("broker_name", "")))
        if existing:
            return existing, existing
        pattern = r"([\u4e00-\u9fffA-Za-z]{2,20}?(?:证券|投顾|研究所|研究院))"
        evidence_pool = "\n".join((filename_stem, document_title, text[:500]))
        for candidate in re.findall(pattern, evidence_pool):
            normalized_candidate = self._normalize_text(candidate)
            if (
                normalized_candidate
                and not normalized_candidate.startswith("据")
                and not normalized_candidate.endswith("分析师")
            ):
                return normalized_candidate, normalized_candidate
        return UNKNOWN_METADATA_VALUE, ""

    def _build_doc_profile(
        self,
        company_name: str,
        document_title: str,
        report_date: str,
        report_type: str,
        broker_name: str,
        section_title: str,
        page_num: Optional[int],
        summary: str,
    ) -> str:
        parts = [
            f"company={company_name}" if company_name and company_name != UNKNOWN_METADATA_VALUE else "",
            f"title={document_title}" if document_title else "",
            f"date={report_date}" if report_date and report_date != UNKNOWN_METADATA_VALUE else "",
            f"report_type={report_type}" if report_type and report_type != UNKNOWN_METADATA_VALUE else "",
            f"broker={broker_name}" if broker_name and broker_name != UNKNOWN_METADATA_VALUE else "",
            f"section={section_title}" if section_title else "",
            f"page={page_num}" if page_num else "",
            f"summary={summary}" if summary else "",
        ]
        return " | ".join(part for part in parts if part)[:600]

    def _validated_candidate(
        self,
        candidate: Any,
        evidence: Any,
        source_text: str,
        source_metadata: Dict[str, Any],
        field_name: str = "",
    ) -> str:
        normalized_candidate = self._normalize_text(candidate)
        normalized_evidence = self._normalize_text(evidence)
        if not normalized_candidate or not normalized_evidence:
            return UNKNOWN_METADATA_VALUE
        evidence_pool = "\n".join(
            part
            for part in (
                str(source_metadata.get("source_path", "")),
                str(source_metadata.get("title", "")),
                str(source_metadata.get("document_title", "")),
                source_text,
            )
            if part
        )
        if not self._evidence_matches_source(normalized_evidence, evidence_pool, field_name):
            return UNKNOWN_METADATA_VALUE
        if not self._candidate_matches_evidence(
            normalized_candidate, normalized_evidence, evidence_pool, field_name
        ):
            return UNKNOWN_METADATA_VALUE
        return normalized_candidate

    def _evidence_matches_source(self, evidence: str, evidence_pool: str, field_name: str) -> bool:
        if field_name == "report_date":
            return bool(self._normalize_date(evidence))
        return evidence in evidence_pool

    def _candidate_matches_evidence(
        self,
        candidate: str,
        evidence: str,
        evidence_pool: str,
        field_name: str,
    ) -> bool:
        if field_name == "report_date":
            normalized_candidate = self._normalize_date(candidate)
            normalized_evidence = self._normalize_date(evidence)
            source_dates = {
                self._normalize_date(match.group(0))
                for match in re.finditer(r"20\d{2}[-/年.]\d{1,2}(?:[-/月.]\d{1,2}日?)?", evidence_pool)
            }
            return bool(
                normalized_candidate
                and normalized_candidate == normalized_evidence
                and normalized_candidate in source_dates
            )
        return candidate in evidence_pool or candidate in evidence

    def _has_meaningful_value(self, value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, list):
            return bool(value)
        normalized = self._normalize_text(value)
        return bool(normalized and normalized != UNKNOWN_METADATA_VALUE)

    def _normalize_text(self, value: Any) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        if not text:
            return ""
        return text[:500]

    def _looks_like_report_keyword(self, value: str) -> bool:
        return value in {
            "公司深度",
            "首次覆盖",
            "财报",
            "点评",
            "证券",
            "研究所",
            "报告",
            "页面",
        }
