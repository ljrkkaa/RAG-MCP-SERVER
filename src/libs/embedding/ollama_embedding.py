"""Ollama Embedding implementation for local embedding models.

This module provides the Ollama Embedding implementation that works with
locally running Ollama instances. It prefers Ollama's batch embedding API
(``/api/embed``) and falls back to the legacy single-prompt API when needed.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.libs.embedding.base_embedding import BaseEmbedding


class OllamaEmbeddingError(RuntimeError):
    """Raised when Ollama Embeddings API call fails.
    
    This exception provides clear error messages without exposing
    sensitive configuration details like internal URLs.
    """


class OllamaEmbedding(BaseEmbedding):
    """Ollama Embedding provider implementation for local embedding.
    
    This class implements the BaseEmbedding interface for Ollama's embeddings API,
    enabling local embedding generation without cloud dependencies.
    
    Attributes:
        base_url: The base URL for the Ollama server (default: http://localhost:11434).
        model: The model identifier to use (e.g., 'nomic-embed-text', 'mxbai-embed-large').
        timeout: Request timeout in seconds.
        dimension: The dimensionality of embeddings produced by this model.
    
    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> embedding = OllamaEmbedding(settings)
        >>> vectors = embedding.embed(["hello world", "test"])
    """
    
    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_TIMEOUT = 120.0  # Longer timeout for local inference
    DEFAULT_DIMENSION = 768  # Common dimension for local embedding models
    DEFAULT_BATCH_SIZE = 32
    BATCH_ENDPOINT = "/api/embed"
    LEGACY_ENDPOINT = "/api/embeddings"
    
    def __init__(
        self,
        settings: Any,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Ollama Embedding provider.
        
        Args:
            settings: Application settings containing Embedding configuration.
            base_url: Optional base URL override (falls back to env var OLLAMA_BASE_URL).
            timeout: Optional timeout override for requests.
            **kwargs: Additional configuration overrides.
        
        Raises:
            ValueError: If required configuration is missing.
        """
        self.model = settings.embedding.model
        
        # Base URL: explicit > env var > default
        self.base_url = (
            base_url 
            or os.environ.get("OLLAMA_BASE_URL") 
            or self.DEFAULT_BASE_URL
        )
        
        # Timeout: explicit > default
        self.timeout = timeout or self.DEFAULT_TIMEOUT
        
        # Dimension: settings > default
        self.dimension = getattr(settings.embedding, 'dimensions', self.DEFAULT_DIMENSION)

        ingestion_settings = getattr(settings, "ingestion", None)
        configured_batch_size = getattr(ingestion_settings, "batch_size", self.DEFAULT_BATCH_SIZE)
        self.batch_size = (
            configured_batch_size
            if isinstance(configured_batch_size, int) and configured_batch_size > 0
            else self.DEFAULT_BATCH_SIZE
        )
        
        # Store any additional kwargs for future use
        self._extra_config = kwargs
    
    def embed(
        self,
        texts: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[List[float]]:
        """Generate embeddings for a batch of texts using Ollama API.
        
        Args:
            texts: List of text strings to embed. Must not be empty.
            trace: Optional TraceContext for observability (reserved for Stage F).
            **kwargs: Additional parameters (currently unused, reserved for future).
        
        Returns:
            List of embedding vectors, where each vector is a list of floats.
        
        Raises:
            ValueError: If texts list is empty or contains invalid entries.
            OllamaEmbeddingError: If API call fails.
        
        Example:
            >>> embeddings = embedding.embed(["hello", "world"])
            >>> len(embeddings)  # 2 vectors
            >>> len(embeddings[0])  # dimension (e.g., 768)
        """
        # Validate input
        self.validate_texts(texts)
        
        try:
            import httpx
        except ImportError as e:
            raise OllamaEmbeddingError(
                "httpx library is required for Ollama Embedding. "
                "Install with: pip install httpx"
            ) from e
        
        try:
            with httpx.Client(timeout=self.timeout) as client:
                try:
                    return self._embed_with_batch_api(client, texts)
                except httpx.HTTPStatusError as e:
                    if self._should_fallback_to_legacy(e):
                        return self._embed_with_legacy_api(client, texts)
                    raise
        except OllamaEmbeddingError:
            raise
        except httpx.HTTPStatusError as e:
            raise OllamaEmbeddingError(
                f"Ollama API request failed with status {e.response.status_code}. "
                f"Ensure Ollama is running and model '{self.model}' is available."
            ) from e
        except httpx.ConnectError as e:
            raise OllamaEmbeddingError(
                f"Failed to connect to Ollama server at {self.base_url}. "
                f"Ensure Ollama is running (try: ollama serve)"
            ) from e
        except httpx.TimeoutException as e:
            raise OllamaEmbeddingError(
                f"Ollama API request timed out after {self.timeout}s. "
                f"The model may be loading or the request is too large."
            ) from e
        except httpx.RequestError as e:
            raise OllamaEmbeddingError(
                f"Ollama API request failed: {str(e)}"
            ) from e
        except (KeyError, ValueError, TypeError) as e:
            raise OllamaEmbeddingError(
                f"Failed to parse Ollama API response: {str(e)}"
            ) from e

    def _embed_with_batch_api(self, client: Any, texts: List[str]) -> List[List[float]]:
        """Embed texts with Ollama's batch endpoint."""
        embeddings: List[List[float]] = []

        for batch_start in range(0, len(texts), self.batch_size):
            batch = texts[batch_start:batch_start + self.batch_size]
            embeddings.extend(self._embed_batch_with_batch_api(client, batch))

        return embeddings

    def _embed_batch_with_batch_api(self, client: Any, batch: List[str]) -> List[List[float]]:
        """Embed one batch, splitting it if Ollama rejects the aggregate request."""
        url = f"{self.base_url}{self.BATCH_ENDPOINT}"
        response = client.post(
            url,
            json={
                "model": self.model,
                "input": batch,
            },
        )

        try:
            response.raise_for_status()
        except Exception as e:
            if self._should_fallback_to_legacy(e):
                raise
            if len(batch) > 1 and self._should_split_batch_error(e):
                midpoint = len(batch) // 2
                return (
                    self._embed_batch_with_batch_api(client, batch[:midpoint])
                    + self._embed_batch_with_batch_api(client, batch[midpoint:])
                )
            if len(batch) == 1 and self._should_split_text_error(e, batch[0]):
                return [self._embed_long_text_with_batch_api(client, batch[0])]
            raise

        result = response.json()
        batch_embeddings = result.get("embeddings")
        if not isinstance(batch_embeddings, list):
            raise OllamaEmbeddingError(
                f"Unexpected response format from Ollama API. "
                f"Expected 'embeddings' field but got: {list(result.keys())}"
            )
        if len(batch_embeddings) != len(batch):
            raise OllamaEmbeddingError(
                "Ollama batch embedding count mismatch: "
                f"expected {len(batch)}, got {len(batch_embeddings)}"
            )
        return batch_embeddings

    def _embed_with_legacy_api(self, client: Any, texts: List[str]) -> List[List[float]]:
        """Fallback for older Ollama versions that only expose /api/embeddings."""
        url = f"{self.base_url}{self.LEGACY_ENDPOINT}"
        embeddings: List[List[float]] = []

        for text in texts:
            response = client.post(
                url,
                json={
                    "model": self.model,
                    "prompt": text,
                },
            )
            response.raise_for_status()

            result = response.json()
            if "embedding" not in result:
                raise OllamaEmbeddingError(
                    f"Unexpected response format from Ollama API. "
                    f"Expected 'embedding' field but got: {list(result.keys())}"
                )
            embeddings.append(result["embedding"])

        return embeddings

    def _should_fallback_to_legacy(self, error: Any) -> bool:
        """Detect older Ollama servers that do not support /api/embed yet."""
        status_code = getattr(error.response, "status_code", None)
        return status_code in {404, 405, 501}

    def _should_split_batch_error(self, error: Any) -> bool:
        """Detect request-level failures that may be resolved by smaller batches."""
        status_code = getattr(error.response, "status_code", None)
        return status_code in {400, 413, 429}

    def _should_split_text_error(self, error: Any, text: str) -> bool:
        """Detect a single text that exceeds the model context window."""
        status_code = getattr(error.response, "status_code", None)
        response_text = getattr(error.response, "text", "").lower()
        return (
            status_code == 400
            and len(text) > 1
            and "context length" in response_text
        )

    def _embed_long_text_with_batch_api(self, client: Any, text: str) -> List[float]:
        """Embed an overlong text by averaging embeddings of recursive halves."""
        midpoint = len(text) // 2
        left = text[:midpoint].strip()
        right = text[midpoint:].strip()
        segments = [segment for segment in (left, right) if segment]
        segment_vectors: List[List[float]] = []

        for segment in segments:
            segment_vectors.extend(self._embed_batch_with_batch_api(client, [segment]))

        if not segment_vectors:
            raise OllamaEmbeddingError("Cannot embed empty text segments after splitting")

        dimension = len(segment_vectors[0])
        if any(len(vector) != dimension for vector in segment_vectors):
            raise OllamaEmbeddingError("Cannot average embeddings with inconsistent dimensions")

        return [
            sum(vector[index] for vector in segment_vectors) / len(segment_vectors)
            for index in range(dimension)
        ]
    
    def get_dimension(self) -> int:
        """Get the dimensionality of embeddings produced by this provider.
        
        Returns:
            The vector dimension configured for this instance.
        
        Note:
            The actual dimension may vary by model. Common dimensions:
            - nomic-embed-text: 768
            - mxbai-embed-large: 1024
            Configure via settings.embedding.dimensions or accepts default 768.
        """
        return self.dimension
