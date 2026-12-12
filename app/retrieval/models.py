"""Data models for retrieval candidates, scores, and hybrid search results."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """Normalized retrieval candidate with provenance and multi-modal scores."""

    chunk_id: str
    document_id: str
    user_id: str
    content: str
    page_number: int
    chunk_index: int
    filename: str
    vector_score: float = 0.0
    keyword_score: float = 0.0
    combined_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    rank_position: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert result into a serializable dictionary."""
        return asdict(self)


@dataclass
class RetrievalBatch:
    """Structured output of a single or multi-stage retrieval execution."""

    results: list[RetrievalResult]
    retrieval_strategy: str = "hybrid"
    fusion_strategy: str = "rrf"
    retrieved_candidate_count: int = 0
    reranked_candidate_count: int = 0
    filtered_out_count: int = 0
    reranker_provider: str | None = None
    reranker_model: str | None = None
    reranker_fallback_used: bool = False
    retrieval_latency_ms: float = 0.0
    reranking_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert retrieval batch metadata and results into a serializable dict."""
        return asdict(self)
