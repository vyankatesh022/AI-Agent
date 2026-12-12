"""Structured data models for two-stage reranking results."""

from dataclasses import asdict, dataclass, field
from typing import Any

from app.retrieval.models import RetrievalResult


@dataclass
class RerankResult:
    """Single reranked candidate preserving full retrieval provenance and scores."""

    candidate: RetrievalResult
    rerank_score: float
    original_score: float
    rank: int
    score_type: str = "logit"

    @property
    def chunk_id(self) -> str:
        return self.candidate.chunk_id

    @property
    def document_id(self) -> str:
        return self.candidate.document_id

    @property
    def page_number(self) -> int:
        return self.candidate.page_number

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.candidate.chunk_id,
            "document_id": self.candidate.document_id,
            "user_id": self.candidate.user_id,
            "filename": self.candidate.filename,
            "page_number": self.candidate.page_number,
            "chunk_index": self.candidate.chunk_index,
            "original_score": self.original_score,
            "rerank_score": self.rerank_score,
            "rank": self.rank,
            "score_type": self.score_type,
        }


@dataclass
class RerankResponse:
    """Aggregate output of a reranker invocation with latency and fallback diagnostics."""

    results: list[RerankResult] = field(default_factory=list)
    provider: str = "none"
    model: str = ""
    score_type: str = "normalized"
    latency_ms: float = 0.0
    fallback_used: bool = False
    filtered_count: int = 0
    input_count: int = 0
    error: str | None = None

    def to_retrieval_results(self) -> list[RetrievalResult]:
        """Return ordered RetrievalResult objects enriched with rerank_score."""
        output: list[RetrievalResult] = []
        for item in self.results:
            cand = item.candidate
            meta = dict(cand.metadata)
            meta["original_retrieval_score"] = item.original_score
            meta["rerank_score"] = item.rerank_score
            meta["rerank_score_type"] = item.score_type
            meta["rerank_provider"] = self.provider
            meta["rerank_model"] = self.model
            output.append(
                RetrievalResult(
                    chunk_id=cand.chunk_id,
                    document_id=cand.document_id,
                    user_id=cand.user_id,
                    content=cand.content,
                    page_number=cand.page_number,
                    chunk_index=cand.chunk_index,
                    filename=cand.filename,
                    vector_score=cand.vector_score,
                    keyword_score=cand.keyword_score,
                    combined_score=cand.combined_score,
                    rrf_score=cand.rrf_score,
                    rerank_score=item.rerank_score,
                    rank_position=item.rank,
                    metadata=meta,
                )
            )
        return output

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
