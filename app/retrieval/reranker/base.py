"""Abstract base interface for document reranking providers."""

import asyncio
from abc import ABC, abstractmethod

from app.retrieval.models import RetrievalResult
from app.retrieval.reranker.models import RerankResponse, RerankResult


class BaseReranker(ABC):
    """Extensible interface for local or external query-document rerankers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier for this reranking provider."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Model identifier used for scoring."""

    @property
    def score_type(self) -> str:
        """Score scale returned by this reranker ('logit', 'probability', or 'normalized')."""
        return "normalized"

    @property
    def default_min_score(self) -> float | None:
        """Calibrated minimum relevance score for this reranker, or None for no filtering."""
        return None

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RerankResponse:
        """Score and reorder retrieval candidates against the query."""

    async def arerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RerankResponse:
        """Run reranking off the FastAPI event loop via worker thread."""
        return await asyncio.to_thread(
            self.rerank,
            query,
            candidates,
            top_k,
            min_score,
        )

    def _build_fallback_response(
        self,
        candidates: list[RetrievalResult],
        top_k: int | None,
        latency_ms: float,
        error: str,
    ) -> RerankResponse:
        """Preserve original Stage 1 ordering when reranking fails or times out."""
        limit = top_k if top_k is not None else len(candidates)
        ordered = candidates[:limit]
        results = [
            RerankResult(
                candidate=cand,
                rerank_score=cand.combined_score,
                original_score=cand.combined_score,
                rank=rank,
                score_type="retrieval_fallback",
            )
            for rank, cand in enumerate(ordered, start=1)
        ]
        return RerankResponse(
            results=results,
            provider=self.provider_name,
            model=self.model_name,
            score_type="retrieval_fallback",
            latency_ms=round(latency_ms, 2),
            fallback_used=True,
            filtered_count=0,
            input_count=len(candidates),
            error=error,
        )
