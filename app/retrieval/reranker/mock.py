"""Deterministic offline reranker for automated testing and fallback validation."""

import re
import time

from app.retrieval.models import RetrievalResult
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.reranker.models import RerankResponse, RerankResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to",
    "of", "for", "with", "by", "as", "and", "or", "about", "what", "does",
    "do", "did", "how", "why", "when", "where", "which", "who", "this", "that",
    "it", "my", "me", "your", "from", "be", "can", "will", "into", "over",
}


def _tokenize(text: str) -> set[str]:
    tokens = _TOKEN_RE.findall((text or "").lower())
    meaningful = {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}
    return meaningful or set(tokens)


class MockReranker(BaseReranker):
    """Deterministic lexical + fusion-score reranker producing normalized [0, 1] scores."""

    def __init__(
        self,
        model_name: str = "mock-lexical-reranker-v1",
        min_score: float | None = 0.05,
        simulate_error: str | None = None,
        fallback_on_error: bool = True,
        batch_size: int = 16,
    ) -> None:
        self._model_name = model_name
        self._default_min_score = min_score
        self.simulate_error = simulate_error
        self.fallback_on_error = fallback_on_error
        self.batch_size = max(1, batch_size)
        self.call_count = 0

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def score_type(self) -> str:
        return "normalized"

    @property
    def default_min_score(self) -> float | None:
        return self._default_min_score

    def _compute_score(self, query: str, query_tokens: set[str], content: str, base_score: float) -> float:
        doc_lower = (content or "").lower()
        doc_tokens = _tokenize(content)
        if not query_tokens or not doc_tokens:
            return 0.0

        overlap_ratio = len(query_tokens & doc_tokens) / len(query_tokens)
        phrase_bonus = 0.2 if query.strip().lower() in doc_lower else 0.0
        # Blend lexical relevance heavily with Stage 1 normalized signal
        clamped_base = max(0.0, min(1.0, base_score))
        score = 0.72 * overlap_ratio + phrase_bonus + 0.08 * clamped_base
        return round(max(0.0, min(1.0, score)), 4)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RerankResponse:
        if not candidates or not query or not query.strip():
            return RerankResponse(
                results=[],
                provider=self.provider_name,
                model=self.model_name,
                score_type=self.score_type,
                latency_ms=0.0,
                fallback_used=False,
                filtered_count=0,
                input_count=len(candidates),
            )

        self.call_count += 1
        start = time.perf_counter()

        if self.simulate_error:
            latency_ms = (time.perf_counter() - start) * 1000.0
            if self.fallback_on_error:
                return self._build_fallback_response(
                    candidates, top_k, latency_ms, self.simulate_error
                )
            raise RuntimeError(self.simulate_error)

        query_tokens = _tokenize(query)
        threshold = min_score if min_score is not None else self._default_min_score

        scored: list[tuple[RetrievalResult, float]] = []
        for idx in range(0, len(candidates), self.batch_size):
            batch = candidates[idx : idx + self.batch_size]
            for cand in batch:
                score = self._compute_score(
                    query=query,
                    query_tokens=query_tokens,
                    content=cand.content,
                    base_score=cand.combined_score,
                )
                scored.append((cand, score))

        scored.sort(key=lambda pair: (pair[1], pair[0].combined_score), reverse=True)

        kept: list[tuple[RetrievalResult, float]] = []
        filtered_count = 0
        for cand, score in scored:
            if threshold is not None and score < threshold:
                filtered_count += 1
                continue
            kept.append((cand, score))

        limit = top_k if top_k is not None else len(kept)
        latency_ms = (time.perf_counter() - start) * 1000.0

        results = [
            RerankResult(
                candidate=cand,
                rerank_score=score,
                original_score=cand.combined_score,
                rank=rank,
                score_type=self.score_type,
            )
            for rank, (cand, score) in enumerate(kept[:limit], start=1)
        ]

        return RerankResponse(
            results=results,
            provider=self.provider_name,
            model=self.model_name,
            score_type=self.score_type,
            latency_ms=round(latency_ms, 2),
            fallback_used=False,
            filtered_count=filtered_count,
            input_count=len(candidates),
        )
