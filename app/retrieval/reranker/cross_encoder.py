"""Local cross-encoder reranker backed by Sentence Transformers with CPU support."""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, ClassVar

from app.retrieval.models import RetrievalResult
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.reranker.models import RerankResponse, RerankResult

logger = logging.getLogger(__name__)

# Calibrated default relevance cutoffs for raw-logit vs probability cross-encoders
_CALIBRATED_DEFAULTS: dict[str, tuple[str, float]] = {
    "ms-marco": ("logit", -2.0),
    "bge-reranker": ("logit", -1.5),
    "jina-reranker": ("probability", 0.2),
}


def _infer_score_calibration(model_name: str) -> tuple[str, float]:
    """Infer score scale and calibrated default threshold from model identifier."""
    lower = model_name.lower()
    for key, calibration in _CALIBRATED_DEFAULTS.items():
        if key in lower:
            return calibration
    return ("logit", -2.0)


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker with thread-safe model caching, batching, and fallback."""

    _model_cache: ClassVar[dict[tuple[str, str], Any]] = {}
    _cache_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 16,
        timeout_seconds: float = 15.0,
        min_score: float | None = None,
        fallback_on_error: bool = True,
    ) -> None:
        self._model_name = model_name
        self.device = device
        self.batch_size = max(1, batch_size)
        self.timeout_seconds = max(0.5, timeout_seconds)
        self.fallback_on_error = fallback_on_error
        self._score_type, calibrated_default = _infer_score_calibration(model_name)
        self._default_min_score = (
            min_score if min_score is not None else calibrated_default
        )

    @property
    def provider_name(self) -> str:
        return "cross_encoder"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def score_type(self) -> str:
        return self._score_type

    @property
    def default_min_score(self) -> float | None:
        return self._default_min_score

    @classmethod
    def clear_cache(cls) -> None:
        """Release cached cross-encoder model instances."""
        with cls._cache_lock:
            cls._model_cache.clear()

    def _get_model(self) -> Any:
        """Lazily load and cache the Sentence Transformers CrossEncoder model."""
        cache_key = (self._model_name, self.device)
        with self._cache_lock:
            if cache_key in self._model_cache:
                return self._model_cache[cache_key]

            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for CrossEncoderReranker. "
                    "Install with `pip install sentence-transformers` or set "
                    "RERANKER_PROVIDER=mock."
                ) from exc

            logger.info(
                "Loading CrossEncoder model '%s' on device '%s'",
                self._model_name,
                self.device,
            )
            model = CrossEncoder(self._model_name, device=self.device)
            self._model_cache[cache_key] = model
            return model

    def _score_pairs(self, query: str, candidates: list[RetrievalResult]) -> list[float]:
        """Run batched cross-encoder inference over (query, document) pairs."""
        model = self._get_model()
        pairs = [(query, cand.content or "") for cand in candidates]
        raw_scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in raw_scores]

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RerankResponse:
        """Score, filter by calibrated threshold, and sort candidates descending."""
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

        start = time.perf_counter()
        threshold = min_score if min_score is not None else self._default_min_score

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self._score_pairs, query.strip(), candidates)
                scores = future.result(timeout=self.timeout_seconds)
        except FuturesTimeoutError as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            msg = f"Cross-encoder reranking timed out after {self.timeout_seconds:.1f}s"
            logger.warning("%s (model=%s)", msg, self._model_name)
            if self.fallback_on_error:
                return self._build_fallback_response(candidates, top_k, latency_ms, msg)
            raise TimeoutError(msg) from exc
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            msg = f"Cross-encoder reranking failed: {exc}"
            logger.warning("%s (model=%s)", msg, self._model_name)
            if self.fallback_on_error:
                return self._build_fallback_response(candidates, top_k, latency_ms, msg)
            raise

        scored_pairs = list(zip(candidates, scores, strict=False))
        scored_pairs.sort(key=lambda pair: pair[1], reverse=True)

        kept: list[tuple[RetrievalResult, float]] = []
        filtered_count = 0
        for cand, score in scored_pairs:
            if threshold is not None and score < threshold:
                filtered_count += 1
                continue
            kept.append((cand, score))

        limit = top_k if top_k is not None else len(kept)
        final_pairs = kept[:limit]
        latency_ms = (time.perf_counter() - start) * 1000.0

        results = [
            RerankResult(
                candidate=cand,
                rerank_score=score,
                original_score=cand.combined_score,
                rank=rank,
                score_type=self.score_type,
            )
            for rank, (cand, score) in enumerate(final_pairs, start=1)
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
