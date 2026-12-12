"""Two-stage hybrid retriever: candidate retrieval (FAISS + FTS + RRF) and reranking."""

import logging
import time
import uuid

from sqlalchemy.orm import Session

from app.config import get_settings
from app.documents.embeddings import BaseEmbeddingProvider
from app.retrieval.keyword import KeywordRetriever
from app.retrieval.models import RetrievalBatch, RetrievalResult
from app.retrieval.ownership import revalidate_candidates_ownership
from app.retrieval.ranking import ResultRanker
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.reranker.factory import RerankerFactory
from app.retrieval.vector import VectorRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Two-stage retriever combining dense FAISS search, PostgreSQL FTS, fusion, and reranking."""

    def __init__(
        self,
        vector_retriever: VectorRetriever | None = None,
        keyword_retriever: KeywordRetriever | None = None,
        ranker: ResultRanker | None = None,
        reranker: BaseReranker | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        db_session: Session | None = None,
        fusion_strategy: str | None = None,
        rerank_enabled: bool | None = None,
        candidate_k: int | None = None,
    ) -> None:
        self.settings = get_settings()
        self.vector_retriever = vector_retriever or VectorRetriever(
            embedding_provider=embedding_provider,
        )
        self.keyword_retriever = keyword_retriever or KeywordRetriever(
            db_session=db_session,
        )
        self.fusion_strategy = (
            (fusion_strategy or self.settings.RETRIEVAL_FUSION_STRATEGY).strip().lower()
        )
        self.ranker = ranker or ResultRanker(
            vector_weight=self.settings.VECTOR_RETRIEVAL_WEIGHT,
            keyword_weight=self.settings.KEYWORD_RETRIEVAL_WEIGHT,
            fusion_strategy=self.fusion_strategy,
            rrf_k=self.settings.RRF_K,
        )
        self._explicit_reranker = reranker
        self.rerank_enabled = (
            rerank_enabled
            if rerank_enabled is not None
            else self.settings.RERANKER_ENABLED
        )
        self.candidate_k = max(
            1,
            int(
                candidate_k
                if candidate_k is not None
                else self.settings.RETRIEVAL_CANDIDATE_K
            ),
        )
        self._db = db_session

    def _get_reranker(self, rerank_override: bool | None = None) -> BaseReranker | None:
        enabled = self.rerank_enabled if rerank_override is None else rerank_override
        if not enabled:
            return None
        if self._explicit_reranker is not None:
            return self._explicit_reranker
        try:
            return RerankerFactory.create_reranker(settings=self.settings)
        except Exception as exc:
            logger.warning("Failed to initialize reranker; continuing without reranking: %s", exc)
            return None

    def retrieve_candidates(
        self,
        user_id: uuid.UUID,
        query: str,
        strategy: str = "hybrid",
        subqueries: list[str] | None = None,
        candidate_k: int | None = None,
        fusion_strategy: str | None = None,
        db: Session | None = None,
        revalidate_ownership: bool = True,
    ) -> tuple[list[RetrievalResult], float]:
        """Stage 1: retrieve, verify ownership, deduplicate, and fuse candidates."""
        clean_query = query.strip() if query else ""
        if not clean_query and not subqueries:
            return [], 0.0

        start = time.perf_counter()
        session = db or self._db
        selected_strategy = (strategy or "hybrid").strip().lower()
        selected_fusion = (fusion_strategy or self.fusion_strategy).strip().lower()
        depth = max(1, candidate_k or self.candidate_k)

        if selected_strategy == "multi_query" and subqueries:
            batches: list[list[RetrievalResult]] = []
            for subq in subqueries:
                subq_clean = subq.strip()
                if not subq_clean:
                    continue
                v_cands = self.vector_retriever.retrieve(
                    user_id=user_id, query=subq_clean, top_k=depth
                )
                k_cands = self.keyword_retriever.retrieve(
                    user_id=user_id, query=subq_clean, top_k=depth, db=session
                )
                fused = self.ranker.merge_and_rank(
                    vector_results=v_cands,
                    keyword_results=k_cands,
                    top_k=depth,
                    fusion_strategy=selected_fusion,
                )
                batches.append(fused)
            candidates = self.ranker.merge_multi_query(
                query_batches=batches,
                top_k=depth,
                fusion_strategy=selected_fusion,
            )
        elif selected_strategy == "vector":
            candidates = self.vector_retriever.retrieve(
                user_id=user_id, query=clean_query, top_k=depth
            )
            for pos, item in enumerate(candidates, start=1):
                item.rank_position = pos
        elif selected_strategy == "keyword":
            candidates = self.keyword_retriever.retrieve(
                user_id=user_id, query=clean_query, top_k=depth, db=session
            )
            for pos, item in enumerate(candidates, start=1):
                item.rank_position = pos
        else:
            vector_candidates = self.vector_retriever.retrieve(
                user_id=user_id, query=clean_query, top_k=depth
            )
            keyword_candidates = self.keyword_retriever.retrieve(
                user_id=user_id, query=clean_query, top_k=depth, db=session
            )
            candidates = self.ranker.merge_and_rank(
                vector_results=vector_candidates,
                keyword_results=keyword_candidates,
                top_k=depth,
                fusion_strategy=selected_fusion,
            )

        # Revalidate vector-sourced candidates against PostgreSQL ownership & readiness
        if revalidate_ownership and session is not None and candidates:
            candidates = revalidate_candidates_ownership(
                db=session,
                user_id=user_id,
                candidates=candidates,
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        return candidates, round(latency_ms, 2)

    def retrieve_with_details(
        self,
        user_id: uuid.UUID,
        query: str,
        top_k: int | None = None,
        strategy: str = "hybrid",
        subqueries: list[str] | None = None,
        fusion_strategy: str | None = None,
        rerank: bool | None = None,
        min_score: float | None = None,
        candidate_k: int | None = None,
        db: Session | None = None,
        revalidate_ownership: bool = True,
    ) -> RetrievalBatch:
        """Execute two-stage retrieval and return full scores, counts, and latency metadata."""
        selected_fusion = (fusion_strategy or self.fusion_strategy).strip().lower()
        final_k = top_k or self.settings.RERANKER_TOP_K or self.settings.RAG_TOP_K
        depth = max(final_k, candidate_k or self.candidate_k)

        candidates, retrieval_latency_ms = self.retrieve_candidates(
            user_id=user_id,
            query=query,
            strategy=strategy,
            subqueries=subqueries,
            candidate_k=depth,
            fusion_strategy=selected_fusion,
            db=db,
            revalidate_ownership=revalidate_ownership,
        )

        # Skip unnecessary reranking when Stage 1 returns no candidates
        if not candidates:
            return RetrievalBatch(
                results=[],
                retrieval_strategy=strategy,
                fusion_strategy=selected_fusion,
                retrieved_candidate_count=0,
                reranked_candidate_count=0,
                filtered_out_count=0,
                retrieval_latency_ms=retrieval_latency_ms,
                reranking_latency_ms=0.0,
            )

        reranker = self._get_reranker(rerank_override=rerank)
        if reranker is None:
            return RetrievalBatch(
                results=candidates[:final_k],
                retrieval_strategy=strategy,
                fusion_strategy=selected_fusion,
                retrieved_candidate_count=len(candidates),
                reranked_candidate_count=0,
                filtered_out_count=0,
                retrieval_latency_ms=retrieval_latency_ms,
                reranking_latency_ms=0.0,
            )

        threshold = (
            min_score
            if min_score is not None
            else self.settings.RERANKER_MIN_RELEVANCE_SCORE
        )
        rerank_response = reranker.rerank(
            query=query.strip(),
            candidates=candidates,
            top_k=final_k,
            min_score=threshold,
        )
        final_results = rerank_response.to_retrieval_results()

        logger.info(
            "Two-stage retrieval completed: user=%s strategy=%s fusion=%s "
            "candidates=%d reranked=%d filtered=%d fallback=%s ret_ms=%.1f rerank_ms=%.1f",
            user_id,
            strategy,
            selected_fusion,
            len(candidates),
            len(final_results),
            rerank_response.filtered_count,
            rerank_response.fallback_used,
            retrieval_latency_ms,
            rerank_response.latency_ms,
        )

        return RetrievalBatch(
            results=final_results,
            retrieval_strategy=strategy,
            fusion_strategy=selected_fusion,
            retrieved_candidate_count=len(candidates),
            reranked_candidate_count=len(final_results),
            filtered_out_count=rerank_response.filtered_count,
            reranker_provider=rerank_response.provider,
            reranker_model=rerank_response.model,
            reranker_fallback_used=rerank_response.fallback_used,
            retrieval_latency_ms=retrieval_latency_ms,
            reranking_latency_ms=rerank_response.latency_ms,
        )

    def retrieve(
        self,
        user_id: uuid.UUID,
        query: str,
        top_k: int | None = None,
        db: Session | None = None,
    ) -> list[RetrievalResult]:
        """Backward-compatible hybrid retrieval returning top-k ranked RetrievalResult items."""
        batch = self.retrieve_with_details(
            user_id=user_id,
            query=query,
            top_k=top_k or self.settings.RAG_TOP_K,
            db=db,
        )
        return batch.results
