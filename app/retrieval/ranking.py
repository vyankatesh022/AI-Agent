"""Result merging, deduplication, Reciprocal Rank Fusion (RRF), and weighted scoring."""

import logging

from app.config import get_settings
from app.retrieval.models import RetrievalResult

logger = logging.getLogger(__name__)


def _candidate_key(candidate: RetrievalResult) -> str:
    """Stable deduplication identifier for a retrieved chunk."""
    return candidate.chunk_id or f"{candidate.document_id}_{candidate.chunk_index}"


class ResultRanker:
    """Merges and ranks multi-modal candidates via RRF or weighted score fusion."""

    def __init__(
        self,
        vector_weight: float | None = None,
        keyword_weight: float | None = None,
        fusion_strategy: str | None = None,
        rrf_k: int | None = None,
    ) -> None:
        settings = get_settings()
        self.vector_weight = (
            vector_weight
            if vector_weight is not None
            else settings.VECTOR_RETRIEVAL_WEIGHT
        )
        self.keyword_weight = (
            keyword_weight
            if keyword_weight is not None
            else settings.KEYWORD_RETRIEVAL_WEIGHT
        )
        self.fusion_strategy = (
            (fusion_strategy or settings.RETRIEVAL_FUSION_STRATEGY).strip().lower()
        )
        self.rrf_k = max(1, int(rrf_k if rrf_k is not None else settings.RRF_K))

    def merge_and_rank(
        self,
        vector_results: list[RetrievalResult],
        keyword_results: list[RetrievalResult],
        top_k: int = 4,
        fusion_strategy: str | None = None,
    ) -> list[RetrievalResult]:
        """Deduplicate by chunk_id, compute fused scores, and return top-k sorted candidates."""
        strategy = (fusion_strategy or self.fusion_strategy).strip().lower()
        if strategy == "rrf":
            return self.reciprocal_rank_fusion(
                ranked_lists={
                    "vector": vector_results,
                    "keyword": keyword_results,
                },
                top_k=top_k,
            )
        return self._weighted_merge(vector_results, keyword_results, top_k=top_k)

    def _weighted_merge(
        self,
        vector_results: list[RetrievalResult],
        keyword_results: list[RetrievalResult],
        top_k: int = 4,
    ) -> list[RetrievalResult]:
        """Legacy weighted linear score fusion retained as configurable alternative."""
        merged_map: dict[str, RetrievalResult] = {}
        total_weight = self.vector_weight + self.keyword_weight
        if total_weight <= 0:
            total_weight = 1.0

        # 1. Process vector results
        for vr in vector_results:
            key = _candidate_key(vr)
            meta = dict(vr.metadata)
            meta["retrieval_sources"] = ["vector"]
            meta["fusion_strategy"] = "weighted"

            combined = (self.vector_weight * vr.vector_score) / total_weight

            merged_map[key] = RetrievalResult(
                chunk_id=vr.chunk_id,
                document_id=vr.document_id,
                user_id=vr.user_id,
                content=vr.content,
                page_number=vr.page_number,
                chunk_index=vr.chunk_index,
                filename=vr.filename,
                vector_score=vr.vector_score,
                keyword_score=0.0,
                combined_score=combined,
                rrf_score=0.0,
                metadata=meta,
            )

        # 2. Merge keyword results (deduplicating by chunk identifier)
        for kr in keyword_results:
            key = _candidate_key(kr)
            if key in merged_map:
                existing = merged_map[key]
                existing.keyword_score = kr.keyword_score
                existing.combined_score = (
                    self.vector_weight * existing.vector_score
                    + self.keyword_weight * kr.keyword_score
                ) / total_weight
                existing.metadata["retrieval_sources"] = ["vector", "keyword"]
            else:
                meta = dict(kr.metadata)
                meta["retrieval_sources"] = ["keyword"]
                meta["fusion_strategy"] = "weighted"
                combined = (self.keyword_weight * kr.keyword_score) / total_weight

                merged_map[key] = RetrievalResult(
                    chunk_id=kr.chunk_id,
                    document_id=kr.document_id,
                    user_id=kr.user_id,
                    content=kr.content,
                    page_number=kr.page_number,
                    chunk_index=kr.chunk_index,
                    filename=kr.filename,
                    vector_score=0.0,
                    keyword_score=kr.keyword_score,
                    combined_score=combined,
                    rrf_score=0.0,
                    metadata=meta,
                )

        ranked = sorted(
            merged_map.values(),
            key=lambda r: r.combined_score,
            reverse=True,
        )
        for pos, item in enumerate(ranked[:top_k], start=1):
            item.rank_position = pos

        logger.debug(
            "Weighted-ranked %d unique candidates (vector=%d, keyword=%d, returning top %d)",
            len(ranked),
            len(vector_results),
            len(keyword_results),
            min(top_k, len(ranked)),
        )
        return ranked[:top_k]

    def reciprocal_rank_fusion(
        self,
        ranked_lists: dict[str, list[RetrievalResult]],
        top_k: int = 20,
        rrf_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Fuse arbitrary ranked candidate lists using Reciprocal Rank Fusion (RRF).

        RRF score(d) = sum_{list L} weight_L / (k + rank_L(d)), where ranks are 1-indexed.
        """
        k = max(1, int(rrf_k if rrf_k is not None else self.rrf_k))
        merged_map: dict[str, RetrievalResult] = {}
        list_weights = {
            "vector": self.vector_weight if self.vector_weight > 0 else 1.0,
            "keyword": self.keyword_weight if self.keyword_weight > 0 else 1.0,
        }

        for source_name, candidates in ranked_lists.items():
            # Keep best rank per unique chunk within each list
            seen_in_list: set[str] = set()
            weight = list_weights.get(source_name, 1.0)
            for rank_idx, cand in enumerate(candidates, start=1):
                key = _candidate_key(cand)
                if key in seen_in_list:
                    continue
                seen_in_list.add(key)

                contribution = weight / (k + rank_idx)

                if key in merged_map:
                    existing = merged_map[key]
                    existing.rrf_score += contribution
                    existing.vector_score = max(existing.vector_score, cand.vector_score)
                    existing.keyword_score = max(
                        existing.keyword_score, cand.keyword_score
                    )
                    sources = list(existing.metadata.get("retrieval_sources", []))
                    if source_name not in sources:
                        sources.append(source_name)
                    existing.metadata["retrieval_sources"] = sources
                else:
                    meta = dict(cand.metadata)
                    sources = list(meta.get("retrieval_sources", []))
                    if source_name not in sources:
                        sources.append(source_name)
                    meta["retrieval_sources"] = sources
                    meta["fusion_strategy"] = "rrf"
                    merged_map[key] = RetrievalResult(
                        chunk_id=cand.chunk_id,
                        document_id=cand.document_id,
                        user_id=cand.user_id,
                        content=cand.content,
                        page_number=cand.page_number,
                        chunk_index=cand.chunk_index,
                        filename=cand.filename,
                        vector_score=cand.vector_score,
                        keyword_score=cand.keyword_score,
                        combined_score=contribution,
                        rrf_score=contribution,
                        rerank_score=cand.rerank_score,
                        metadata=meta,
                    )

        ranked = sorted(
            merged_map.values(),
            key=lambda r: (r.rrf_score, r.vector_score + r.keyword_score),
            reverse=True,
        )

        # Normalize combined_score to [0, 1] relative to theoretical max RRF score
        # while keeping the raw unnormalized value in rrf_score.
        max_rrf = ranked[0].rrf_score if ranked and ranked[0].rrf_score > 0 else 1.0
        for pos, item in enumerate(ranked, start=1):
            item.rank_position = pos
            item.combined_score = round(item.rrf_score / max_rrf, 6)
            item.metadata["rrf_score"] = round(item.rrf_score, 6)

        logger.debug(
            "RRF-ranked %d unique candidates across %d lists (k=%d, returning top %d)",
            len(ranked),
            len(ranked_lists),
            k,
            min(top_k, len(ranked)),
        )
        return ranked[:top_k]

    def merge_multi_query(
        self,
        query_batches: list[list[RetrievalResult]],
        top_k: int = 20,
        fusion_strategy: str | None = None,
    ) -> list[RetrievalResult]:
        """Deduplicate and fuse ranked candidate lists from multiple subqueries."""
        if not query_batches:
            return []

        ranked_lists = {
            f"subquery_{idx}": batch
            for idx, batch in enumerate(query_batches, start=1)
            if batch
        }
        if not ranked_lists:
            return []

        strategy = (fusion_strategy or self.fusion_strategy).strip().lower()
        if strategy == "rrf":
            return self.reciprocal_rank_fusion(ranked_lists=ranked_lists, top_k=top_k)

        # Weighted fallback: keep highest combined score per unique chunk
        merged: dict[str, RetrievalResult] = {}
        for source_name, batch in ranked_lists.items():
            for cand in batch:
                key = _candidate_key(cand)
                if key not in merged or cand.combined_score > merged[key].combined_score:
                    meta = dict(cand.metadata)
                    sources = list(meta.get("retrieval_sources", []))
                    if source_name not in sources:
                        sources.append(source_name)
                    meta["retrieval_sources"] = sources
                    merged[key] = RetrievalResult(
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
                        rerank_score=cand.rerank_score,
                        metadata=meta,
                    )
        ranked = sorted(merged.values(), key=lambda r: r.combined_score, reverse=True)
        for pos, item in enumerate(ranked[:top_k], start=1):
            item.rank_position = pos
        return ranked[:top_k]
