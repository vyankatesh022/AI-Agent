"""Unit tests for RRF fusion, weighted fusion, multi-query merging, and ownership isolation."""

import uuid
from unittest.mock import MagicMock

from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import RetrievalResult
from app.retrieval.ownership import revalidate_candidates_ownership
from app.retrieval.ranking import ResultRanker
from app.retrieval.reranker.mock import MockReranker


def _cand(cid: str, v: float = 0.0, k: float = 0.0, content: str = "chunk") -> RetrievalResult:
    return RetrievalResult(
        chunk_id=cid,
        document_id="doc-1",
        user_id="user-a",
        content=content,
        page_number=1,
        chunk_index=0,
        filename="handbook.pdf",
        vector_score=v,
        keyword_score=k,
        combined_score=max(v, k),
    )


def test_rrf_boosts_chunks_present_in_both_lists() -> None:
    ranker = ResultRanker(vector_weight=0.6, keyword_weight=0.4, fusion_strategy="rrf", rrf_k=60)
    vec = [_cand("c1", v=0.95), _cand("c2", v=0.80)]
    kw = [_cand("c2", k=0.90), _cand("c3", k=0.70)]

    ranked = ranker.merge_and_rank(vec, kw, top_k=5)
    assert [r.chunk_id for r in ranked] == ["c2", "c1", "c3"]
    assert ranked[0].rrf_score > ranked[1].rrf_score
    assert set(ranked[0].metadata["retrieval_sources"]) == {"vector", "keyword"}
    assert ranked[0].combined_score == 1.0


def test_weighted_fusion_preserved_as_alternative() -> None:
    ranker = ResultRanker(vector_weight=0.8, keyword_weight=0.2, fusion_strategy="weighted")
    vec = [_cand("c1", v=1.0)]
    kw = [_cand("c2", k=1.0)]

    ranked = ranker.merge_and_rank(vec, kw, top_k=2)
    assert ranked[0].chunk_id == "c1"
    assert abs(ranked[0].combined_score - 0.8) < 1e-6
    assert abs(ranked[1].combined_score - 0.2) < 1e-6


def test_multi_query_merge_deduplicates_across_subqueries() -> None:
    ranker = ResultRanker(fusion_strategy="rrf", rrf_k=60)
    b1 = [_cand("shared", v=0.8), _cand("only1", v=0.7)]
    b2 = [_cand("shared", v=0.75), _cand("only2", v=0.9)]

    merged = ranker.merge_multi_query([b1, b2], top_k=5)
    ids = [m.chunk_id for m in merged]
    assert len(ids) == len(set(ids)) == 3
    assert ids[0] == "shared"


def test_hybrid_retriever_skips_reranking_on_empty_candidates() -> None:
    mock_vec = MagicMock()
    mock_vec.retrieve.return_value = []
    mock_kw = MagicMock()
    mock_kw.retrieve.return_value = []
    reranker = MockReranker()

    retriever = HybridRetriever(
        vector_retriever=mock_vec,
        keyword_retriever=mock_kw,
        reranker=reranker,
        rerank_enabled=True,
    )
    batch = retriever.retrieve_with_details(user_id=uuid.uuid4(), query="nothing here")
    assert batch.results == []
    assert batch.retrieved_candidate_count == 0
    assert batch.reranking_latency_ms == 0.0
    assert reranker.call_count == 0


def test_ownership_revalidation_drops_cross_user_or_non_ready_chunks() -> None:
    user_a = uuid.uuid4()
    owned_chunk_id = uuid.uuid4()
    foreign_chunk_id = uuid.uuid4()

    db = MagicMock()
    mapping_result = MagicMock()
    mapping_result.mappings.return_value.all.return_value = [
        {"chunk_id": owned_chunk_id, "document_id": uuid.uuid4(), "filename": "a.pdf"}
    ]
    db.execute.return_value = mapping_result

    c_owned = _cand(str(owned_chunk_id), v=0.8, content="User A policy")
    c_foreign = _cand(str(foreign_chunk_id), v=0.95, content="User B secret")

    verified = revalidate_candidates_ownership(db, user_a, [c_owned, c_foreign])
    assert [c.chunk_id for c in verified] == [str(owned_chunk_id)]
    assert verified[0].user_id == str(user_a)
