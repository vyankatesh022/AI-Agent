"""Unit tests for the modular reranker subsystem."""

import asyncio

import pytest

from app.config import Settings
from app.retrieval.models import RetrievalResult
from app.retrieval.reranker.cross_encoder import (
    CrossEncoderReranker,
    _infer_score_calibration,
)
from app.retrieval.reranker.factory import RerankerFactory
from app.retrieval.reranker.mock import MockReranker


def _make_candidate(cid: str, content: str, score: float = 0.5, page: int = 1) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=cid,
        document_id="doc-1",
        user_id="user-1",
        content=content,
        page_number=page,
        chunk_index=0,
        filename="policy.pdf",
        vector_score=score,
        combined_score=score,
    )


def test_reranker_empty_candidates_skips_scoring() -> None:
    reranker = MockReranker()
    resp = reranker.rerank("employee leave", [])
    assert resp.results == []
    assert reranker.call_count == 0
    assert resp.input_count == 0


def test_mock_reranker_reorders_by_relevance_and_preserves_provenance() -> None:
    c1 = _make_candidate("c1", "Office parking garage rules and permit fees.", score=0.95, page=3)
    c2 = _make_candidate("c2", "Employee sick leave policy allows 12 paid days annually.", score=0.40, page=2)
    c3 = _make_candidate("c3", "General annual holiday schedule.", score=0.60, page=1)

    reranker = MockReranker(min_score=0.05)
    resp = reranker.rerank("employee sick leave policy", [c1, c2, c3], top_k=2)

    assert not resp.fallback_used
    assert len(resp.results) >= 1
    assert resp.results[0].chunk_id == "c2"
    assert resp.results[0].page_number == 2
    assert resp.results[0].original_score == 0.40
    assert resp.results[0].rerank_score > 0.5
    assert resp.results[0].rank == 1

    enriched = resp.to_retrieval_results()
    assert enriched[0].document_id == "doc-1"
    assert enriched[0].rerank_score == resp.results[0].rerank_score


def test_mock_reranker_threshold_filters_irrelevant_chunks() -> None:
    c1 = _make_candidate("c1", "Unrelated baking recipe for sourdough bread.", score=0.3)
    reranker = MockReranker(min_score=0.25)
    resp = reranker.rerank("employee sick leave policy", [c1])
    assert resp.results == []
    assert resp.filtered_count == 1


def test_mock_reranker_fallback_on_error() -> None:
    c1 = _make_candidate("c1", "First chunk", score=0.9)
    c2 = _make_candidate("c2", "Second chunk", score=0.7)
    reranker = MockReranker(simulate_error="simulated failure", fallback_on_error=True)

    resp = reranker.rerank("query", [c1, c2], top_k=2)
    assert resp.fallback_used is True
    assert resp.error == "simulated failure"
    assert [r.chunk_id for r in resp.results] == ["c1", "c2"]


def test_mock_reranker_raises_when_fallback_disabled() -> None:
    c1 = _make_candidate("c1", "First chunk", score=0.9)
    reranker = MockReranker(simulate_error="boom", fallback_on_error=False)
    with pytest.raises(RuntimeError, match="boom"):
        reranker.rerank("query", [c1])


def test_async_arerank_executes_cleanly() -> None:
    c1 = _make_candidate("c1", "Sick leave policy provides paid medical days.", score=0.5)
    reranker = MockReranker()
    resp = asyncio.run(reranker.arerank("sick leave policy", [c1], top_k=1))
    assert len(resp.results) == 1
    assert resp.results[0].chunk_id == "c1"


def test_cross_encoder_score_calibration() -> None:
    stype, thresh = _infer_score_calibration("cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert stype == "logit"
    assert thresh < 0.0

    stype2, thresh2 = _infer_score_calibration("jinaai/jina-reranker-v2")
    assert stype2 == "probability"
    assert 0.0 < thresh2 < 1.0


def test_cross_encoder_fallback_when_dependency_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    CrossEncoderReranker.clear_cache()
    reranker = CrossEncoderReranker(model_name="fake-model", fallback_on_error=True)

    def _fail_load() -> object:
        raise RuntimeError("sentence-transformers missing")

    monkeypatch.setattr(reranker, "_get_model", _fail_load)
    c1 = _make_candidate("c1", "Alpha", score=0.8)
    resp = reranker.rerank("alpha", [c1], top_k=1)
    assert resp.fallback_used is True
    assert resp.results[0].chunk_id == "c1"


def test_reranker_factory_caches_instances_and_supports_none() -> None:
    RerankerFactory.clear_custom_rerankers()
    settings = Settings(
        SECRET_KEY="x" * 32,
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        RERANKER_ENABLED=True,
        RERANKER_PROVIDER="mock",
    )
    r1 = RerankerFactory.create_reranker(settings=settings)
    r2 = RerankerFactory.create_reranker(settings=settings)
    assert r1 is not None
    assert r1 is r2

    disabled_settings = Settings(
        SECRET_KEY="x" * 32,
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        RERANKER_ENABLED=False,
    )
    assert RerankerFactory.create_reranker(settings=disabled_settings) is None
    RerankerFactory.clear_custom_rerankers()
