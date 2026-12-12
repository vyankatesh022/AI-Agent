"""Unit tests for extended RAG evaluation metrics."""

from app.rag.evaluation.metrics import (
    CitationMetrics,
    GroundingMetrics,
    RetrievalMetrics,
)
from app.retrieval.models import RetrievalResult


def _doc(filename: str, content: str, page: int = 1) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=f"{filename}-{page}",
        document_id="d1",
        user_id="u1",
        content=content,
        page_number=page,
        chunk_index=0,
        filename=filename,
    )


def test_mrr_ndcg_and_context_precision() -> None:
    expected = [{"filename": "policy.pdf", "page": 1}]
    retrieved = [
        _doc("other.pdf", "Unrelated text"),
        _doc("policy.pdf", "Refunds within 30 days"),
    ]
    assert RetrievalMetrics.mrr_at_k(retrieved, expected, k=4) == 0.5
    assert RetrievalMetrics.context_precision(retrieved, expected, k=4) == 0.5
    assert 0.6 < RetrievalMetrics.ndcg_at_k(retrieved, expected, k=4) < 0.7


def test_context_relevance_faithfulness_and_citation_accuracy() -> None:
    docs = [_doc("policy.pdf", "Inactive accounts are retained for 90 days before purge.")]
    rel = RetrievalMetrics.context_relevance("inactive accounts retained", docs, k=4)
    assert rel == 1.0

    faith = GroundingMetrics.faithfulness(
        "Inactive accounts are retained for 90 days. [S1]", docs
    )
    assert faith == 1.0

    corr = GroundingMetrics.answer_correctness(
        "The retention period is 90 days.", ["retention period", "90 days"]
    )
    assert corr >= 0.9

    acc = CitationMetrics.citation_accuracy(
        valid_citations_count=2, invalid_citations_count=1, unsupported_citations_count=1
    )
    assert abs(acc - (1 / 3)) < 1e-6
