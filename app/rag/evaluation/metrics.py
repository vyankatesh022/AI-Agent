"""Quantitative evaluation metrics for retrieval relevance, citations, and grounding."""

import logging
import math
import re
from typing import Any

from app.rag.citations import SourceReference
from app.retrieval.models import RetrievalResult

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to",
    "of", "for", "with", "by", "as", "and", "or", "but", "that", "this",
    "it", "from", "about", "what", "does", "do", "how", "which", "when",
    "where", "who", "be", "can", "will", "for", "your", "our", "their",
}


def _tokens(text: str) -> set[str]:
    return {
        tok for tok in _TOKEN_RE.findall((text or "").lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


class RetrievalMetrics:
    """Metrics assessing candidate retrieval quality."""

    @staticmethod
    def _matches_expected(
        retrieved_filename: str,
        retrieved_page: int,
        expected_sources: list[dict[str, Any]],
    ) -> bool:
        fn_clean = retrieved_filename.strip().lower()
        for exp in expected_sources:
            exp_fn = exp.get("filename", "").strip().lower()
            exp_page = int(exp.get("page", 1))
            if fn_clean == exp_fn and (exp_page == 0 or exp_page == retrieved_page):
                return True
        return False

    @classmethod
    def recall_at_k(
        cls,
        retrieved: list[RetrievalResult],
        expected_sources: list[dict[str, Any]],
        k: int = 4,
    ) -> float:
        """Proportion of expected sources found in top-k retrieved candidates."""
        if not expected_sources:
            return 1.0 if not retrieved else 1.0

        top_k_candidates = retrieved[:k]
        hits = 0
        for exp in expected_sources:
            exp_fn = exp.get("filename", "").strip().lower()
            exp_page = int(exp.get("page", 1))
            found = any(
                r.filename.strip().lower() == exp_fn
                and (exp_page == 0 or r.page_number == exp_page)
                for r in top_k_candidates
            )
            if found:
                hits += 1

        return hits / len(expected_sources)

    @classmethod
    def precision_at_k(
        cls,
        retrieved: list[RetrievalResult],
        expected_sources: list[dict[str, Any]],
        k: int = 4,
    ) -> float:
        """Proportion of top-k candidates that correspond to expected sources."""
        top_k_candidates = retrieved[:k]
        if not top_k_candidates:
            return 1.0 if not expected_sources else 0.0

        if not expected_sources:
            return 1.0 if not top_k_candidates else 0.0

        relevant_count = sum(
            1
            for r in top_k_candidates
            if cls._matches_expected(r.filename, r.page_number, expected_sources)
        )
        return relevant_count / len(top_k_candidates)

    @classmethod
    def hit_rate_at_k(
        cls,
        retrieved: list[RetrievalResult],
        expected_sources: list[dict[str, Any]],
        k: int = 4,
    ) -> float:
        """1.0 if at least one expected source is retrieved (or both empty), else 0.0."""
        if not expected_sources:
            return 1.0 if not retrieved else 1.0

        top_k_candidates = retrieved[:k]
        has_hit = any(
            cls._matches_expected(r.filename, r.page_number, expected_sources)
            for r in top_k_candidates
        )
        return 1.0 if has_hit else 0.0

    @classmethod
    def mrr_at_k(
        cls,
        retrieved: list[RetrievalResult],
        expected_sources: list[dict[str, Any]],
        k: int = 4,
    ) -> float:
        """Mean Reciprocal Rank (1 / first relevant rank position), or 0.0 if absent."""
        if not expected_sources:
            return 1.0 if not retrieved else 0.0

        for rank, cand in enumerate(retrieved[:k], start=1):
            if cls._matches_expected(cand.filename, cand.page_number, expected_sources):
                return 1.0 / rank
        return 0.0

    @classmethod
    def ndcg_at_k(
        cls,
        retrieved: list[RetrievalResult],
        expected_sources: list[dict[str, Any]],
        k: int = 4,
    ) -> float:
        """Normalized Discounted Cumulative Gain with binary relevance over top-k."""
        if not expected_sources:
            return 1.0 if not retrieved else 0.0

        top_k = retrieved[:k]
        dcg = 0.0
        for rank, cand in enumerate(top_k, start=1):
            rel = (
                1.0
                if cls._matches_expected(
                    cand.filename, cand.page_number, expected_sources
                )
                else 0.0
            )
            if rel > 0:
                dcg += rel / math.log2(rank + 1)

        ideal_hits = min(k, len(expected_sources))
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        return dcg / idcg if idcg > 0 else 0.0

    @classmethod
    def context_relevance(
        cls,
        query: str,
        retrieved: list[RetrievalResult],
        k: int = 4,
    ) -> float:
        """Average lexical overlap of retrieved chunks against query content terms."""
        top_k = retrieved[:k]
        if not top_k:
            return 0.0
        q_toks = _tokens(query)
        if not q_toks:
            return 0.0
        overlaps = [
            len(q_toks & _tokens(r.content)) / len(q_toks) for r in top_k
        ]
        return sum(overlaps) / len(overlaps)

    @classmethod
    def context_precision(
        cls,
        retrieved: list[RetrievalResult],
        expected_sources: list[dict[str, Any]],
        k: int = 4,
    ) -> float:
        """Average precision@r across all relevant ranks within top-k."""
        if not expected_sources:
            return 1.0 if not retrieved else 0.0
        top_k = retrieved[:k]
        if not top_k:
            return 0.0
        relevant_seen = 0
        precisions: list[float] = []
        for rank, cand in enumerate(top_k, start=1):
            if cls._matches_expected(cand.filename, cand.page_number, expected_sources):
                relevant_seen += 1
                precisions.append(relevant_seen / rank)
        return sum(precisions) / len(precisions) if precisions else 0.0


class CitationMetrics:
    """Metrics evaluating citation correctness and adherence."""

    @staticmethod
    def citation_validity(
        valid_citations_count: int,
        invalid_citations_count: int,
    ) -> float:
        """Ratio of verified citations to total citations produced."""
        total = valid_citations_count + invalid_citations_count
        if total == 0:
            return 1.0
        return valid_citations_count / total

    @staticmethod
    def citation_relevance(
        cited_sources: list[SourceReference],
        expected_sources: list[dict[str, Any]],
    ) -> float:
        """Ratio of cited sources that match expected benchmark sources."""
        if not expected_sources:
            return 1.0 if not cited_sources else 0.0

        if not cited_sources:
            return 0.0

        hits = 0
        for cs in cited_sources:
            fn = cs.filename.strip().lower()
            if any(
                exp.get("filename", "").strip().lower() == fn
                and (exp.get("page", 0) == 0 or exp.get("page", 0) == cs.page_number)
                for exp in expected_sources
            ):
                hits += 1

        return hits / len(cited_sources)

    @staticmethod
    def citation_accuracy(
        valid_citations_count: int,
        invalid_citations_count: int,
        unsupported_citations_count: int = 0,
    ) -> float:
        """Ratio of valid AND claim-supporting citations to total citations produced."""
        total = valid_citations_count + invalid_citations_count
        if total == 0:
            return 1.0
        accurate = max(0, valid_citations_count - unsupported_citations_count)
        return accurate / total


class GroundingMetrics:
    """Deterministic factual coverage evaluator."""

    @staticmethod
    def fact_coverage(
        answer_text: str,
        expected_facts: list[str],
    ) -> float:
        """Measure what percentage of benchmark facts appear in the generated response."""
        if not expected_facts:
            return 1.0

        if not answer_text or not answer_text.strip():
            return 0.0

        ans_lower = answer_text.lower()
        matched_facts = sum(1 for fact in expected_facts if fact.lower() in ans_lower)
        return matched_facts / len(expected_facts)

    @staticmethod
    def answer_correctness(
        answer_text: str,
        expected_facts: list[str],
    ) -> float:
        """Combine fact coverage with token precision against expected facts."""
        if not expected_facts:
            return 1.0
        if not answer_text or not answer_text.strip():
            return 0.0
        coverage = GroundingMetrics.fact_coverage(answer_text, expected_facts)
        fact_tokens = _tokens(" ".join(expected_facts))
        ans_tokens = _tokens(answer_text)
        if not fact_tokens or not ans_tokens:
            return coverage
        recall = len(fact_tokens & ans_tokens) / len(fact_tokens)
        return round(0.6 * coverage + 0.4 * recall, 4)

    @staticmethod
    def faithfulness(
        answer_text: str,
        context_chunks: list[RetrievalResult],
    ) -> float:
        """Deterministic claim-level faithfulness ratio against retrieved chunks."""
        if not answer_text or not answer_text.strip():
            return 0.0
        lower = answer_text.lower()
        if any(
            p in lower
            for p in ("could not find", "insufficient evidence", "do not have enough")
        ):
            return 1.0
        if not context_chunks:
            return 0.0

        source_toks = _tokens(" ".join(c.content for c in context_chunks))
        if not source_toks:
            return 0.0
        clean = re.sub(r"\[S\d+\]", "", answer_text)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", clean)
            if s.strip()
        ]
        supported = 0
        total = 0
        for sentence in sentences:
            s_toks = _tokens(sentence)
            if len(s_toks) < 2:
                continue
            total += 1
            if len(s_toks & source_toks) / len(s_toks) >= 0.3:
                supported += 1
        return supported / total if total else 0.0
