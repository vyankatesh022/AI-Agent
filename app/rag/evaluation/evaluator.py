"""Evaluation runner benchmarking retrieval, reranking, and Agentic RAG configurations."""

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.agent.agentic.runner import AgenticRAGRunner
from app.database import get_db
from app.documents.embeddings import MockEmbeddingProvider
from app.documents.service import DocumentService
from app.llm.base import BaseLLMProvider, LLMResponse
from app.models import User
from app.rag.citations import CitationValidator
from app.rag.context import ContextBuilder
from app.rag.evaluation.dataset import (
    DEFAULT_EVALUATION_CASES,
    EVALUATION_DOCUMENTS,
    EvaluationCase,
)
from app.rag.evaluation.metrics import (
    CitationMetrics,
    GroundingMetrics,
    RetrievalMetrics,
)
from app.rag.pipeline import RAGPipeline
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker.mock import MockReranker
from tests.conftest import make_test_pdf

logger = logging.getLogger(__name__)

COMPARISON_CONFIGS: list[dict[str, Any]] = [
    {"name": "vector_only", "strategy": "vector", "fusion": "weighted", "rerank": False, "agentic": False},
    {"name": "keyword_only", "strategy": "keyword", "fusion": "weighted", "rerank": False, "agentic": False},
    {"name": "hybrid_weighted", "strategy": "hybrid", "fusion": "weighted", "rerank": False, "agentic": False},
    {"name": "hybrid_rrf", "strategy": "hybrid", "fusion": "rrf", "rerank": False, "agentic": False},
    {"name": "hybrid_rrf_rerank", "strategy": "hybrid", "fusion": "rrf", "rerank": True, "agentic": False},
    {"name": "agentic_rag", "strategy": "hybrid", "fusion": "rrf", "rerank": True, "agentic": True},
]


class DeterministicEvaluationLLM(BaseLLMProvider):
    """Deterministic LLM for reproducible offline evaluation without external APIs."""

    @property
    def provider_name(self) -> str:
        return "eval-mock"

    @property
    def model_name(self) -> str:
        return "deterministic-eval-v2"

    async def generate_response(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        sys_text = (system_prompt or "").lower()
        user_query = messages[-1]["content"] if messages else ""
        q = user_query.lower()

        if "query analyzer" in sys_text:
            is_complex = "compare" in q or "difference" in q
            return json.dumps(
                {
                    "needs_retrieval": True,
                    "is_ambiguous": False,
                    "is_complex": is_complex,
                    "is_follow_up": False,
                    "clarification_question": None,
                    "information_needs": [user_query[:80]],
                }
            )
        if "query decomposer" in sys_text:
            return json.dumps(
                {
                    "subqueries": [
                        "refund deadline policy",
                        "inactive account retention period",
                    ]
                }
            )
        if "retrieval router" in sys_text:
            return json.dumps({"strategy": "hybrid", "reason": "balanced"})
        if "document relevance grader" in sys_text:
            has_chunks = "chunk_id=" in user_query
            relevant = has_chunks and "quantum" not in q
            return json.dumps(
                {
                    "relevant": relevant,
                    "sufficient": relevant,
                    "verdict": "sufficient" if relevant else "irrelevant",
                    "missing_information": [] if relevant else ["relevant policy details"],
                    "relevant_chunk_ids": [],
                    "confidence": 0.9 if relevant else 0.1,
                }
            )
        if "factual grounding evaluator" in sys_text:
            return json.dumps(
                {
                    "is_grounded": True,
                    "status": "grounded",
                    "grounding_score": 0.95,
                    "unsupported_claims": [],
                    "feedback": "",
                }
            )
        if "answer quality evaluator" in sys_text:
            return json.dumps(
                {
                    "answers_question": True,
                    "completeness_score": 0.95,
                    "missing_aspects": [],
                    "feedback": "",
                }
            )
        if "retrieval refinement" in sys_text:
            return "corporate policy retention refund"

        if "compare" in q and ("refund" in q or "retention" in q):
            return (
                "Customers are entitled to a full refund within 30 days of purchase, "
                "while the retention period for inactive accounts is 90 days before records are purged. [S1]"
            )
        if "design" in q or "objective" in q or "goal" in q or "antigravity" in q:
            return (
                "The Antigravity backend is designed for high scalability, "
                "strict tenant isolation, and zero container overhead. [S1]"
            )
        if "retention" in q or "inactive" in q or "purged" in q:
            return (
                "The retention period for inactive accounts is 90 days, "
                "after which records are purged. [S1]"
            )
        if "refund" in q:
            return "Customers are entitled to a full refund within 30 days of purchase. [S1]"

        return "I could not find information regarding this in your uploaded documents."

    async def generate_with_tools(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="", tool_calls=[])


@dataclass
class EvaluationReport:
    """Benchmark evaluation summary with regression pass/fail status and extended metrics."""

    total_cases: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    hit_rate: float
    citation_validity: float
    grounding_score: float
    passed: bool
    failure_reasons: list[str]
    case_results: list[dict[str, Any]]
    config_name: str = "hybrid_rrf_rerank"
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    context_relevance: float = 0.0
    context_precision: float = 0.0
    answer_correctness: float = 0.0
    faithfulness: float = 0.0
    citation_accuracy: float = 0.0
    avg_retrieval_latency_ms: float = 0.0
    avg_reranking_latency_ms: float = 0.0
    total_token_usage: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComparisonReport:
    """Comparative evaluation across all retrieval, reranking, and Agentic RAG configs."""

    configs: list[EvaluationReport] = field(default_factory=list)
    dataset_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_size": self.dataset_size,
            "configs": [cfg.to_dict() for cfg in self.configs],
        }


class RAGEvaluator:
    """Automated benchmark evaluator assessing retrieval, reranking, grounding, and latency."""

    def __init__(
        self,
        min_hit_rate: float = 0.75,
        min_citation_validity: float = 0.90,
        min_grounding_score: float = 0.65,
        k: int = 4,
    ) -> None:
        self.min_hit_rate = min_hit_rate
        self.min_citation_validity = min_citation_validity
        self.min_grounding_score = min_grounding_score
        self.k = k

    def _setup_evaluation_documents(
        self,
        db: Session,
        eval_user_id: uuid.UUID,
        embedder: MockEmbeddingProvider,
    ) -> list[uuid.UUID]:
        service = DocumentService(embedding_provider=embedder)
        created_doc_ids: list[uuid.UUID] = []
        for doc_spec in EVALUATION_DOCUMENTS:
            pdf_bytes = make_test_pdf(doc_spec["text"])
            doc = service.process_and_store_document(
                db=db,
                user_id=eval_user_id,
                file_bytes=pdf_bytes,
                original_filename=doc_spec["filename"],
                content_type="application/pdf",
            )
            created_doc_ids.append(doc.id)
        return created_doc_ids

    def _cleanup_evaluation_documents(
        self,
        db: Session,
        eval_user_id: uuid.UUID,
        doc_ids: list[uuid.UUID],
        embedder: MockEmbeddingProvider,
    ) -> None:
        service = DocumentService(embedding_provider=embedder)
        for doc_id in doc_ids:
            try:
                service.delete_user_document(db, eval_user_id, doc_id)
            except Exception as exc:
                logger.warning("Error cleaning up eval document %s: %s", doc_id, exc)

    async def _evaluate_single_config(
        self,
        session: Session,
        eval_user_id: uuid.UUID,
        embedder: MockEmbeddingProvider,
        eval_cases: list[EvaluationCase],
        config: dict[str, Any],
    ) -> EvaluationReport:
        reranker = MockReranker() if config["rerank"] else None
        retriever = HybridRetriever(
            embedding_provider=embedder,
            db_session=session,
            reranker=reranker,
            fusion_strategy=config["fusion"],
            rerank_enabled=config["rerank"],
        )
        llm = DeterministicEvaluationLLM()
        pipeline = RAGPipeline(retriever=retriever)
        agentic_runner = AgenticRAGRunner(
            retriever=retriever,
            reranker=reranker,
            max_retrieval_iterations=2,
            max_answer_retries=1,
        )

        case_results: list[dict[str, Any]] = []
        recalls, precisions, hit_rates, mrrs, ndcgs = [], [], [], [], []
        ctx_rels, ctx_precs, validities, accuracies = [], [], [], []
        groundings, correctnesses, faiths = [], [], []
        ret_latencies, rerank_latencies = [], []
        total_tokens = 0

        for case in eval_cases:
            batch = retriever.retrieve_with_details(
                user_id=eval_user_id,
                query=case.question,
                top_k=self.k,
                strategy=config["strategy"],
                fusion_strategy=config["fusion"],
                rerank=config["rerank"],
                db=session,
            )
            candidates = batch.results
            ret_latencies.append(batch.retrieval_latency_ms)
            rerank_latencies.append(batch.reranking_latency_ms)

            r_k = RetrievalMetrics.recall_at_k(candidates, case.expected_sources, self.k)
            p_k = RetrievalMetrics.precision_at_k(candidates, case.expected_sources, self.k)
            h_k = RetrievalMetrics.hit_rate_at_k(candidates, case.expected_sources, self.k)
            mrr = RetrievalMetrics.mrr_at_k(candidates, case.expected_sources, self.k)
            ndcg = RetrievalMetrics.ndcg_at_k(candidates, case.expected_sources, self.k)
            c_rel = RetrievalMetrics.context_relevance(case.question, candidates, self.k)
            c_prec = RetrievalMetrics.context_precision(candidates, case.expected_sources, self.k)

            recalls.append(r_k)
            precisions.append(p_k)
            hit_rates.append(h_k)
            mrrs.append(mrr)
            ndcgs.append(ndcg)
            ctx_rels.append(c_rel)
            ctx_precs.append(c_prec)

            gen_start = time.perf_counter()
            if config["agentic"]:
                ag_res = await agentic_runner.run(
                    user_id=eval_user_id,
                    query=case.question,
                    llm_provider=llm,
                    top_k=self.k,
                    db=session,
                    rerank=config["rerank"],
                    fusion_strategy=config["fusion"],
                )
                response_text = ag_res.response
                total_tokens += int(ag_res.token_usage.get("total_tokens", 0))
            else:
                rag_res = await pipeline.run(
                    user_id=eval_user_id,
                    query=case.question,
                    llm_provider=llm,
                    top_k=self.k,
                    db=session,
                )
                response_text = rag_res.response
                total_tokens += max(1, (len(case.question) + len(response_text)) // 4)
            _ = gen_start

            g_score = GroundingMetrics.fact_coverage(response_text, case.expected_facts)
            a_corr = GroundingMetrics.answer_correctness(response_text, case.expected_facts)
            faith = GroundingMetrics.faithfulness(response_text, candidates)
            groundings.append(g_score)
            correctnesses.append(a_corr)
            faiths.append(faith)

            _, source_map = ContextBuilder.build_context_with_sources(candidates)
            val_res = CitationValidator.verify_claim_grounding(
                text=response_text,
                source_map=source_map,
            )
            c_validity = CitationMetrics.citation_validity(
                len(val_res.valid_citations),
                len(val_res.invalid_citations),
            )
            c_accuracy = CitationMetrics.citation_accuracy(
                len(val_res.valid_citations),
                len(val_res.invalid_citations),
                len(val_res.unsupported_citations or []),
            )
            validities.append(c_validity)
            accuracies.append(c_accuracy)

            case_results.append(
                {
                    "case_id": case.case_id,
                    "question": case.question,
                    "recall": round(r_k, 4),
                    "precision": round(p_k, 4),
                    "hit_rate": round(h_k, 4),
                    "mrr": round(mrr, 4),
                    "ndcg": round(ndcg, 4),
                    "grounding": round(g_score, 4),
                    "answer_correctness": round(a_corr, 4),
                    "faithfulness": round(faith, 4),
                    "citation_validity": round(c_validity, 4),
                    "citation_accuracy": round(c_accuracy, 4),
                    "retrieved_count": len(candidates),
                    "retrieval_latency_ms": batch.retrieval_latency_ms,
                    "reranking_latency_ms": batch.reranking_latency_ms,
                    "response": response_text,
                }
            )

        def _mean(vals: list[float]) -> float:
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        mean_hit_rate = _mean(hit_rates)
        mean_validity = _mean(validities)
        mean_grounding = _mean(groundings)

        failures: list[str] = []
        if mean_hit_rate < self.min_hit_rate:
            failures.append(
                f"Hit rate ({mean_hit_rate:.2f}) below threshold ({self.min_hit_rate:.2f})"
            )
        if mean_validity < self.min_citation_validity:
            failures.append(
                f"Citation validity ({mean_validity:.2f}) below threshold ({self.min_citation_validity:.2f})"
            )
        if mean_grounding < self.min_grounding_score:
            failures.append(
                f"Grounding score ({mean_grounding:.2f}) below threshold ({self.min_grounding_score:.2f})"
            )

        return EvaluationReport(
            config_name=config["name"],
            total_cases=len(eval_cases),
            mean_recall_at_k=_mean(recalls),
            mean_precision_at_k=_mean(precisions),
            hit_rate=mean_hit_rate,
            citation_validity=mean_validity,
            grounding_score=mean_grounding,
            passed=len(failures) == 0,
            failure_reasons=failures,
            case_results=case_results,
            mrr=_mean(mrrs),
            ndcg_at_k=_mean(ndcgs),
            context_relevance=_mean(ctx_rels),
            context_precision=_mean(ctx_precs),
            answer_correctness=_mean(correctnesses),
            faithfulness=_mean(faiths),
            citation_accuracy=_mean(accuracies),
            avg_retrieval_latency_ms=round(_mean(ret_latencies), 2),
            avg_reranking_latency_ms=round(_mean(rerank_latencies), 2),
            total_token_usage=total_tokens,
        )

    async def evaluate(
        self,
        cases: list[EvaluationCase] | None = None,
        db: Session | None = None,
        config: dict[str, Any] | None = None,
    ) -> EvaluationReport:
        """Execute evaluation for a single configuration (default: hybrid_rrf_rerank)."""
        eval_cases = cases or DEFAULT_EVALUATION_CASES
        selected_config = config or COMPARISON_CONFIGS[4]
        session = db
        cleanup_session = False
        if session is None:
            session = next(get_db())
            cleanup_session = True

        eval_user_id = uuid.uuid4()
        embedder = MockEmbeddingProvider(dimension=64)
        doc_ids: list[uuid.UUID] = []
        try:
            eval_user = User(
                id=eval_user_id,
                email=f"eval_{eval_user_id.hex[:8]}@evaluation.local",
                password_hash="eval_dummy_hash_12345678",
            )
            session.add(eval_user)
            session.commit()
            doc_ids = self._setup_evaluation_documents(session, eval_user_id, embedder)
            return await self._evaluate_single_config(
                session, eval_user_id, embedder, eval_cases, selected_config
            )
        finally:
            self._cleanup_evaluation_documents(session, eval_user_id, doc_ids, embedder)
            try:
                user_row = session.query(User).filter(User.id == eval_user_id).first()
                if user_row:
                    session.delete(user_row)
                    session.commit()
            except Exception as exc:
                logger.warning("Error deleting eval user: %s", exc)
            if cleanup_session:
                session.close()

    async def evaluate_comparison(
        self,
        cases: list[EvaluationCase] | None = None,
        db: Session | None = None,
        configs: list[dict[str, Any]] | None = None,
    ) -> ComparisonReport:
        """Run all 6 retrieval/reranking/Agentic RAG configurations on identical fixtures."""
        eval_cases = cases or DEFAULT_EVALUATION_CASES
        eval_configs = configs or COMPARISON_CONFIGS
        session = db
        cleanup_session = False
        if session is None:
            session = next(get_db())
            cleanup_session = True

        eval_user_id = uuid.uuid4()
        embedder = MockEmbeddingProvider(dimension=64)
        doc_ids: list[uuid.UUID] = []
        reports: list[EvaluationReport] = []
        try:
            eval_user = User(
                id=eval_user_id,
                email=f"evalcmp_{eval_user_id.hex[:8]}@evaluation.local",
                password_hash="eval_dummy_hash_12345678",
            )
            session.add(eval_user)
            session.commit()
            doc_ids = self._setup_evaluation_documents(session, eval_user_id, embedder)
            for cfg in eval_configs:
                report = await self._evaluate_single_config(
                    session, eval_user_id, embedder, eval_cases, cfg
                )
                reports.append(report)
            return ComparisonReport(configs=reports, dataset_size=len(eval_cases))
        finally:
            self._cleanup_evaluation_documents(session, eval_user_id, doc_ids, embedder)
            try:
                user_row = session.query(User).filter(User.id == eval_user_id).first()
                if user_row:
                    session.delete(user_row)
                    session.commit()
            except Exception as exc:
                logger.warning("Error deleting eval user: %s", exc)
            if cleanup_session:
                session.close()
