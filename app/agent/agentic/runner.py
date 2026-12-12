"""Runner orchestrating the bounded Agentic RAG workflow with timeouts and memory."""

import asyncio
import logging
import time
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.agent.agentic.graph import build_agentic_rag_graph
from app.agent.agentic.models import AgenticRAGResult
from app.agent.agentic.state import AgenticRAGState
from app.config import get_settings
from app.llm.base import BaseLLMProvider
from app.memory.service import ConversationMemoryService
from app.rag.citations import Citation, SourceReference
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker.base import BaseReranker

logger = logging.getLogger(__name__)


class AgenticRAGRunner:
    """Executes the self-correcting Agentic RAG graph with strict resource bounds."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        reranker: BaseReranker | None = None,
        max_retrieval_iterations: int | None = None,
        max_answer_retries: int | None = None,
        max_subqueries: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.settings = get_settings()
        self.retriever = retriever or HybridRetriever(reranker=reranker)
        self.reranker = reranker
        self.max_retrieval_iterations = (
            max_retrieval_iterations
            if max_retrieval_iterations is not None
            else self.settings.MAX_RETRIEVAL_ITERATIONS
        )
        self.max_answer_retries = (
            max_answer_retries
            if max_answer_retries is not None
            else self.settings.MAX_ANSWER_RETRIES
        )
        self.max_subqueries = (
            max_subqueries
            if max_subqueries is not None
            else self.settings.MAX_SUBQUERIES
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else self.settings.RAG_EXECUTION_TIMEOUT_SECONDS
        )

    def _load_history(
        self,
        db: Session | None,
        user_id: uuid.UUID,
        conversation_id: str | None,
        provided_history: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if provided_history is not None:
            return list(provided_history)
        if not db or not conversation_id:
            return []
        try:
            conv_uuid = uuid.UUID(str(conversation_id))
            ctx = ConversationMemoryService().load_context(
                db=db, user_id=user_id, conversation_id=conv_uuid
            )
            return ctx.to_message_dicts()
        except Exception as exc:
            logger.warning("Could not load conversation history for Agentic RAG: %s", exc)
            return []

    async def run(
        self,
        user_id: uuid.UUID,
        query: str,
        llm_provider: BaseLLMProvider,
        top_k: int | None = None,
        db: Session | None = None,
        conversation_id: str | None = None,
        conversation_history: list[dict[str, Any]] | None = None,
        rerank: bool | None = None,
        fusion_strategy: str | None = None,
        min_relevance_score: float | None = None,
    ) -> AgenticRAGResult:
        """Run the bounded Agentic RAG workflow for an authenticated user."""
        start = time.perf_counter()
        history = self._load_history(db, user_id, conversation_id, conversation_history)

        initial_state: AgenticRAGState = {
            "user_id": str(user_id),
            "conversation_id": str(conversation_id or ""),
            "conversation_history": history,
            "original_query": (query or "").strip(),
            "rewritten_query": (query or "").strip(),
            "subqueries": [],
            "query_analysis": {},
            "selected_retrieval_strategy": "hybrid",
            "fusion_strategy": (fusion_strategy or self.settings.RETRIEVAL_FUSION_STRATEGY).strip().lower(),
            "rerank_enabled": self.settings.RERANKER_ENABLED if rerank is None else rerank,
            "top_k": top_k or self.settings.RERANKER_TOP_K or self.settings.RAG_TOP_K,
            "min_relevance_score": (
                min_relevance_score
                if min_relevance_score is not None
                else self.settings.RERANKER_MIN_RELEVANCE_SCORE
            ),
            "retrieved_documents": [],
            "reranked_documents": [],
            "retrieved_candidate_count": 0,
            "reranked_candidate_count": 0,
            "relevance_scores": [],
            "document_grading": {},
            "retrieval_iteration": 0,
            "max_retrieval_iterations": self.max_retrieval_iterations,
            "refinement_feedback": "",
            "seen_queries": [],
            "context_text": "",
            "source_map": {},
            "draft_answer": "",
            "answer_retry_count": 0,
            "max_answer_retries": self.max_answer_retries,
            "grounding_evaluation": {},
            "answer_evaluation": {},
            "citations": [],
            "sources": [],
            "final_response": "",
            "needs_clarification": False,
            "clarification_question": None,
            "abstain": False,
            "execution_status": "starting",
            "status_steps": [],
            "error": None,
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "retrieval_latency_ms": 0.0,
            "reranking_latency_ms": 0.0,
            "execution_duration_ms": 0.0,
            "start_time": start,
            "timeout_seconds": self.timeout_seconds,
            "min_grounding_score": self.settings.MIN_GROUNDING_SCORE,
        }

        graph = build_agentic_rag_graph(
            llm_provider=llm_provider,
            retriever=self.retriever,
            db=db,
            reranker=self.reranker,
            max_subqueries=self.max_subqueries,
        )

        # Bound recursion limit proportionally to configured retries/iterations
        recursion_limit = max(
            25,
            (self.max_retrieval_iterations + self.max_answer_retries) * 10 + 10,
        )

        try:
            final_state = await asyncio.wait_for(
                graph.ainvoke(
                    initial_state,
                    config={"recursion_limit": recursion_limit},
                ),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "Agentic RAG workflow timed out after %.1fs for user %s",
                self.timeout_seconds,
                user_id,
            )
            return AgenticRAGResult(
                response=(
                    "The document analysis timed out before completing verification. "
                    "Please try a narrower question or try again."
                ),
                execution_status="timeout",
                grounding_status="abstained",
                execution_duration_ms=duration_ms,
                error=f"Exceeded timeout of {self.timeout_seconds}s",
                status_steps=["Analyzing question", "Searching documents"],
            )

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        grounding = final_state.get("grounding_evaluation") or {}

        source_objs = [
            SourceReference(
                source_id=s.get("source_id", ""),
                document_id=s.get("document_id", ""),
                filename=s.get("filename", "unknown.pdf"),
                page_number=int(s.get("page_number", 1)),
                chunk_id=s.get("chunk_id", ""),
                snippet=s.get("snippet", ""),
                chunk_index=int(s.get("chunk_index", 0)),
                relevance_score=s.get("relevance_score"),
                rerank_score=s.get("rerank_score"),
            )
            for s in (final_state.get("sources") or [])
        ]
        citation_objs = [
            Citation(
                document_id=c.get("document_id", ""),
                filename=c.get("filename", "unknown.pdf"),
                page_number=int(c.get("page_number", 1)),
                chunk_index=int(c.get("chunk_index", 0)),
                snippet=c.get("snippet", ""),
                source_id=c.get("source_id", ""),
                chunk_id=c.get("chunk_id", ""),
                relevance_score=c.get("relevance_score"),
                rerank_score=c.get("rerank_score"),
            )
            for c in (final_state.get("citations") or [])
        ]

        return AgenticRAGResult(
            response=final_state.get("final_response")
            or "I could not find sufficient evidence in your uploaded documents to answer this question reliably.",
            sources=source_objs,
            citations=citation_objs,
            retrieval_strategy=final_state.get("selected_retrieval_strategy", "hybrid"),
            retrieved_candidate_count=int(final_state.get("retrieved_candidate_count") or 0),
            reranked_candidate_count=int(final_state.get("reranked_candidate_count") or 0),
            retrieval_iterations=int(final_state.get("retrieval_iteration") or 0),
            answer_retries=max(0, int(final_state.get("answer_retry_count") or 0) - 1),
            grounding_status=str(grounding.get("status", final_state.get("execution_status", "abstained"))),
            grounding_score=float(grounding.get("grounding_score") or 0.0),
            relevance_scores=list(final_state.get("relevance_scores") or []),
            retrieval_latency_ms=float(final_state.get("retrieval_latency_ms") or 0.0),
            reranking_latency_ms=float(final_state.get("reranking_latency_ms") or 0.0),
            execution_duration_ms=duration_ms,
            execution_status=str(final_state.get("execution_status", "completed")),
            status_steps=list(final_state.get("status_steps") or []),
            token_usage=dict(final_state.get("token_usage") or {}),
            rewritten_query=str(final_state.get("rewritten_query") or query),
            subqueries=list(final_state.get("subqueries") or []),
            error=final_state.get("error"),
        )
