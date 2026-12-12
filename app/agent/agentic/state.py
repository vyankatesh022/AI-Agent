"""Typed state definition for the bounded Agentic RAG LangGraph workflow."""

from typing import Any, TypedDict

from app.retrieval.models import RetrievalResult


class AgenticRAGState(TypedDict, total=False):
    """State passed across all 12 Agentic RAG LangGraph nodes.

    PRIVACY GUARANTEE:
    Never store API keys, bearer tokens, passwords, or unauthorized user data here.
    """

    # Caller & tenant context
    user_id: str
    conversation_id: str
    conversation_history: list[dict[str, Any]]

    # Query formulation
    original_query: str
    rewritten_query: str
    subqueries: list[str]
    query_analysis: dict[str, Any]

    # Routing & retrieval
    selected_retrieval_strategy: str
    fusion_strategy: str
    rerank_enabled: bool
    top_k: int
    min_relevance_score: float | None
    retrieved_documents: list[RetrievalResult]
    reranked_documents: list[RetrievalResult]
    retrieved_candidate_count: int
    reranked_candidate_count: int
    relevance_scores: list[float]

    # Grading & self-correction
    document_grading: dict[str, Any]
    retrieval_iteration: int
    max_retrieval_iterations: int
    refinement_feedback: str
    seen_queries: list[str]

    # Generation & verification
    context_text: str
    source_map: dict[str, Any]
    draft_answer: str
    answer_retry_count: int
    max_answer_retries: int
    grounding_evaluation: dict[str, Any]
    answer_evaluation: dict[str, Any]

    # Final output & provenance
    citations: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    final_response: str
    needs_clarification: bool
    clarification_question: str | None
    abstain: bool

    # Runtime telemetry & limits
    execution_status: str
    status_steps: list[str]
    error: str | None
    token_usage: dict[str, int]
    retrieval_latency_ms: float
    reranking_latency_ms: float
    execution_duration_ms: float
    start_time: float
    timeout_seconds: float
    min_grounding_score: float
