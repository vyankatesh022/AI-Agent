"""Typed state definition for the LangGraph agent execution."""

from typing import Any, TypedDict


class AgentState(TypedDict):
    """Execution state schema passed across nodes in the agent graph.

    STRICT PRIVACY GUARANTEE:
    - Never store API keys, bearer tokens, or user passwords in this state.
    - Only tracks operational parameters, message context, and runtime diagnostics.
    """

    messages: list[dict[str, Any]]
    user_id: str
    conversation_id: str
    intent: str
    selected_provider: str
    selected_model: str
    tool_name: str | None
    tool_operation: str | None
    tool_result: dict[str, Any] | None
    error: str | None
    retry_count: int
    final_response: str | None
    citations: list[dict[str, Any]] | None
    sources: list[dict[str, Any]] | None
    image: str | None
    # Optional Agentic RAG runtime options & metadata (backward compatible)
    agentic_rag: bool | None
    retrieval_strategy: str | None
    retrieved_candidate_count: int | None
    reranked_candidate_count: int | None
    retrieval_iterations: int | None
    grounding_status: str | None
    relevance_scores: list[float] | None
    execution_duration_ms: float | None
    execution_status: str | None
    status_steps: list[str] | None
