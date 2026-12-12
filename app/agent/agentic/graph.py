"""Compiled 12-node LangGraph workflow for self-correcting Agentic RAG."""

from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.orm import Session

from app.agent.agentic.nodes import (
    _is_timed_out,
    answer_evaluator_node,
    answer_generator_node,
    document_grader_node,
    final_response_node,
    grounding_evaluator_node,
    query_analyzer_node,
    query_decomposer_node,
    query_rewriter_node,
    reranker_node,
    retrieval_refinement_node,
    retrieval_router_node,
    retriever_node,
)
from app.agent.agentic.state import AgenticRAGState
from app.llm.base import BaseLLMProvider
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker.base import BaseReranker


def route_after_analysis(state: AgenticRAGState) -> str:
    """Clarify ambiguous questions; otherwise rewrite or proceed directly."""
    if state.get("needs_clarification"):
        return "final_response"
    return "query_rewriter"


def route_after_rewrite(state: AgenticRAGState) -> str:
    """Decompose complex questions; otherwise route retrieval directly."""
    analysis = state.get("query_analysis") or {}
    if analysis.get("is_complex"):
        return "query_decomposer"
    return "retrieval_router"


def route_after_grading(state: AgenticRAGState) -> str:
    """Proceed to generation when sufficient; refine retrieval when incomplete/irrelevant."""
    grading = state.get("document_grading") or {}
    verdict = str(grading.get("verdict", "irrelevant")).lower()
    if verdict == "sufficient" or grading.get("sufficient"):
        return "answer_generator"

    iteration = int(state.get("retrieval_iteration") or 0)
    max_iters = int(state.get("max_retrieval_iterations") or 3)
    if iteration < max_iters and not _is_timed_out(state):
        return "retrieval_refinement"

    # If partially relevant chunks exist after exhausting retries, answer cautiously
    if verdict == "incomplete" and state.get("reranked_documents"):
        return "answer_generator"
    return "final_response"


def route_after_grounding(state: AgenticRAGState) -> str:
    """Accept grounded answers; retry generation or refine retrieval on unsupported claims."""
    grounding = state.get("grounding_evaluation") or {}
    if grounding.get("is_grounded"):
        return "answer_evaluator"

    if _is_timed_out(state):
        return "final_response"

    retries = int(state.get("answer_retry_count") or 0)
    max_retries = int(state.get("max_answer_retries") or 2)
    # `answer_retry_count` starts at 1 after the first generation
    if retries <= max_retries and state.get("context_text"):
        return "answer_generator"

    iteration = int(state.get("retrieval_iteration") or 0)
    max_iters = int(state.get("max_retrieval_iterations") or 3)
    if iteration < max_iters:
        return "retrieval_refinement"

    return "final_response"


def route_after_answer_eval(state: AgenticRAGState) -> str:
    """Accept complete answers; otherwise run one more bounded refinement if allowed."""
    quality = state.get("answer_evaluation") or {}
    if quality.get("answers_question", True):
        return "final_response"

    iteration = int(state.get("retrieval_iteration") or 0)
    max_iters = int(state.get("max_retrieval_iterations") or 3)
    if iteration < max_iters and not _is_timed_out(state):
        return "retrieval_refinement"

    return "final_response"


def build_agentic_rag_graph(
    llm_provider: BaseLLMProvider,
    retriever: HybridRetriever,
    db: Session | None = None,
    reranker: BaseReranker | None = None,
    max_subqueries: int | None = None,
) -> CompiledStateGraph:
    """Build and compile the 12-node self-correcting Agentic RAG StateGraph."""
    workflow = StateGraph(AgenticRAGState)

    workflow.add_node(
        "query_analyzer",
        partial(query_analyzer_node, llm_provider=llm_provider),
    )
    workflow.add_node(
        "query_rewriter",
        partial(query_rewriter_node, llm_provider=llm_provider),
    )
    workflow.add_node(
        "query_decomposer",
        partial(
            query_decomposer_node,
            llm_provider=llm_provider,
            max_subqueries=max_subqueries,
        ),
    )
    workflow.add_node(
        "retrieval_router",
        partial(retrieval_router_node, llm_provider=llm_provider),
    )
    workflow.add_node(
        "retriever",
        partial(retriever_node, retriever=retriever, db=db),
    )
    workflow.add_node(
        "reranker",
        partial(reranker_node, reranker=reranker),
    )
    workflow.add_node(
        "document_grader",
        partial(document_grader_node, llm_provider=llm_provider),
    )
    workflow.add_node(
        "retrieval_refinement",
        partial(retrieval_refinement_node, llm_provider=llm_provider),
    )
    workflow.add_node(
        "answer_generator",
        partial(answer_generator_node, llm_provider=llm_provider),
    )
    workflow.add_node(
        "grounding_evaluator",
        partial(grounding_evaluator_node, llm_provider=llm_provider),
    )
    workflow.add_node(
        "answer_evaluator",
        partial(answer_evaluator_node, llm_provider=llm_provider),
    )
    workflow.add_node("final_response", final_response_node)

    # Directed and conditional edges
    workflow.add_edge(START, "query_analyzer")
    workflow.add_conditional_edges(
        "query_analyzer",
        route_after_analysis,
        {
            "final_response": "final_response",
            "query_rewriter": "query_rewriter",
        },
    )
    workflow.add_conditional_edges(
        "query_rewriter",
        route_after_rewrite,
        {
            "query_decomposer": "query_decomposer",
            "retrieval_router": "retrieval_router",
        },
    )
    workflow.add_edge("query_decomposer", "retrieval_router")
    workflow.add_edge("retrieval_router", "retriever")
    workflow.add_edge("retriever", "reranker")
    workflow.add_edge("reranker", "document_grader")
    workflow.add_conditional_edges(
        "document_grader",
        route_after_grading,
        {
            "answer_generator": "answer_generator",
            "retrieval_refinement": "retrieval_refinement",
            "final_response": "final_response",
        },
    )
    workflow.add_edge("retrieval_refinement", "retriever")
    workflow.add_edge("answer_generator", "grounding_evaluator")
    workflow.add_conditional_edges(
        "grounding_evaluator",
        route_after_grounding,
        {
            "answer_evaluator": "answer_evaluator",
            "answer_generator": "answer_generator",
            "retrieval_refinement": "retrieval_refinement",
            "final_response": "final_response",
        },
    )
    workflow.add_conditional_edges(
        "answer_evaluator",
        route_after_answer_eval,
        {
            "final_response": "final_response",
            "retrieval_refinement": "retrieval_refinement",
        },
    )
    workflow.add_edge("final_response", END)

    return workflow.compile()
