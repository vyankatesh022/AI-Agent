"""Twelve modular LangGraph nodes powering the self-correcting Agentic RAG workflow."""

import json
import logging
import re
import time
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.agent.agentic.models import (
    AnswerQualityResult,
    DocumentGradeResult,
    GroundingEvaluationResult,
    QueryAnalysis,
    RetrievalRouteDecision,
    SubqueryPlan,
)
from app.agent.agentic.prompts import (
    AGENTIC_ANSWER_PROMPT,
    ANSWER_EVALUATOR_PROMPT,
    DOCUMENT_GRADER_PROMPT,
    GROUNDING_EVALUATOR_PROMPT,
    QUERY_ANALYZER_PROMPT,
    QUERY_DECOMPOSER_PROMPT,
    QUERY_REWRITER_PROMPT,
    RETRIEVAL_REFINEMENT_PROMPT,
    RETRIEVAL_ROUTER_PROMPT,
)
from app.agent.agentic.state import AgenticRAGState
from app.config import get_settings
from app.llm.base import BaseLLMProvider
from app.rag.citations import Citation, CitationValidator, SourceReference
from app.rag.context import ContextBuilder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import RetrievalResult
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.reranker.factory import RerankerFactory

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")
_INSUFFICIENT_EVIDENCE_MSG = (
    "I could not find sufficient evidence in your uploaded documents to answer "
    "this question reliably."
)


def _estimate_tokens(text: str) -> int:
    """Lightweight provider-agnostic token estimate (~4 chars/token)."""
    return max(1, len(text) // 4) if text else 0


def _record_usage(state: AgenticRAGState, prompt_text: str, output_text: str) -> dict[str, int]:
    current = dict(
        state.get("token_usage")
        or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    )
    in_tok = _estimate_tokens(prompt_text)
    out_tok = _estimate_tokens(output_text)
    current["input_tokens"] = current.get("input_tokens", 0) + in_tok
    current["output_tokens"] = current.get("output_tokens", 0) + out_tok
    current["total_tokens"] = current["input_tokens"] + current["output_tokens"]
    return current


def _append_status(state: AgenticRAGState, label: str) -> list[str]:
    steps = list(state.get("status_steps") or [])
    if not steps or steps[-1] != label:
        steps.append(label)
    return steps


def _is_timed_out(state: AgenticRAGState) -> bool:
    start = state.get("start_time")
    timeout = state.get("timeout_seconds")
    if not start or not timeout:
        return False
    return (time.perf_counter() - float(start)) >= float(timeout)


def _extract_json(raw: str) -> dict[str, Any]:
    """Safely extract the first JSON object from an LLM response."""
    if not raw:
        return {}
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = _JSON_BLOCK_RE.search(text)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}


def _format_history(history: list[dict[str, Any]], max_turns: int = 6) -> str:
    """Format recent conversation history compactly for query rewriting/analysis."""
    if not history:
        return "None"
    recent = history[-max_turns:]
    lines = []
    for msg in recent:
        role = str(msg.get("role", "user")).upper()
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:300]}")
    return "\n".join(lines) if lines else "None"


def _source_map_from_state(state: AgenticRAGState) -> dict[str, SourceReference]:
    raw_map = state.get("source_map") or {}
    result: dict[str, SourceReference] = {}
    for sid, item in raw_map.items():
        if isinstance(item, SourceReference):
            result[sid] = item
        elif isinstance(item, dict):
            result[sid] = SourceReference(**item)
    return result


def _merge_documents(
    existing: list[RetrievalResult],
    new_items: list[RetrievalResult],
) -> list[RetrievalResult]:
    """Accumulate unique chunks across refinement rounds while preserving best scores."""
    merged: dict[str, RetrievalResult] = {}
    for item in list(existing) + list(new_items):
        key = item.chunk_id or f"{item.document_id}_{item.chunk_index}"
        if key not in merged:
            merged[key] = item
        else:
            prev = merged[key]
            best_combined = max(prev.combined_score, item.combined_score)
            best_rerank = (
                max(prev.rerank_score, item.rerank_score)
                if prev.rerank_score is not None and item.rerank_score is not None
                else (item.rerank_score if item.rerank_score is not None else prev.rerank_score)
            )
            prev.combined_score = best_combined
            prev.vector_score = max(prev.vector_score, item.vector_score)
            prev.keyword_score = max(prev.keyword_score, item.keyword_score)
            prev.rerank_score = best_rerank
    return list(merged.values())


# ---------------------------------------------------------------------------
# 1. Query Analyzer
# ---------------------------------------------------------------------------
async def query_analyzer_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Analyze intent, conversation context, complexity, ambiguity, and info needs."""
    original = (state.get("original_query") or "").strip()
    history = list(state.get("conversation_history") or [])
    steps = _append_status(state, "Analyzing question")

    if not original:
        analysis = QueryAnalysis(
            needs_retrieval=False,
            is_ambiguous=True,
            clarification_question="Could you please clarify what you would like to find in your documents?",
        )
        return {
            "query_analysis": analysis.model_dump(),
            "needs_clarification": True,
            "clarification_question": analysis.clarification_question,
            "execution_status": "clarification_needed",
            "status_steps": steps,
        }

    # Heuristic signals complement LLM analysis (never relied upon exclusively)
    lower = original.lower()
    has_prior_turns = len(history) >= 2
    follow_up_hint = has_prior_turns and bool(
        re.search(
            r"\b(it|that|this|those|them|both|same|also|what about|how about|compare|difference|differences|more|details)\b",
            lower,
        )
    )
    complex_hint = bool(
        re.search(r"\b(compare|versus|vs\.?|difference|differences|both|contrast|summarize all|across)\b", lower)
    )

    prompt = (
        f"Conversation history:\n{_format_history(history)}\n\n"
        f"Latest user question:\n{original}"
    )

    analysis: QueryAnalysis
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    try:
        raw = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=QUERY_ANALYZER_PROMPT,
        )
        usage = _record_usage(state, QUERY_ANALYZER_PROMPT + prompt, raw)
        parsed = _extract_json(raw)
        if parsed:
            analysis = QueryAnalysis(
                needs_retrieval=bool(parsed.get("needs_retrieval", True)),
                is_ambiguous=bool(parsed.get("is_ambiguous", False)),
                is_complex=bool(parsed.get("is_complex", complex_hint)),
                is_follow_up=bool(parsed.get("is_follow_up", follow_up_hint)),
                clarification_question=parsed.get("clarification_question"),
                reasoning_summary=str(parsed.get("reasoning_summary", "")),
                information_needs=[
                    str(x) for x in (parsed.get("information_needs") or []) if x
                ],
            )
        else:
            analysis = QueryAnalysis(
                needs_retrieval=True,
                is_ambiguous=False,
                is_complex=complex_hint,
                is_follow_up=follow_up_hint,
            )
    except Exception as exc:
        logger.warning("Query analyzer LLM failed, using safe default analysis: %s", exc)
        analysis = QueryAnalysis(
            needs_retrieval=True,
            is_ambiguous=False,
            is_complex=complex_hint,
            is_follow_up=follow_up_hint,
        )

    # Guard against falsely requesting clarification when conversation history resolves it
    if analysis.is_ambiguous and not analysis.clarification_question:
        analysis.clarification_question = (
            "Could you please clarify which topic, policy, or document detail you are asking about?"
        )

    return {
        "query_analysis": analysis.model_dump(),
        "needs_clarification": analysis.is_ambiguous,
        "clarification_question": analysis.clarification_question,
        "execution_status": "clarification_needed" if analysis.is_ambiguous else "analyzing",
        "status_steps": steps,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 2. Query Rewriter
# ---------------------------------------------------------------------------
async def query_rewriter_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Convert ambiguous or context-dependent follow-ups into standalone search queries."""
    original = (state.get("original_query") or "").strip()
    history = list(state.get("conversation_history") or [])
    analysis = state.get("query_analysis") or {}
    needs_rewrite = bool(analysis.get("is_follow_up") and history)

    if not needs_rewrite:
        return {
            "rewritten_query": original,
            "seen_queries": list(dict.fromkeys(list(state.get("seen_queries") or []) + [original])),
        }

    prompt = (
        f"Conversation history:\n{_format_history(history)}\n\n"
        f"Follow-up question:\n{original}\n\n"
        "Standalone retrieval query:"
    )
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    rewritten = original
    try:
        raw = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=QUERY_REWRITER_PROMPT,
        )
        usage = _record_usage(state, QUERY_REWRITER_PROMPT + prompt, raw)
        candidate = (raw or "").strip().splitlines()[0].strip(" \"'`")
        if candidate:
            rewritten = candidate
    except Exception as exc:
        logger.warning("Query rewriter failed, keeping original query: %s", exc)

    seen = list(dict.fromkeys(list(state.get("seen_queries") or []) + [original, rewritten]))
    return {
        "rewritten_query": rewritten,
        "seen_queries": seen,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 3. Query Decomposer
# ---------------------------------------------------------------------------
async def query_decomposer_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
    max_subqueries: int | None = None,
) -> dict[str, Any]:
    """Decompose complex or multi-part questions into independent retrieval subqueries."""
    settings = get_settings()
    limit = max(1, max_subqueries if max_subqueries is not None else settings.MAX_SUBQUERIES)
    query = (state.get("rewritten_query") or state.get("original_query") or "").strip()
    analysis = state.get("query_analysis") or {}

    if not analysis.get("is_complex"):
        return {"subqueries": []}

    sys_prompt = QUERY_DECOMPOSER_PROMPT.format(max_subqueries=limit)
    prompt = f"Complex question:\n{query}"
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    subqueries: list[str] = []

    try:
        raw = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=sys_prompt,
        )
        usage = _record_usage(state, sys_prompt + prompt, raw)
        parsed = _extract_json(raw)
        plan = SubqueryPlan(
            subqueries=[
                str(q).strip()
                for q in (parsed.get("subqueries") or [])
                if str(q).strip()
            ][:limit]
        )
        subqueries = plan.subqueries
    except Exception as exc:
        logger.warning("Query decomposition failed, continuing with single query: %s", exc)

    # Deduplicate and avoid trivial 1-item duplicate of original query
    unique_subs = list(dict.fromkeys(subqueries))
    if len(unique_subs) <= 1 and (not unique_subs or unique_subs[0].lower() == query.lower()):
        unique_subs = []

    return {
        "subqueries": unique_subs,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 4. Retrieval Router
# ---------------------------------------------------------------------------
async def retrieval_router_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Select the optimal retrieval strategy: vector, keyword, hybrid, or multi_query."""
    subqueries = list(state.get("subqueries") or [])
    if len(subqueries) >= 2:
        decision = RetrievalRouteDecision(
            strategy="multi_query",
            reason="Complex question decomposed into multiple subqueries.",
        )
        return {"selected_retrieval_strategy": decision.strategy}

    query = (state.get("rewritten_query") or state.get("original_query") or "").strip()
    prompt = f"Query:\n{query}"
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    strategy = "hybrid"

    try:
        raw = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=RETRIEVAL_ROUTER_PROMPT,
        )
        usage = _record_usage(state, RETRIEVAL_ROUTER_PROMPT + prompt, raw)
        parsed = _extract_json(raw)
        chosen = str(parsed.get("strategy", "hybrid")).strip().lower()
        if chosen in {"vector", "keyword", "hybrid", "multi_query"}:
            # Only allow multi_query if subqueries actually exist
            strategy = chosen if (chosen != "multi_query" or subqueries) else "hybrid"
    except Exception as exc:
        logger.warning("Retrieval router failed, defaulting to hybrid: %s", exc)

    return {
        "selected_retrieval_strategy": strategy,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 5. Retriever
# ---------------------------------------------------------------------------
async def retriever_node(
    state: AgenticRAGState,
    retriever: HybridRetriever,
    db: Session | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 retrieval with strict user isolation and ownership revalidation."""
    user_id_str = state.get("user_id")
    if not user_id_str:
        return {
            "retrieved_documents": [],
            "retrieved_candidate_count": 0,
            "error": "Missing authenticated user_id for retrieval.",
            "execution_status": "error",
        }

    steps = _append_status(state, "Searching documents")
    query = (state.get("rewritten_query") or state.get("original_query") or "").strip()
    subqueries = list(state.get("subqueries") or [])
    strategy = state.get("selected_retrieval_strategy") or "hybrid"
    fusion_strategy = state.get("fusion_strategy")
    iteration = int(state.get("retrieval_iteration") or 0) + 1
    existing_docs = list(state.get("retrieved_documents") or [])

    try:
        user_uuid = uuid.UUID(user_id_str)
        candidates, latency_ms = retriever.retrieve_candidates(
            user_id=user_uuid,
            query=query,
            strategy=strategy,
            subqueries=subqueries if subqueries else None,
            fusion_strategy=fusion_strategy,
            db=db,
            revalidate_ownership=True,
        )
    except Exception as exc:
        logger.error("Retriever node error for user %s: %s", user_id_str, exc)
        return {
            "retrieved_documents": existing_docs,
            "retrieved_candidate_count": len(existing_docs),
            "retrieval_iteration": iteration,
            "error": str(exc),
            "execution_status": "searching",
            "status_steps": steps,
        }

    combined_docs = _merge_documents(existing_docs, candidates) if existing_docs else candidates
    total_latency = float(state.get("retrieval_latency_ms") or 0.0) + latency_ms

    return {
        "retrieved_documents": combined_docs,
        "retrieved_candidate_count": len(combined_docs),
        "retrieval_iteration": iteration,
        "retrieval_latency_ms": round(total_latency, 2),
        "execution_status": "searching",
        "status_steps": steps,
    }


# ---------------------------------------------------------------------------
# 6. Reranker
# ---------------------------------------------------------------------------
async def reranker_node(
    state: AgenticRAGState,
    reranker: BaseReranker | None = None,
) -> dict[str, Any]:
    """Stage 2: rerank retrieved candidates off the event loop using configured reranker."""
    settings = get_settings()
    candidates = list(state.get("retrieved_documents") or [])
    top_k = int(state.get("top_k") or settings.RERANKER_TOP_K or settings.RAG_TOP_K)

    # Skip unnecessary reranking when Stage 1 returned zero candidates
    if not candidates:
        return {
            "reranked_documents": [],
            "reranked_candidate_count": 0,
            "relevance_scores": [],
        }

    steps = _append_status(state, "Reranking sources")
    rerank_enabled = state.get("rerank_enabled", settings.RERANKER_ENABLED)
    active_reranker = reranker
    if active_reranker is None and rerank_enabled:
        try:
            active_reranker = RerankerFactory.create_reranker(settings=settings)
        except Exception as exc:
            logger.warning("Reranker factory error, using Stage 1 ranking: %s", exc)
            active_reranker = None

    if not rerank_enabled or active_reranker is None:
        selected = candidates[:top_k]
        scores = [round(float(c.combined_score), 4) for c in selected]
        return {
            "reranked_documents": selected,
            "reranked_candidate_count": len(selected),
            "relevance_scores": scores,
            "execution_status": "reranking",
            "status_steps": steps,
        }

    query = (state.get("rewritten_query") or state.get("original_query") or "").strip()
    min_score = state.get("min_relevance_score")
    rerank_response = await active_reranker.arerank(
        query=query,
        candidates=candidates,
        top_k=top_k,
        min_score=min_score,
    )
    ranked_docs = rerank_response.to_retrieval_results()
    relevance_scores = [
        round(
            float(
                doc.rerank_score
                if doc.rerank_score is not None
                else doc.combined_score
            ),
            4,
        )
        for doc in ranked_docs
    ]
    total_rerank_ms = float(state.get("reranking_latency_ms") or 0.0) + rerank_response.latency_ms

    return {
        "reranked_documents": ranked_docs,
        "reranked_candidate_count": len(ranked_docs),
        "relevance_scores": relevance_scores,
        "reranking_latency_ms": round(total_rerank_ms, 2),
        "execution_status": "reranking",
        "status_steps": steps,
    }


# ---------------------------------------------------------------------------
# 7. Document Grader
# ---------------------------------------------------------------------------
async def document_grader_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Evaluate whether reranked chunks are relevant and sufficient for the question."""
    docs = list(state.get("reranked_documents") or [])
    query = (state.get("rewritten_query") or state.get("original_query") or "").strip()
    analysis = state.get("query_analysis") or {}
    info_needs = analysis.get("information_needs") or []

    if not docs:
        grade = DocumentGradeResult(
            relevant=False,
            sufficient=False,
            verdict="irrelevant",
            missing_information=["No relevant document chunks found."],
            confidence=1.0,
        )
        return {
            "document_grading": grade.model_dump(),
            "abstain": True,
        }

    # Assemble compact preview for grading (never exceed safe context budget)
    settings = get_settings()
    context_text, source_map = ContextBuilder.build_context_with_sources(
        items=docs,
        max_characters=settings.MAX_RAG_CONTEXT_CHARS,
    )
    preview_lines = [
        f"- chunk_id={d.chunk_id} | {d.filename} p.{d.page_number}: {d.content[:300]}"
        for d in docs
    ]
    prompt = (
        f"Question:\n{query}\n\n"
        f"Information needs: {info_needs}\n\n"
        f"Retrieved chunks:\n" + "\n".join(preview_lines)
    )
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    grade: DocumentGradeResult

    try:
        raw = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=DOCUMENT_GRADER_PROMPT,
        )
        usage = _record_usage(state, DOCUMENT_GRADER_PROMPT + prompt, raw)
        parsed = _extract_json(raw)
        if parsed:
            verdict_raw = str(parsed.get("verdict", "")).strip().lower()
            relevant = bool(parsed.get("relevant", verdict_raw in {"sufficient", "incomplete"}))
            sufficient = bool(parsed.get("sufficient", verdict_raw == "sufficient"))
            if verdict_raw not in {"sufficient", "incomplete", "irrelevant"}:
                verdict_raw = (
                    "sufficient" if sufficient else ("incomplete" if relevant else "irrelevant")
                )
            grade = DocumentGradeResult(
                relevant=relevant,
                sufficient=sufficient,
                verdict=verdict_raw,  # type: ignore[arg-type]
                missing_information=[
                    str(x) for x in (parsed.get("missing_information") or []) if x
                ],
                relevant_chunk_ids=[
                    str(x) for x in (parsed.get("relevant_chunk_ids") or []) if x
                ],
                confidence=float(parsed.get("confidence", 0.7)),
            )
        else:
            # Safe fallback: trust reranked candidates as usable
            grade = DocumentGradeResult(
                relevant=True,
                sufficient=True,
                verdict="sufficient",
                relevant_chunk_ids=[d.chunk_id for d in docs],
                confidence=0.6,
            )
    except Exception as exc:
        logger.warning("Document grader failed, proceeding with retrieved chunks: %s", exc)
        grade = DocumentGradeResult(
            relevant=True,
            sufficient=True,
            verdict="sufficient",
            relevant_chunk_ids=[d.chunk_id for d in docs],
            confidence=0.5,
        )

    # Filter out explicitly irrelevant chunks when grader identifies a relevant subset
    if grade.relevant and grade.relevant_chunk_ids:
        allowed_ids = set(grade.relevant_chunk_ids)
        filtered = [d for d in docs if d.chunk_id in allowed_ids]
        if filtered:
            docs = filtered
            context_text, source_map = ContextBuilder.build_context_with_sources(
                items=docs,
                max_characters=settings.MAX_RAG_CONTEXT_CHARS,
            )

    return {
        "reranked_documents": docs,
        "context_text": context_text,
        "source_map": {k: v.to_dict() | {"content": v.content} for k, v in source_map.items()},
        "document_grading": grade.model_dump(),
        "abstain": not grade.relevant,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 8. Retrieval Refinement
# ---------------------------------------------------------------------------
async def retrieval_refinement_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Reformulate the query using grading/evaluation feedback for another search pass."""
    steps = _append_status(state, "Refining search")
    original = (state.get("original_query") or "").strip()
    current_query = (state.get("rewritten_query") or original).strip()
    seen_queries = list(state.get("seen_queries") or [])
    grading = state.get("document_grading") or {}
    answer_eval = state.get("answer_evaluation") or {}
    missing = list(grading.get("missing_information") or []) + list(
        answer_eval.get("missing_aspects") or []
    )
    feedback = state.get("refinement_feedback") or grading.get("verdict") or ""

    prompt = (
        f"Original question: {original}\n"
        f"Previous queries tried: {seen_queries}\n"
        f"Missing information: {missing}\n"
        f"Feedback: {feedback}\n\n"
        "Refined standalone search query:"
    )
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    refined = current_query

    try:
        raw = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=RETRIEVAL_REFINEMENT_PROMPT,
        )
        usage = _record_usage(state, RETRIEVAL_REFINEMENT_PROMPT + prompt, raw)
        candidate = (raw or "").strip().splitlines()[0].strip(" \"'`")
        if candidate and candidate.lower() not in {q.lower() for q in seen_queries}:
            refined = candidate
        elif missing:
            refined = f"{original} {' '.join(missing[:2])}".strip()
    except Exception as exc:
        logger.warning("Retrieval refinement failed, broadening query: %s", exc)
        if missing:
            refined = f"{original} {' '.join(missing[:2])}".strip()

    seen_queries = list(dict.fromkeys(seen_queries + [refined]))
    # Broaden to hybrid search on refinement to maximize recall
    return {
        "rewritten_query": refined,
        "selected_retrieval_strategy": "hybrid",
        "subqueries": [],
        "seen_queries": seen_queries,
        "execution_status": "refining",
        "status_steps": steps,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 9. Answer Generator
# ---------------------------------------------------------------------------
async def answer_generator_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Generate a grounded, cited response strictly from authorized document context."""
    steps = _append_status(state, "Generating response")
    context_text = state.get("context_text") or ""
    question = (state.get("original_query") or state.get("rewritten_query") or "").strip()
    retry_count = int(state.get("answer_retry_count") or 0)
    feedback = state.get("refinement_feedback") or ""

    if not context_text.strip():
        return {
            "draft_answer": _INSUFFICIENT_EVIDENCE_MSG,
            "abstain": True,
            "execution_status": "generating",
            "status_steps": steps,
        }

    system_prompt = AGENTIC_ANSWER_PROMPT.format(context=context_text)
    user_content = question
    if feedback and retry_count > 0:
        user_content = (
            f"{question}\n\n"
            f"IMPORTANT REVISION FEEDBACK (address strictly):\n{feedback}"
        )

    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    try:
        draft = await llm_provider.generate_response(
            messages=[{"role": "user", "content": user_content}],
            system_prompt=system_prompt,
        )
        usage = _record_usage(state, system_prompt + user_content, draft)
    except Exception as exc:
        logger.error("Answer generation failed: %s", exc)
        return {
            "draft_answer": _INSUFFICIENT_EVIDENCE_MSG,
            "abstain": True,
            "error": str(exc),
            "execution_status": "generating",
            "status_steps": steps,
            "token_usage": usage,
        }

    return {
        "draft_answer": (draft or "").strip() or _INSUFFICIENT_EVIDENCE_MSG,
        "answer_retry_count": retry_count + 1,
        "abstain": False,
        "execution_status": "generating",
        "status_steps": steps,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 10. Grounding Evaluator
# ---------------------------------------------------------------------------
async def grounding_evaluator_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Verify citation existence, claim support, and factual grounding against sources."""
    steps = _append_status(state, "Verifying answer")
    draft = (state.get("draft_answer") or "").strip()
    source_map = _source_map_from_state(state)
    context_text = state.get("context_text") or ""
    min_grounding = float(state.get("min_grounding_score", 0.5))

    # Deterministic citation + claim overlap verification first
    val = CitationValidator.verify_claim_grounding(text=draft, source_map=source_map)
    det_score = float(val.grounding_score if val.grounding_score is not None else 0.0)
    unsupported_claims_det = [
        cr["claim"] for cr in (val.claim_results or []) if not cr.get("supported")
    ]

    # Ask LLM grounding judge when deterministic check finds sources and non-empty draft
    llm_eval: dict[str, Any] = {}
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if source_map and draft and not state.get("abstain"):
        prompt = (
            f"SOURCE DOCUMENTS:\n{context_text[:5000]}\n\n"
            f"DRAFT ANSWER:\n{val.cleaned_text}"
        )
        try:
            raw = await llm_provider.generate_response(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=GROUNDING_EVALUATOR_PROMPT,
            )
            usage = _record_usage(state, GROUNDING_EVALUATOR_PROMPT + prompt, raw)
            llm_eval = _extract_json(raw)
        except Exception as exc:
            logger.warning("LLM grounding judge failed, relying on deterministic check: %s", exc)

    if llm_eval:
        llm_score = float(llm_eval.get("grounding_score", det_score))
        combined_score = round(0.5 * det_score + 0.5 * llm_score, 4)
        llm_grounded = bool(llm_eval.get("is_grounded", llm_score >= min_grounding))
        unsupported = list(
            dict.fromkeys(
                [str(c) for c in (llm_eval.get("unsupported_claims") or []) if c]
                + unsupported_claims_det
            )
        )
        feedback = str(llm_eval.get("feedback", "")).strip()
        is_grounded = (
            llm_grounded
            and len(val.invalid_citations) == 0
            and combined_score >= min_grounding
        )
    else:
        combined_score = det_score
        unsupported = unsupported_claims_det
        feedback = ""
        is_grounded = len(val.invalid_citations) == 0 and combined_score >= min_grounding

    if val.invalid_citations:
        feedback = (
            f"Remove fabricated citation tag(s): {val.invalid_citations}. "
            + feedback
        ).strip()
    if val.unsupported_citations:
        feedback = (
            f"Citations {val.unsupported_citations} did not strongly support the cited claims. "
            + feedback
        ).strip()

    status: str
    if is_grounded:
        status = "grounded"
    elif combined_score >= min_grounding * 0.6:
        status = "partially_grounded"
    else:
        status = "ungrounded"

    evaluation = GroundingEvaluationResult(
        is_grounded=is_grounded,
        status=status,  # type: ignore[arg-type]
        grounding_score=combined_score,
        unsupported_claims=unsupported,
        invalid_citations=val.invalid_citations,
        unsupported_citations=list(val.unsupported_citations or []),
        feedback=feedback,
    )

    verified_sources = [s.to_dict() for s in val.verified_sources]
    citation_dicts = [
        Citation(
            document_id=s.document_id,
            filename=s.filename,
            page_number=s.page_number,
            chunk_index=s.chunk_index,
            snippet=s.snippet,
            source_id=s.source_id,
            chunk_id=s.chunk_id,
            relevance_score=s.relevance_score,
            rerank_score=s.rerank_score,
        ).to_dict()
        for s in val.verified_sources
    ]

    return {
        "draft_answer": val.cleaned_text or draft,
        "grounding_evaluation": evaluation.model_dump(),
        "sources": verified_sources,
        "citations": citation_dicts,
        "refinement_feedback": feedback,
        "execution_status": "verifying",
        "status_steps": steps,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 11. Answer Evaluator
# ---------------------------------------------------------------------------
async def answer_evaluator_node(
    state: AgenticRAGState,
    llm_provider: BaseLLMProvider,
) -> dict[str, Any]:
    """Evaluate whether the grounded answer completely addresses the original question."""
    question = (state.get("original_query") or "").strip()
    answer = (state.get("draft_answer") or "").strip()
    prompt = f"Original question:\n{question}\n\nCandidate answer:\n{answer}"
    usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    try:
        raw = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=ANSWER_EVALUATOR_PROMPT,
        )
        usage = _record_usage(state, ANSWER_EVALUATOR_PROMPT + prompt, raw)
        parsed = _extract_json(raw)
        if parsed:
            quality = AnswerQualityResult(
                answers_question=bool(parsed.get("answers_question", True)),
                completeness_score=float(parsed.get("completeness_score", 1.0)),
                missing_aspects=[
                    str(x) for x in (parsed.get("missing_aspects") or []) if x
                ],
                feedback=str(parsed.get("feedback", "")),
            )
        else:
            quality = AnswerQualityResult(answers_question=True, completeness_score=0.8)
    except Exception as exc:
        logger.warning("Answer evaluator failed, accepting grounded answer: %s", exc)
        quality = AnswerQualityResult(answers_question=True, completeness_score=0.8)

    return {
        "answer_evaluation": quality.model_dump(),
        "refinement_feedback": quality.feedback or state.get("refinement_feedback", ""),
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 12. Final Response
# ---------------------------------------------------------------------------
async def final_response_node(state: AgenticRAGState) -> dict[str, Any]:
    """Assemble final verified answer, citations, or explicit abstention/clarification."""
    start_time = float(state.get("start_time") or time.perf_counter())
    duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    steps = list(state.get("status_steps") or [])

    if state.get("needs_clarification"):
        question = (
            state.get("clarification_question")
            or "Could you please clarify what you would like to know from your documents?"
        )
        return {
            "final_response": question,
            "citations": [],
            "sources": [],
            "execution_status": "clarification_needed",
            "execution_duration_ms": duration_ms,
            "status_steps": steps,
        }

    grounding = state.get("grounding_evaluation") or {}
    draft = (state.get("draft_answer") or "").strip()
    is_abstain = bool(state.get("abstain")) or not draft

    if is_abstain:
        return {
            "final_response": _INSUFFICIENT_EVIDENCE_MSG,
            "citations": [],
            "sources": [],
            "execution_status": "abstained",
            "execution_duration_ms": duration_ms,
            "status_steps": steps,
            "grounding_evaluation": {
                **grounding,
                "status": "abstained",
                "is_grounded": True,
            },
        }

    if grounding and not grounding.get("is_grounded") and grounding.get("status") == "ungrounded":
        return {
            "final_response": _INSUFFICIENT_EVIDENCE_MSG,
            "citations": [],
            "sources": [],
            "execution_status": "abstained",
            "execution_duration_ms": duration_ms,
            "status_steps": steps,
            "grounding_evaluation": {
                **grounding,
                "status": "abstained",
            },
        }

    return {
        "final_response": draft,
        "citations": list(state.get("citations") or []),
        "sources": list(state.get("sources") or []),
        "execution_status": "completed",
        "execution_duration_ms": duration_ms,
        "status_steps": steps,
    }
