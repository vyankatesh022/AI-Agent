"""Typed Pydantic decision models and result structures for Agentic RAG."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.rag.citations import Citation, SourceReference

RetrievalStrategy = Literal["vector", "keyword", "hybrid", "multi_query"]
GroundingStatus = Literal[
    "grounded",
    "partially_grounded",
    "ungrounded",
    "abstained",
    "clarification_needed",
]


class QueryAnalysis(BaseModel):
    """Structured output produced by the Query Analyzer node."""

    needs_retrieval: bool = True
    is_ambiguous: bool = False
    is_complex: bool = False
    is_follow_up: bool = False
    clarification_question: str | None = None
    reasoning_summary: str = ""
    information_needs: list[str] = Field(default_factory=list)


class SubqueryPlan(BaseModel):
    """Structured output produced by the Query Decomposer node."""

    subqueries: list[str] = Field(default_factory=list)


class RetrievalRouteDecision(BaseModel):
    """Structured output produced by the Retrieval Router node."""

    strategy: RetrievalStrategy = "hybrid"
    reason: str = ""


class DocumentGradeResult(BaseModel):
    """Structured output produced by the Document Grader node."""

    relevant: bool = False
    sufficient: bool = False
    missing_information: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    verdict: Literal["sufficient", "incomplete", "irrelevant"] = "irrelevant"


class GroundingEvaluationResult(BaseModel):
    """Structured output produced by the Grounding Evaluator node."""

    is_grounded: bool = False
    status: GroundingStatus = "ungrounded"
    grounding_score: float = 0.0
    unsupported_claims: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    unsupported_citations: list[str] = Field(default_factory=list)
    feedback: str = ""


class AnswerQualityResult(BaseModel):
    """Structured output produced by the Answer Evaluator node."""

    answers_question: bool = True
    completeness_score: float = 1.0
    missing_aspects: list[str] = Field(default_factory=list)
    feedback: str = ""


@dataclass
class AgenticRAGResult:
    """Final output returned by AgenticRAGRunner to routers and agent nodes."""

    response: str
    sources: list[SourceReference] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    retrieval_strategy: str = "hybrid"
    retrieved_candidate_count: int = 0
    reranked_candidate_count: int = 0
    retrieval_iterations: int = 0
    answer_retries: int = 0
    grounding_status: str = "abstained"
    grounding_score: float = 0.0
    relevance_scores: list[float] = field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    reranking_latency_ms: float = 0.0
    execution_duration_ms: float = 0.0
    execution_status: str = "completed"
    status_steps: list[str] = field(default_factory=list)
    token_usage: dict[str, int] = field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    )
    rewritten_query: str = ""
    subqueries: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def retrieved_count(self) -> int:
        return self.reranked_candidate_count or self.retrieved_candidate_count

    @property
    def retrieval_mode(self) -> str:
        return f"agentic_{self.retrieval_strategy}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["retrieved_count"] = self.retrieved_count
        data["retrieval_mode"] = self.retrieval_mode
        return data
