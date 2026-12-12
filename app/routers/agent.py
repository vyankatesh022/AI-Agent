"""Agent router exposing the LangGraph multi-model conversational endpoint."""

import logging
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.agent.graph import build_agent_graph
from app.agent.state import AgentState
from app.config import Settings, get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.llm.base import BaseLLMProvider
from app.llm.factory import LLMFactory
from app.models import Conversation, Message, User
from app.observability import get_current_telemetry, log_security_event
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    ModelsResponse,
    ProviderModels,
)
from app.security import ImageValidator, PromptGuard, RateLimitChecker
from app.tools.base import ToolRegistry
from app.tools.safe_database import SafeDatabaseTool

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agent", tags=["Agent"])

_DEFAULT_TITLE_NAMES = {"new chat", "new conversation", "untitled chat"}
_MAX_TITLE_LENGTH = 60
_TITLE_SYSTEM_PROMPT = (
    "Generate a short, single-line title (3 to 6 words, max 50 characters) "
    "summarizing this conversation. Return ONLY the title text with no quotes, "
    "no markdown, no prefix, and no trailing punctuation."
)


def _is_default_title(title: str | None) -> bool:
    """Return True if a conversation title is still a placeholder default."""
    if not title:
        return True
    normalized = title.strip().lower()
    return normalized in _DEFAULT_TITLE_NAMES or bool(
        re.fullmatch(r"chat \d+", normalized)
    )


def _sanitize_title(raw_title: str, max_length: int = _MAX_TITLE_LENGTH) -> str:
    """Normalize a candidate title to a clean, single-line summary string."""
    lines = [line.strip() for line in (raw_title or "").splitlines() if line.strip()]
    if not lines:
        return ""
    title = lines[0]
    title = re.sub(r"^(?:title\s*:\s*|[#*>\-\s]+)", "", title, flags=re.IGNORECASE)
    title = re.sub(r"\s+", " ", title).strip()
    title = title.strip(" \"'`*_").rstrip(".,;:!?").strip(" \"'`*_")
    if len(title) > max_length:
        truncated = title[: max_length - 1].rsplit(" ", 1)[0].strip()
        title = f"{truncated or title[: max_length - 1]}…"
    return title


def _fallback_title(user_message: str, assistant_response: str, has_image: bool) -> str:
    """Build a deterministic one-line title when LLM title generation is unavailable."""
    source = user_message.strip() if user_message.strip() else assistant_response.strip()
    if not source and has_image:
        return "Image Analysis"
    cleaned = _sanitize_title(source, max_length=50)
    return cleaned or "New Chat"


async def _generate_conversation_title(
    llm_provider: BaseLLMProvider,
    user_message: str,
    assistant_response: str,
    has_image: bool,
) -> str:
    """Generate a concise one-line summary title for a newly started conversation."""
    user_snippet = (
        user_message.strip()[:300]
        if user_message.strip()
        else ("User attached an image." if has_image else "")
    )
    assistant_snippet = (assistant_response or "").strip()[:300]
    prompt = (
        f"User message: {user_snippet}\n"
        f"Assistant reply: {assistant_snippet}\n\n"
        "Short one-line title:"
    )
    try:
        raw_title = await llm_provider.generate_response(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=_TITLE_SYSTEM_PROMPT,
        )
        sanitized = _sanitize_title(raw_title)
        if sanitized:
            return sanitized
    except Exception as exc:
        logger.warning("Failed to generate conversation title via LLM: %s", exc)
    return _fallback_title(user_message, assistant_response, has_image)


@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="List available LLM providers and models",
)
async def list_models(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelsResponse:
    """Return backend-approved LLM providers and models."""
    default_model = (
        settings.GEMINI_MODEL
        if settings.LLM_PROVIDER == "gemini"
        else settings.OPENAI_MODEL
    )
    return ModelsResponse(
        default_provider=settings.LLM_PROVIDER,
        default_model=default_model,
        providers={
            "gemini": ProviderModels(
                name="Google Gemini",
                models=sorted(LLMFactory.ALLOWED_MODELS.get("gemini", set())),
                vision_models=sorted(
                    LLMFactory.VISION_MODELS.intersection(
                        LLMFactory.ALLOWED_MODELS.get("gemini", set())
                    )
                ),
            ),
            "openai": ProviderModels(
                name="OpenAI",
                models=sorted(LLMFactory.ALLOWED_MODELS.get("openai", set())),
                vision_models=sorted(
                    LLMFactory.VISION_MODELS.intersection(
                        LLMFactory.ALLOWED_MODELS.get("openai", set())
                    )
                ),
            ),
        },
    )


@router.post(
    "/chat",
    response_model=AgentChatResponse,
    summary="Send a message to the LangGraph AI Agent",
    dependencies=[
        Depends(RateLimitChecker("agent", "RATE_LIMIT_AGENT_PER_MINUTE", "user"))
    ],
)
async def chat(
    payload: AgentChatRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AgentChatResponse:
    """Execute user query through the LangGraph agent with strict tenant isolation."""
    # 0. Enforce max message length
    raw_message = payload.message.strip()
    if len(raw_message) > settings.MAX_MESSAGE_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Message exceeds maximum allowed length of {settings.MAX_MESSAGE_LENGTH} characters.",
        )

    # 1. Verify conversation exists and belongs exclusively to the caller (IDOR defense)
    conversation = (
        db.query(Conversation)
        .filter(Conversation.id == payload.conversation_id)
        .first()
    )
    if not conversation or conversation.user_id != current_user.id:
        if conversation and conversation.user_id != current_user.id:
            log_security_event(
                event_type="UNAUTHORIZED_ACCESS_ATTEMPT",
                severity="WARNING",
                details={
                    "resource": "conversation",
                    "target_conversation_id": str(payload.conversation_id),
                },
                user_id=str(current_user.id),
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )

    # 2. Validate optional request-level provider and model against allowlists
    target_provider = (payload.provider or settings.LLM_PROVIDER).strip().lower()
    if not LLMFactory.is_provider_supported(target_provider):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported provider '{payload.provider}'. "
                f"Allowed: {sorted(LLMFactory.SUPPORTED_PROVIDERS)}"
            ),
        )

    if payload.model:
        allowed_models = LLMFactory.ALLOWED_MODELS.get(target_provider, set())
        if payload.model not in allowed_models:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Unsupported model '{payload.model}' for provider "
                    f"'{target_provider}'. Allowed: {sorted(allowed_models)}"
                ),
            )

    # 3. Validate optional image attachment & verify model vision compatibility
    validated_img = None
    if payload.image:
        validated_img = ImageValidator.validate(payload.image)
        effective_model = payload.model or (
            settings.GEMINI_MODEL
            if target_provider == "gemini"
            else settings.OPENAI_MODEL
        )
        if not LLMFactory.supports_vision(target_provider, effective_model):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"The selected model '{effective_model}' does not support image input. "
                    "Please choose a vision-capable model (e.g. gpt-4o, gemini-2.0-flash) or remove the image."
                ),
            )

    # 4. Check for prompt injection or system prompt disclosure attempts
    prompt_text = raw_message if raw_message else "Describe this image."
    is_injection, reason = PromptGuard.detect_injection(prompt_text)
    is_disclosure = PromptGuard.is_disclosure_attempt(prompt_text)
    if is_injection or is_disclosure:
        violation_reason = reason or "System prompt disclosure attempt"
        log_security_event(
            event_type="PROMPT_INJECTION_DETECTED",
            severity="WARNING",
            details={
                "snippet": prompt_text[:100],
                "reason": violation_reason,
            },
            user_id=str(current_user.id),
        )
        # Persist conversation turn with safe refusal
        persisted_user_content = (
            f"{prompt_text} [Image Attached]" if validated_img else prompt_text
        )
        user_msg = Message(
            conversation_id=conversation.id,
            role="user",
            content=persisted_user_content,
        )
        assistant_msg = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=PromptGuard.REFUSAL_MESSAGE,
        )
        db.add_all([user_msg, assistant_msg])
        db.commit()

        return AgentChatResponse(
            conversation_id=conversation.id,
            message=PromptGuard.REFUSAL_MESSAGE,
            role="assistant",
            intent="general_chat",
            provider=target_provider,
            model=payload.model or target_provider,
            citations=None,
            sources=None,
        )

    # 5. Persist user's message before invoking agent (never persist raw image bytes in DB)
    persisted_user_content = (
        f"{raw_message} [Image Attached]"
        if (validated_img and raw_message)
        else ("[Attached Image]" if validated_img else raw_message)
    )
    user_msg = Message(
        conversation_id=conversation.id,
        role="user",
        content=persisted_user_content,
    )
    db.add(user_msg)
    db.commit()

    # 6. Resolve LLM provider through abstraction factory
    try:
        llm_provider = LLMFactory.create_provider(
            provider_name=target_provider,
            model_name=payload.model,
            settings=settings,
        )
    except ValueError as exc:
        logger.error("LLM Provider initialization error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Language model provider is not properly configured.",
        ) from exc

    # 7. Initialize tool registry with authorized tools
    tool_registry = ToolRegistry()
    tool_registry.register(SafeDatabaseTool())

    # 8. Build and invoke LangGraph state graph with recursion limit
    graph = build_agent_graph(
        llm_provider=llm_provider,
        tool_registry=tool_registry,
        db=db,
        max_retries=settings.LLM_MAX_RETRIES,
    )

    initial_state: AgentState = {
        "messages": [{"role": "user", "content": prompt_text}],
        "user_id": str(current_user.id),
        "conversation_id": str(conversation.id),
        "intent": "unknown",
        "selected_provider": llm_provider.provider_name,
        "selected_model": llm_provider.model_name,
        "tool_name": None,
        "tool_operation": None,
        "tool_result": None,
        "error": None,
        "retry_count": 0,
        "final_response": None,
        "citations": None,
        "sources": None,
        "image": validated_img.data_url if validated_img else None,
        "agentic_rag": payload.agentic_rag,
        "retrieval_strategy": None,
        "retrieved_candidate_count": None,
        "reranked_candidate_count": None,
        "retrieval_iterations": None,
        "grounding_status": None,
        "relevance_scores": None,
        "execution_duration_ms": None,
        "execution_status": None,
        "status_steps": None,
    }

    try:
        result = await graph.ainvoke(
            initial_state,
            config={"recursion_limit": settings.MAX_AGENT_GRAPH_ITERATIONS},
        )
    except Exception as exc:
        logger.error("LangGraph agent execution error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Agent workflow encountered an error processing the request.",
        ) from exc

    final_text = (
        result.get("final_response")
        or "I was unable to complete the request. Please try again."
    )

    # 8. Persist assistant response
    assistant_msg = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=final_text,
    )
    db.add(assistant_msg)
    db.commit()

    # 8b. Auto-generate a short one-line summary title on the first exchange
    updated_title: str | None = None
    if _is_default_title(conversation.title):
        msg_count = (
            db.query(Message)
            .filter(Message.conversation_id == conversation.id)
            .count()
        )
        if msg_count <= 2:
            new_title = await _generate_conversation_title(
                llm_provider=llm_provider,
                user_message=raw_message,
                assistant_response=final_text,
                has_image=bool(validated_img),
            )
            if new_title:
                conversation.title = new_title
                db.commit()
                updated_title = new_title

    # 9. Update Telemetry
    telemetry = get_current_telemetry()
    if telemetry:
        telemetry.user_id = str(current_user.id)
        telemetry.session_id = str(conversation.id)
        telemetry.provider = llm_provider.provider_name
        telemetry.model = llm_provider.model_name
        telemetry.intent = result.get("intent")
        telemetry.retry_count = result.get("retry_count", 0)
        if result.get("tool_name"):
            telemetry.tool_calls.append(result["tool_name"])
        if result.get("sources"):
            telemetry.retrieval_count = len(result["sources"])
        if validated_img:
            telemetry.has_image = True
            telemetry.image_size_bytes = validated_img.size_bytes

    # Safe log of operational metadata (never logs image pixels or base64)
    logger.info(
        "Agent completed request: user=%s conv=%s provider=%s intent=%s retries=%d has_image=%s image_bytes=%d",
        current_user.id,
        conversation.id,
        llm_provider.provider_name,
        result.get("intent", "general_chat"),
        result.get("retry_count", 0),
        bool(validated_img),
        validated_img.size_bytes if validated_img else 0,
    )

    raw_citations = result.get("citations")
    serialized_citations = (
        [c.to_dict() if hasattr(c, "to_dict") else c for c in raw_citations]
        if raw_citations
        else None
    )
    raw_sources = result.get("sources")
    serialized_sources = (
        [s.to_dict() if hasattr(s, "to_dict") else s for s in raw_sources]
        if raw_sources
        else None
    )

    return AgentChatResponse(
        conversation_id=conversation.id,
        conversation_title=updated_title,
        message=final_text,
        role="assistant",
        intent=result.get("intent", "general_chat"),
        provider=llm_provider.provider_name,
        model=llm_provider.model_name,
        citations=serialized_citations,
        sources=serialized_sources,
        retrieval_strategy=result.get("retrieval_strategy"),
        retrieved_candidate_count=result.get("retrieved_candidate_count"),
        reranked_candidate_count=result.get("reranked_candidate_count"),
        retrieval_iterations=result.get("retrieval_iterations"),
        grounding_status=result.get("grounding_status"),
        relevance_scores=result.get("relevance_scores"),
        execution_duration_ms=result.get("execution_duration_ms"),
        execution_status=result.get("execution_status"),
        status_steps=result.get("status_steps"),
    )
