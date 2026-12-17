"""Pydantic schemas for request validation and response serialization."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator


class UserRegister(BaseModel):
    """Payload schema for user registration."""

    email: EmailStr = Field(description="Valid user email address")
    password: str = Field(
        min_length=8,
        description="Password with minimum 8 characters",
    )


class UserLogin(BaseModel):
    """Payload schema for user login authentication."""

    email: EmailStr = Field(description="Registered user email address")
    password: str = Field(description="User password")


class UserResponse(BaseModel):
    """Safe user profile response schema (never exposes password or hashes)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: EmailStr
    created_at: datetime


class TokenResponse(BaseModel):
    """Authentication token response schema."""

    access_token: str = Field(description="Signed JWT access token")
    token_type: str = Field(default="bearer", description="Token scheme")


class ConversationCreate(BaseModel):
    """Payload schema for initiating a new conversation."""

    title: str = Field(
        min_length=1,
        max_length=255,
        description="Human-readable title of the conversation",
    )


class ConversationResponse(BaseModel):
    """Conversation metadata response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    title: str
    created_at: datetime


class MessageResponse(BaseModel):
    """Message response schema for conversation history."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    role: str
    content: str
    created_at: datetime


class AgentChatRequest(BaseModel):
    """Request payload for invoking the LangGraph agent."""

    conversation_id: UUID = Field(
        description="Target conversation UUID belonging to the authenticated user",
    )
    message: str = Field(
        default="",
        description="User text prompt or query",
    )
    image: str | None = Field(
        default=None,
        description="Optional base64-encoded image data URL (e.g. 'data:image/jpeg;base64,...')",
    )
    provider: str | None = Field(
        default=None,
        description="Optional provider override ('gemini' or 'openai')",
    )
    model: str | None = Field(
        default=None,
        description="Optional model override from the approved model allowlist",
    )
    agentic_rag: bool | None = Field(
        default=None,
        description="Optional override enabling or disabling Agentic RAG for this request",
    )

    @model_validator(mode="after")
    def validate_content_presence(self) -> "AgentChatRequest":
        if not self.message.strip() and not self.image:
            raise ValueError("Either message or image must be provided.")
        return self


class AgentChatResponse(BaseModel):
    """Response payload returned by the LangGraph agent."""

    conversation_id: UUID
    conversation_title: str | None = None
    message: str
    role: str = "assistant"
    intent: str
    provider: str
    model: str
    citations: list[dict[str, Any]] | None = None
    sources: list[dict[str, Any]] | None = None
    retrieval_strategy: str | None = None
    retrieved_candidate_count: int | None = None
    reranked_candidate_count: int | None = None
    retrieval_iterations: int | None = None
    grounding_status: str | None = None
    relevance_scores: list[float] | None = None
    execution_duration_ms: float | None = None
    execution_status: str | None = None
    status_steps: list[str] | None = None


class ProviderModels(BaseModel):
    """Model information for a specific provider."""

    name: str
    models: list[str]
    vision_models: list[str] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    """Available LLM providers and models allowlist."""

    default_provider: str
    default_model: str
    providers: dict[str, ProviderModels]


class DocumentResponse(BaseModel):
    """Document metadata response representation."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    original_filename: str
    file_size: int
    content_type: str
    status: str
    page_count: int
    chunk_count: int
    processing_error: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """List response for documents owned by user."""

    documents: list[DocumentResponse]
    total: int


class RAGQueryRequest(BaseModel):
    """Direct RAG query payload."""

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Question to answer using indexed documents",
    )
    top_k: int | None = Field(
        default=None, ge=1, le=20, description="Optional chunk retrieval count"
    )
    provider: str | None = Field(
        default=None, description="Optional LLM provider override"
    )
    model: str | None = Field(default=None, description="Optional LLM model override")
    agentic_rag: bool | None = Field(
        default=None,
        description="Optional override enabling or disabling Agentic RAG",
    )
    rerank: bool | None = Field(
        default=None,
        description="Optional override enabling or disabling cross-encoder reranking",
    )
    fusion_strategy: str | None = Field(
        default=None,
        description="Optional fusion strategy override ('rrf' or 'weighted')",
    )


class RAGQueryResponse(BaseModel):
    """Grounded RAG query response with citations."""

    query: str
    response: str
    citations: list[dict[str, Any]]
    sources: list[dict[str, Any]] | None = None
    retrieved_count: int
    retrieval_mode: str = "hybrid"
    provider: str
    model: str
    retrieval_strategy: str | None = None
    retrieved_candidate_count: int | None = None
    reranked_candidate_count: int | None = None
    retrieval_iterations: int | None = None
    grounding_status: str | None = None
    relevance_scores: list[float] | None = None
    execution_duration_ms: float | None = None
    execution_status: str | None = None
    status_steps: list[str] | None = None


class SpeechTranscribeResponse(BaseModel):
    """Structured response for POST /speech/transcribe."""

    text: str
    detected_language: str | None = None
    audio_duration_seconds: float | None = None
    provider: str
    model: str
    processing_duration_ms: float
    fallback_used: bool = False


class SpeechSynthesizeRequest(BaseModel):
    """Validated request payload for POST /speech/synthesize."""

    text: str = Field(
        min_length=1,
        max_length=16000,
        description="Assistant response text to synthesize into speech",
    )
    provider: str | None = Field(
        default=None,
        description="Optional TTS provider override ('openai', 'local', 'mock')",
    )
    voice: str | None = Field(
        default=None,
        description="Optional voice identifier supported by the selected provider",
    )
    language: str | None = Field(
        default=None,
        description="Optional ISO language code ('en', 'hi', 'mr', 'es', 'fr', 'de', 'ja')",
    )
    speed: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
        description="Playback speed multiplier between 0.5 and 2.0",
    )
    stream: bool = Field(
        default=False,
        description="Stream audio response chunks when supported by provider",
    )
    normalize_markdown: bool = Field(
        default=True,
        description="Normalize Markdown formatting before speech synthesis",
    )
    skip_code_blocks: bool = Field(
        default=True,
        description="Omit fenced code blocks during speech playback",
    )
    skip_urls: bool = Field(
        default=True,
        description="Skip raw URLs during speech playback",
    )
    skip_citations: bool = Field(
        default=True,
        description="Skip inline source reference tags like [S1] during playback",
    )


class SpeechProvidersResponse(BaseModel):
    """Available STT and TTS provider capabilities and defaults."""

    stt_enabled: bool
    tts_enabled: bool
    default_stt_provider: str
    default_tts_provider: str
    default_voice: str
    default_language: str
    max_audio_size_mb: int
    max_audio_duration_seconds: int
    auto_voice_response: bool
    stt_providers: list[dict[str, Any]]
    tts_providers: list[dict[str, Any]]


class SpeechVoicesResponse(BaseModel):
    """Supported voices and languages advertised strictly by configured providers."""

    languages: list[dict[str, str]]
    voices: dict[str, list[dict[str, Any]]]
