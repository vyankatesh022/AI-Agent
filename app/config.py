"""Application configuration management using Pydantic Settings."""

from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = Field(
        default="AI Agent API",
        description="Name of the service",
    )
    APP_VERSION: str = Field(
        default="0.6.0",
        description="Semantic version of the application",
    )
    ENVIRONMENT: str = Field(
        default="development",
        description="Runtime environment: development, staging, or production",
    )
    SECRET_KEY: str = Field(
        ...,
        min_length=32,
        description="Cryptographic secret key; must be at least 32 characters long",
    )
    DATABASE_URL: str = Field(
        ...,
        min_length=1,
        description="PostgreSQL database connection URL",
    )
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=1440,
        description="Token expiration duration in minutes",
    )
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Application logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL",
    )

    # LLM Multi-Model Provider Settings
    LLM_PROVIDER: str = Field(
        default="gemini",
        description="Default LLM provider: 'gemini' or 'openai'",
    )
    OPENAI_API_KEY: str | None = Field(
        default=None,
        description="OpenAI API secret key",
    )
    OPENAI_MODEL: str = Field(
        default="gpt-4o-mini",
        description="Configured default OpenAI model",
    )
    GOOGLE_API_KEY: str | None = Field(
        default=None,
        description="Google Gemini API secret key",
    )
    GEMINI_MODEL: str = Field(
        default="gemini-2.0-flash",
        description="Configured default Gemini model",
    )
    LLM_TIMEOUT_SECONDS: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Timeout in seconds for external LLM API calls",
    )
    LLM_MAX_RETRIES: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retry attempts for transient LLM errors",
    )

    # Document & RAG Settings
    DOCUMENT_STORAGE_PATH: str = Field(
        default="data/documents",
        description="Filesystem directory for uploaded document storage",
    )
    FAISS_INDEX_PATH: str = Field(
        default="data/indexes",
        description="Filesystem directory for user-isolated FAISS indexes",
    )
    MAX_DOCUMENT_SIZE_MB: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum allowed uploaded PDF size in megabytes",
    )
    RAG_CHUNK_SIZE: int = Field(
        default=500,
        ge=50,
        le=4000,
        description="Chunk size for document text splitting",
    )
    RAG_CHUNK_OVERLAP: int = Field(
        default=50,
        ge=0,
        le=500,
        description="Chunk overlap for context continuity",
    )
    # Hybrid Retrieval & Scoring Settings
    VECTOR_TOP_K: int = Field(
        default=4,
        ge=1,
        le=50,
        description="Candidate count for vector retrieval",
    )
    KEYWORD_TOP_K: int = Field(
        default=4,
        ge=1,
        le=50,
        description="Candidate count for PostgreSQL keyword retrieval",
    )
    RAG_TOP_K: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Top-k chunks to retrieve per RAG query",
    )
    VECTOR_RETRIEVAL_WEIGHT: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Weight given to normalized vector similarity score",
    )
    KEYWORD_RETRIEVAL_WEIGHT: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Weight given to normalized keyword search score",
    )
    RETRIEVAL_CANDIDATE_K: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Initial candidate retrieval depth per stage before fusion/reranking",
    )
    RETRIEVAL_FUSION_STRATEGY: str = Field(
        default="rrf",
        description="Hybrid fusion strategy: 'rrf' (Reciprocal Rank Fusion) or 'weighted'",
    )
    RRF_K: int = Field(
        default=60,
        ge=1,
        le=1000,
        description="Smoothing constant k for Reciprocal Rank Fusion",
    )
    MAX_RAG_CONTEXT_CHARS: int = Field(
        default=8000,
        ge=1000,
        le=32000,
        description="Maximum character budget for assembled RAG document context",
    )

    # Reranker Settings
    RERANKER_ENABLED: bool = Field(
        default=True,
        description="Enable second-stage cross-encoder reranking",
    )
    RERANKER_PROVIDER: str = Field(
        default="cross_encoder",
        description="Reranker provider: 'cross_encoder', 'mock', or 'none'",
    )
    RERANKER_MODEL: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Model identifier for the configured reranking provider",
    )
    RERANKER_DEVICE: str = Field(
        default="cpu",
        description="Execution device for local reranking ('cpu', 'cuda', or 'mps')",
    )
    RERANKER_BATCH_SIZE: int = Field(
        default=16,
        ge=1,
        le=128,
        description="Batch size for cross-encoder reranking inference",
    )
    RERANKER_TOP_K: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum top-ranked chunks retained after reranking",
    )
    RERANKER_TIMEOUT_SECONDS: float = Field(
        default=15.0,
        ge=1.0,
        le=120.0,
        description="Timeout in seconds for reranking execution before fallback",
    )
    RERANKER_MIN_RELEVANCE_SCORE: float | None = Field(
        default=None,
        description=(
            "Optional relevance threshold calibrated for the selected reranker. "
            "When None, the selected provider's calibrated default is used."
        ),
    )
    RERANKER_FALLBACK_ON_ERROR: bool = Field(
        default=True,
        description="Fall back to Stage 1 hybrid ranking if reranking fails or times out",
    )

    # Agentic RAG Workflow Settings
    AGENTIC_RAG_ENABLED: bool = Field(
        default=True,
        description="Enable bounded multi-step Agentic RAG workflow by default",
    )
    MAX_RETRIEVAL_ITERATIONS: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum retrieval and refinement iterations per Agentic RAG run",
    )
    MAX_ANSWER_RETRIES: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum answer regeneration retries when grounding check fails",
    )
    MAX_SUBQUERIES: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Maximum subqueries created when decomposing complex questions",
    )
    RAG_EXECUTION_TIMEOUT_SECONDS: float = Field(
        default=120.0,
        ge=5.0,
        le=300.0,
        description="End-to-end timeout in seconds for an Agentic RAG workflow execution",
    )
    MIN_GROUNDING_SCORE: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum claim grounding score required before accepting an answer",
    )

    # Conversation Memory Settings
    MAX_CONVERSATION_MESSAGES: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum recent conversation messages to include in agent context",
    )
    MAX_CONTEXT_TOKENS: int = Field(
        default=4000,
        ge=500,
        le=32000,
        description="Maximum character/token budget for conversation history",
    )
    EMBEDDING_PROVIDER: str = Field(
        default="gemini",
        description="Embedding provider: 'gemini' or 'openai'",
    )
    EMBEDDING_MODEL: str = Field(
        default="gemini-embedding-2",
        description="Model name for generating vector embeddings",
    )

    # Security & Rate Limiting Settings (Session 6)
    RATE_LIMIT_ENABLED: bool = Field(
        default=True,
        description="Master switch for in-memory rate limiting",
    )
    RATE_LIMIT_LOGIN_PER_MINUTE: int = Field(
        default=5,
        ge=1,
        le=600,
        description="Maximum login attempts per minute per IP",
    )
    RATE_LIMIT_REGISTER_PER_MINUTE: int = Field(
        default=3,
        ge=1,
        le=600,
        description="Maximum registration attempts per minute per IP",
    )
    RATE_LIMIT_AGENT_PER_MINUTE: int = Field(
        default=20,
        ge=1,
        le=600,
        description="Maximum agent chat queries per minute per user",
    )
    RATE_LIMIT_UPLOAD_PER_MINUTE: int = Field(
        default=10,
        ge=1,
        le=600,
        description="Maximum document uploads per minute per user",
    )
    RATE_LIMIT_DEFAULT_PER_MINUTE: int = Field(
        default=60,
        ge=1,
        le=1200,
        description="Default rate limit per minute",
    )
    MAX_REQUEST_SIZE_MB: int = Field(
        default=15,
        ge=1,
        le=100,
        description="Maximum allowable incoming HTTP request payload in megabytes",
    )
    MAX_MESSAGE_LENGTH: int = Field(
        default=4000,
        ge=10,
        le=32000,
        description="Maximum allowed characters in a single chat message",
    )
    MAX_TOOL_CALLS_PER_REQUEST: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum allowed tool executions per user request",
    )
    MAX_AGENT_GRAPH_ITERATIONS: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum graph recursion limit for LangGraph execution",
    )
    CORS_ALLOWED_ORIGINS: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://127.0.0.1:3000",
        description="Comma-separated allowlist of origins permitted for CORS",
    )

    # Multimodal Image Input & Compression Settings (Session 9)
    MAX_IMAGE_SIZE_MB: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum allowed decoded image upload size in MB",
    )
    MAX_IMAGE_DIMENSION: int = Field(
        default=4096,
        ge=128,
        le=8192,
        description="Maximum allowed image width or height in pixels",
    )
    IMAGE_COMPRESSION_THRESHOLD_MB: float = Field(
        default=1.0,
        ge=0.1,
        le=20.0,
        description="Size threshold in MB above which client compression is advised",
    )
    IMAGE_COMPRESSION_QUALITY: float = Field(
        default=0.82,
        ge=0.1,
        le=1.0,
        description="Default compression quality factor for client canvas encoding",
    )

    # Voice & Speech (STT / TTS) Settings
    STT_ENABLED: bool = Field(
        default=True,
        description="Master switch for Speech-to-Text features",
    )
    TTS_ENABLED: bool = Field(
        default=True,
        description="Master switch for Text-to-Speech features",
    )
    STT_PROVIDER: str = Field(
        default="browser",
        description="Default STT provider: 'browser', 'openai', 'whisper', or 'mock'",
    )
    TTS_PROVIDER: str = Field(
        default="browser",
        description="Default TTS provider: 'browser', 'openai', 'local', or 'mock'",
    )
    STT_MODEL: str = Field(
        default="gpt-4o-mini-transcribe",
        description="STT model identifier (e.g. 'gpt-4o-mini-transcribe', 'whisper-1', 'base')",
    )
    TTS_MODEL: str = Field(
        default="gpt-4o-mini-tts",
        description="TTS model identifier (e.g. 'gpt-4o-mini-tts', 'tts-1', 'tts-1-hd')",
    )
    TTS_DEFAULT_VOICE: str = Field(
        default="alloy",
        description="Default preset voice identifier for speech synthesis",
    )
    SPEECH_DEFAULT_LANGUAGE: str = Field(
        default="auto",
        description="Default ISO language code ('auto', 'en', 'hi', 'mr', 'es', 'fr', 'de', 'ja')",
    )
    MAX_AUDIO_SIZE_MB: int = Field(
        default=25,
        ge=1,
        le=50,
        description="Maximum allowed uploaded audio file size in MB",
    )
    MAX_AUDIO_DURATION_SECONDS: int = Field(
        default=120,
        ge=5,
        le=600,
        description="Maximum allowed audio recording duration in seconds",
    )
    MAX_TTS_TEXT_LENGTH: int = Field(
        default=4000,
        ge=50,
        le=16000,
        description="Maximum character length accepted for Text-to-Speech synthesis",
    )
    SPEECH_TIMEOUT_SECONDS: int = Field(
        default=60,
        ge=5,
        le=300,
        description="Timeout in seconds for STT/TTS provider API calls",
    )
    RATE_LIMIT_STT_PER_MINUTE: int = Field(
        default=10,
        ge=1,
        le=120,
        description="Maximum STT transcription requests per minute per user",
    )
    RATE_LIMIT_TTS_PER_MINUTE: int = Field(
        default=20,
        ge=1,
        le=240,
        description="Maximum TTS synthesis requests per minute per user",
    )
    TTS_CACHE_ENABLED: bool = Field(
        default=False,
        description="Enable bounded in-memory caching for synthesized audio responses",
    )
    AUTO_VOICE_RESPONSE: bool = Field(
        default=False,
        description="Default client preference for automatic read-aloud of assistant responses",
    )
    WHISPER_DEVICE: str = Field(
        default="cpu",
        description="Execution device for optional local faster-whisper ('cpu' or 'cuda')",
    )
    WHISPER_COMPUTE_TYPE: str = Field(
        default="int8",
        description="Quantization compute type for optional local faster-whisper",
    )
    SPEECH_FALLBACK_ENABLED: bool = Field(
        default=True,
        description="Allow fallback to secondary configured speech provider on failure",
    )

    @field_validator("LLM_PROVIDER")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        valid_providers = {"openai", "gemini"}
        normalized = v.strip().lower()
        if normalized not in valid_providers:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{v}'. "
                f"Supported providers: {', '.join(sorted(valid_providers))}"
            )
        return normalized

    @field_validator("RETRIEVAL_FUSION_STRATEGY")
    @classmethod
    def validate_fusion_strategy(cls, v: str) -> str:
        valid_strategies = {"rrf", "weighted"}
        normalized = v.strip().lower()
        if normalized not in valid_strategies:
            raise ValueError(
                f"Unsupported RETRIEVAL_FUSION_STRATEGY '{v}'. "
                f"Supported strategies: {', '.join(sorted(valid_strategies))}"
            )
        return normalized

    @field_validator("RERANKER_PROVIDER")
    @classmethod
    def validate_reranker_provider(cls, v: str) -> str:
        valid_providers = {"cross_encoder", "mock", "none"}
        normalized = v.strip().lower()
        if normalized not in valid_providers:
            raise ValueError(
                f"Unsupported RERANKER_PROVIDER '{v}'. "
                f"Supported providers: {', '.join(sorted(valid_providers))}"
            )
        return normalized

    @field_validator("RERANKER_DEVICE")
    @classmethod
    def validate_reranker_device(cls, v: str) -> str:
        valid_devices = {"cpu", "cuda", "mps"}
        normalized = v.strip().lower()
        if normalized not in valid_devices:
            raise ValueError(
                f"Unsupported RERANKER_DEVICE '{v}'. "
                f"Supported devices: {', '.join(sorted(valid_devices))}"
            )
        return normalized

    @field_validator("STT_PROVIDER")
    @classmethod
    def validate_stt_provider(cls, v: str) -> str:
        valid_providers = {"browser", "openai", "whisper", "mock"}
        normalized = v.strip().lower()
        if normalized not in valid_providers:
            raise ValueError(
                f"Unsupported STT_PROVIDER '{v}'. "
                f"Supported providers: {', '.join(sorted(valid_providers))}"
            )
        return normalized

    @field_validator("TTS_PROVIDER")
    @classmethod
    def validate_tts_provider(cls, v: str) -> str:
        valid_providers = {"browser", "openai", "local", "mock"}
        normalized = v.strip().lower()
        if normalized not in valid_providers:
            raise ValueError(
                f"Unsupported TTS_PROVIDER '{v}'. "
                f"Supported providers: {', '.join(sorted(valid_providers))}"
            )
        return normalized

    @field_validator("SPEECH_DEFAULT_LANGUAGE")
    @classmethod
    def validate_speech_language(cls, v: str) -> str:
        valid_languages = {"auto", "en", "hi", "mr", "es", "fr", "de", "ja"}
        normalized = v.strip().lower().split("-")[0]
        if normalized not in valid_languages:
            raise ValueError(
                f"Unsupported SPEECH_DEFAULT_LANGUAGE '{v}'. "
                f"Supported languages: {', '.join(sorted(valid_languages))}"
            )
        return normalized

    @model_validator(mode="after")
    def validate_retrieval_weights(self) -> "Settings":
        total_weight = self.VECTOR_RETRIEVAL_WEIGHT + self.KEYWORD_RETRIEVAL_WEIGHT
        if total_weight <= 0.0:
            raise ValueError(
                "Combined VECTOR_RETRIEVAL_WEIGHT and KEYWORD_RETRIEVAL_WEIGHT must be > 0.0"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance.

    Avoids re-reading environment variables and .env file on every request.
    """
    return Settings()
