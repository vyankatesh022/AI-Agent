"""Structured data models, language catalog, and exceptions for STT/TTS."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ProcessingMode = Literal["browser", "local", "cloud", "mock"]

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "auto": {"code": "auto", "label": "Auto-detect", "bcp47": ""},
    "en": {"code": "en", "label": "English", "bcp47": "en-US"},
    "hi": {"code": "hi", "label": "Hindi (हिन्दी)", "bcp47": "hi-IN"},
    "mr": {"code": "mr", "label": "Marathi (मराठी)", "bcp47": "mr-IN"},
    "es": {"code": "es", "label": "Spanish (Español)", "bcp47": "es-ES"},
    "fr": {"code": "fr", "label": "French (Français)", "bcp47": "fr-FR"},
    "de": {"code": "de", "label": "German (Deutsch)", "bcp47": "de-DE"},
    "ja": {"code": "ja", "label": "Japanese (日本語)", "bcp47": "ja-JP"},
}

OPENAI_TTS_VOICES: tuple[str, ...] = (
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "nova",
    "onyx",
    "sage",
    "shimmer",
    "verse",
)


class SpeechError(Exception):
    """Domain exception for speech validation and provider execution errors."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ValidatedAudio:
    """Validated audio metadata produced by AudioValidator."""

    format_name: str
    mime_type: str
    extension: str
    size_bytes: int
    duration_seconds: float | None = None


@dataclass
class TranscriptionResult:
    """Structured output returned by STT providers."""

    text: str
    provider: str
    model: str
    detected_language: str | None = None
    audio_duration_seconds: float | None = None
    processing_duration_ms: float = 0.0
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SynthesisResult:
    """Structured output returned by TTS providers."""

    audio_bytes: bytes
    content_type: str
    provider: str
    model: str
    voice: str
    language: str | None = None
    processing_duration_ms: float = 0.0
    fallback_used: bool = False
    cached: bool = False

    @property
    def size_bytes(self) -> int:
        return len(self.audio_bytes)


@dataclass
class VoiceInfo:
    """Advertised voice metadata tied strictly to provider capabilities."""

    id: str
    name: str
    provider: str
    languages: list[str] = field(default_factory=list)
    gender: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProviderCapability:
    """Availability and processing locality metadata for an STT/TTS provider."""

    id: str
    name: str
    kind: Literal["stt", "tts"]
    processing_mode: ProcessingMode
    available: bool
    configured: bool
    model: str
    supported_languages: list[str]
    supports_language_detection: bool = False
    supports_streaming: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
