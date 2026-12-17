"""Abstract interfaces for pluggable Speech-to-Text and Text-to-Speech providers."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.speech.models import (
    ProcessingMode,
    ProviderCapability,
    SynthesisResult,
    TranscriptionResult,
    VoiceInfo,
)


class BaseSTTProvider(ABC):
    """Abstract Speech-to-Text provider contract."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Short identifier (e.g. 'openai', 'whisper', 'mock')."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable provider label."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Active transcription model identifier."""

    @property
    @abstractmethod
    def processing_mode(self) -> ProcessingMode:
        """Execution locality: 'browser', 'local', 'cloud', or 'mock'."""

    @property
    @abstractmethod
    def supported_languages(self) -> list[str]:
        """Supported ISO language codes (including 'auto' if auto-detection works)."""

    @property
    def supports_language_detection(self) -> bool:
        return "auto" in self.supported_languages

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        """Return (available, optional_unavailable_reason)."""

    def capability(self) -> ProviderCapability:
        available, reason = self.is_available()
        return ProviderCapability(
            id=self.provider_id,
            name=self.display_name,
            kind="stt",
            processing_mode=self.processing_mode,
            available=available,
            configured=available,
            model=self.model_name,
            supported_languages=self.supported_languages,
            supports_language_detection=self.supports_language_detection,
            supports_streaming=False,
            reason=reason,
        )

    @abstractmethod
    async def transcribe(
        self,
        audio_path: str,
        mime_type: str,
        language: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> TranscriptionResult:
        """Transcribe audio located at a temporary file path into text."""


class BaseTTSProvider(ABC):
    """Abstract Text-to-Speech provider contract."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Short identifier (e.g. 'openai', 'local', 'mock')."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable provider label."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Active synthesis model identifier."""

    @property
    @abstractmethod
    def processing_mode(self) -> ProcessingMode:
        """Execution locality: 'browser', 'local', 'cloud', or 'mock'."""

    @property
    @abstractmethod
    def supported_languages(self) -> list[str]:
        """Supported ISO language codes."""

    @property
    def supports_streaming(self) -> bool:
        return False

    @abstractmethod
    def list_voices(self) -> list[VoiceInfo]:
        """Return supported preset voices strictly for this provider."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        """Return (available, optional_unavailable_reason)."""

    def capability(self) -> ProviderCapability:
        available, reason = self.is_available()
        return ProviderCapability(
            id=self.provider_id,
            name=self.display_name,
            kind="tts",
            processing_mode=self.processing_mode,
            available=available,
            configured=available,
            model=self.model_name,
            supported_languages=self.supported_languages,
            supports_language_detection=False,
            supports_streaming=self.supports_streaming,
            reason=reason,
        )

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        timeout_seconds: float = 60.0,
    ) -> SynthesisResult:
        """Synthesize text into playable audio bytes."""

    async def stream(
        self,
        text: str,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        timeout_seconds: float = 60.0,
    ) -> tuple[AsyncIterator[bytes], str]:
        """Stream synthesized audio chunks and content type.

        Defaults to yielding bytes from `synthesize()` when true streaming is unsupported.
        """
        result = await self.synthesize(
            text=text,
            voice=voice,
            language=language,
            speed=speed,
            timeout_seconds=timeout_seconds,
        )

        async def _single_chunk() -> AsyncIterator[bytes]:
            yield result.audio_bytes

        return _single_chunk(), result.content_type
