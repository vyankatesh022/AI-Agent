"""OpenAI Text-to-Speech provider supporting streaming and preset voices."""

import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from app.speech.base import BaseTTSProvider
from app.speech.models import (
    OPENAI_TTS_VOICES,
    ProcessingMode,
    SpeechError,
    SynthesisResult,
    VoiceInfo,
)

logger = logging.getLogger(__name__)

_SUPPORTED_OPENAI_TTS_MODELS = {
    "gpt-4o-mini-tts",
    "tts-1",
    "tts-1-hd",
}


class OpenAITTSProvider(BaseTTSProvider):
    """Cloud TTS adapter backed by OpenAI's async audio speech endpoint."""

    def __init__(
        self,
        api_key: str | None,
        model_name: str = "gpt-4o-mini-tts",
        default_voice: str = "alloy",
    ) -> None:
        self._api_key = api_key or ""
        self._model_name = model_name
        self._default_voice = (
            default_voice if default_voice in OPENAI_TTS_VOICES else "alloy"
        )
        self._client: Any | None = None

    @property
    def provider_id(self) -> str:
        return "openai"

    @property
    def display_name(self) -> str:
        return "OpenAI Text-to-Speech"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def processing_mode(self) -> ProcessingMode:
        return "cloud"

    @property
    def supported_languages(self) -> list[str]:
        return ["en", "hi", "mr", "es", "fr", "de", "ja"]

    @property
    def supports_streaming(self) -> bool:
        return True

    def list_voices(self) -> list[VoiceInfo]:
        return [
            VoiceInfo(
                id=voice_id,
                name=voice_id.capitalize(),
                provider=self.provider_id,
                languages=self.supported_languages,
            )
            for voice_id in OPENAI_TTS_VOICES
        ]

    def is_available(self) -> tuple[bool, str | None]:
        if not self._api_key:
            return False, "OPENAI_API_KEY is not configured."
        if self._model_name not in _SUPPORTED_OPENAI_TTS_MODELS:
            return (
                False,
                f"Unsupported OpenAI TTS model '{self._model_name}'.",
            )
        try:
            import openai  # noqa: F401
        except ImportError:
            return False, "The 'openai' Python package is not installed."
        return True, None

    def _get_client(self, timeout_seconds: float) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self._api_key,
                timeout=timeout_seconds,
            )
        return self._client

    def _resolve_voice(self, voice: str | None) -> str:
        candidate = (voice or self._default_voice).strip().lower()
        if candidate not in OPENAI_TTS_VOICES:
            raise SpeechError(
                f"Unsupported OpenAI TTS voice '{voice}'. "
                f"Allowed: {', '.join(OPENAI_TTS_VOICES)}",
                status_code=400,
            )
        return candidate

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        timeout_seconds: float = 60.0,
    ) -> SynthesisResult:
        available, reason = self.is_available()
        if not available:
            raise SpeechError(reason or "OpenAI TTS provider unavailable.", status_code=503)

        selected_voice = self._resolve_voice(voice)
        clamped_speed = max(0.25, min(4.0, float(speed)))
        start = time.perf_counter()
        client = self._get_client(timeout_seconds)

        try:
            response = await client.audio.speech.create(
                model=self._model_name,
                voice=selected_voice,
                input=text,
                speed=clamped_speed,
                response_format="mp3",
                timeout=timeout_seconds,
            )
            audio_bytes = await response.aread() if hasattr(response, "aread") else response.read()
        except SpeechError:
            raise
        except Exception as exc:
            logger.warning("OpenAI TTS synthesis failed (model=%s): %s", self._model_name, type(exc).__name__)
            raise SpeechError(
                "Cloud speech synthesis failed. Please try again or switch provider.",
                status_code=502,
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SynthesisResult(
            audio_bytes=bytes(audio_bytes),
            content_type="audio/mpeg",
            provider=self.provider_id,
            model=self._model_name,
            voice=selected_voice,
            language=language,
            processing_duration_ms=round(elapsed_ms, 2),
        )

    async def stream(
        self,
        text: str,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        timeout_seconds: float = 60.0,
    ) -> tuple[AsyncIterator[bytes], str]:
        available, reason = self.is_available()
        if not available:
            raise SpeechError(reason or "OpenAI TTS provider unavailable.", status_code=503)

        selected_voice = self._resolve_voice(voice)
        clamped_speed = max(0.25, min(4.0, float(speed)))
        client = self._get_client(timeout_seconds)

        async def _chunk_iterator() -> AsyncIterator[bytes]:
            try:
                async with client.audio.speech.with_streaming_response.create(
                    model=self._model_name,
                    voice=selected_voice,
                    input=text,
                    speed=clamped_speed,
                    response_format="mp3",
                    timeout=timeout_seconds,
                ) as resp:
                    async for chunk in resp.iter_bytes(chunk_size=4096):
                        if chunk:
                            yield chunk
            except Exception as exc:
                logger.warning("OpenAI TTS streaming failed: %s", type(exc).__name__)
                raise SpeechError("Cloud TTS streaming failed.", status_code=502) from exc

        return _chunk_iterator(), "audio/mpeg"
