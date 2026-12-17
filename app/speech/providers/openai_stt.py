"""OpenAI Speech-to-Text provider supporting gpt-4o-mini-transcribe and whisper-1."""

import logging
import time
from typing import Any

from app.speech.base import BaseSTTProvider
from app.speech.models import ProcessingMode, SpeechError, TranscriptionResult

logger = logging.getLogger(__name__)

_SUPPORTED_OPENAI_STT_MODELS = {
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "whisper-1",
}


class OpenAISTTProvider(BaseSTTProvider):
    """Cloud STT adapter reusing OpenAI's async audio transcriptions endpoint."""

    def __init__(
        self,
        api_key: str | None,
        model_name: str = "gpt-4o-mini-transcribe",
    ) -> None:
        self._api_key = api_key or ""
        self._model_name = model_name
        self._client: Any | None = None

    @property
    def provider_id(self) -> str:
        return "openai"

    @property
    def display_name(self) -> str:
        return "OpenAI Speech-to-Text"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def processing_mode(self) -> ProcessingMode:
        return "cloud"

    @property
    def supported_languages(self) -> list[str]:
        return ["auto", "en", "hi", "mr", "es", "fr", "de", "ja"]

    def is_available(self) -> tuple[bool, str | None]:
        if not self._api_key:
            return False, "OPENAI_API_KEY is not configured."
        if self._model_name not in _SUPPORTED_OPENAI_STT_MODELS:
            return (
                False,
                f"Unsupported OpenAI STT model '{self._model_name}'.",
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

    async def transcribe(
        self,
        audio_path: str,
        mime_type: str,
        language: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> TranscriptionResult:
        available, reason = self.is_available()
        if not available:
            raise SpeechError(reason or "OpenAI STT provider unavailable.", status_code=503)

        start = time.perf_counter()
        client = self._get_client(timeout_seconds)

        kwargs: dict[str, Any] = {"model": self._model_name}
        if language and language.lower() != "auto":
            kwargs["language"] = language.strip().lower().split("-")[0]

        if self._model_name == "whisper-1":
            kwargs["response_format"] = "verbose_json"
        else:
            kwargs["response_format"] = "json"

        try:
            with open(audio_path, "rb") as audio_file:
                kwargs["file"] = audio_file
                response = await client.audio.transcriptions.create(
                    timeout=timeout_seconds,
                    **kwargs,
                )
        except Exception as exc:
            logger.warning("OpenAI STT transcription failed (model=%s): %s", self._model_name, type(exc).__name__)
            raise SpeechError(
                "Cloud speech transcription failed. Please try again or switch provider.",
                status_code=502,
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        text = getattr(response, "text", None) or (
            response.get("text", "") if isinstance(response, dict) else ""
        )
        detected_lang = getattr(response, "language", None) or (
            response.get("language") if isinstance(response, dict) else None
        )
        duration = getattr(response, "duration", None) or (
            response.get("duration") if isinstance(response, dict) else None
        )

        return TranscriptionResult(
            text=(text or "").strip(),
            provider=self.provider_id,
            model=self._model_name,
            detected_language=detected_lang or (language if language != "auto" else None),
            audio_duration_seconds=round(float(duration), 3) if duration is not None else None,
            processing_duration_ms=round(elapsed_ms, 2),
        )
