"""Optional local offline Speech-to-Text provider backed by faster-whisper."""

import asyncio
import logging
import threading
import time
from typing import Any, ClassVar

from app.speech.base import BaseSTTProvider
from app.speech.models import ProcessingMode, SpeechError, TranscriptionResult

logger = logging.getLogger(__name__)


class WhisperSTTProvider(BaseSTTProvider):
    """Offline STT adapter using faster-whisper with cached models and CPU execution."""

    _model_cache: ClassVar[dict[tuple[str, str, str], Any]] = {}
    _cache_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        # Avoid passing OpenAI cloud model names into local faster-whisper
        if model_name.startswith("gpt-") or model_name == "whisper-1":
            model_name = "base"
        self._model_name = model_name
        self.device = device
        self.compute_type = compute_type

    @property
    def provider_id(self) -> str:
        return "whisper"

    @property
    def display_name(self) -> str:
        return "Local Whisper (Offline)"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def processing_mode(self) -> ProcessingMode:
        return "local"

    @property
    def supported_languages(self) -> list[str]:
        return ["auto", "en", "hi", "mr", "es", "fr", "de", "ja"]

    def is_available(self) -> tuple[bool, str | None]:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return (
                False,
                "Optional dependency 'faster-whisper' is not installed.",
            )
        return True, None

    @classmethod
    def clear_cache(cls) -> None:
        """Release cached local Whisper model instances."""
        with cls._cache_lock:
            cls._model_cache.clear()

    def _get_model(self) -> Any:
        key = (self._model_name, self.device, self.compute_type)
        with self._cache_lock:
            if key in self._model_cache:
                return self._model_cache[key]

            from faster_whisper import WhisperModel

            logger.info(
                "Loading local WhisperModel '%s' (device=%s, compute_type=%s)",
                self._model_name,
                self.device,
                self.compute_type,
            )
            model = WhisperModel(
                self._model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            self._model_cache[key] = model
            return model

    def _run_sync(self, audio_path: str, language: str | None) -> tuple[str, str | None, float | None]:
        model = self._get_model()
        lang_hint = (
            language.strip().lower().split("-")[0]
            if (language and language.strip().lower() != "auto")
            else None
        )
        segments, info = model.transcribe(
            audio_path,
            language=lang_hint,
            vad_filter=True,
            beam_size=5,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        detected = getattr(info, "language", lang_hint)
        duration = getattr(info, "duration", None)
        return text, detected, float(duration) if duration is not None else None

    async def transcribe(
        self,
        audio_path: str,
        mime_type: str,
        language: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> TranscriptionResult:
        available, reason = self.is_available()
        if not available:
            raise SpeechError(reason or "Local Whisper unavailable.", status_code=503)

        start = time.perf_counter()
        try:
            text, detected, duration = await asyncio.wait_for(
                asyncio.to_thread(self._run_sync, audio_path, language),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise SpeechError(
                f"Local Whisper transcription timed out after {timeout_seconds:.0f}s.",
                status_code=504,
            ) from exc
        except Exception as exc:
            logger.warning("Local Whisper transcription failed: %s", type(exc).__name__)
            raise SpeechError(
                "Local speech transcription failed.",
                status_code=500,
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return TranscriptionResult(
            text=text.strip(),
            provider=self.provider_id,
            model=self._model_name,
            detected_language=detected,
            audio_duration_seconds=round(duration, 3) if duration is not None else None,
            processing_duration_ms=round(elapsed_ms, 2),
        )
