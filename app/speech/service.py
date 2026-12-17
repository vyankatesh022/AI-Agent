"""Speech orchestration service handling temp files, fallbacks, caching, and telemetry."""

import hashlib
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator

from app.config import Settings, get_settings
from app.observability.telemetry import get_current_telemetry
from app.speech.factory import SpeechProviderFactory
from app.speech.models import (
    SUPPORTED_LANGUAGES,
    SpeechError,
    SynthesisResult,
    TranscriptionResult,
)
from app.speech.validator import AudioValidator

logger = logging.getLogger(__name__)

_TTS_CACHE_MAX_ENTRIES = 64


class SpeechService:
    """Coordinates audio validation, ephemeral storage, STT/TTS execution, and fallbacks."""

    _tts_cache: OrderedDict[str, SynthesisResult] = OrderedDict()
    _cache_lock: threading.Lock = threading.Lock()
    _stats: dict[str, int] = {
        "stt_requests": 0,
        "stt_failures": 0,
        "tts_requests": 0,
        "tts_failures": 0,
    }

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @classmethod
    def get_stats(cls) -> dict[str, int]:
        return dict(cls._stats)

    @classmethod
    def clear_cache(cls) -> None:
        with cls._cache_lock:
            cls._tts_cache.clear()

    def _validate_language(self, language: str | None) -> str | None:
        if not language:
            return None
        normalized = language.strip().lower().split("-")[0]
        if normalized not in SUPPORTED_LANGUAGES:
            allowed = ", ".join(sorted(SUPPORTED_LANGUAGES))
            raise SpeechError(
                f"Unsupported language '{language}'. Supported: {allowed}",
                status_code=400,
            )
        return normalized

    async def transcribe_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
        provider_name: str | None = None,
        language: str | None = None,
        reported_duration_seconds: float | None = None,
    ) -> TranscriptionResult:
        """Validate audio, write to secure ephemeral temp file, transcribe, and always delete."""
        if not self.settings.STT_ENABLED:
            raise SpeechError("Speech-to-Text is disabled by server configuration.", status_code=503)

        validated = AudioValidator.validate_audio(
            content=content,
            filename=filename,
            content_type=content_type,
            max_size_mb=self.settings.MAX_AUDIO_SIZE_MB,
            max_duration_seconds=self.settings.MAX_AUDIO_DURATION_SECONDS,
            reported_duration_seconds=reported_duration_seconds,
        )
        lang = self._validate_language(language or self.settings.SPEECH_DEFAULT_LANGUAGE)

        self._stats["stt_requests"] += 1
        fd, tmp_path = tempfile.mkstemp(prefix="stt_", suffix=validated.extension)
        try:
            with os.fdopen(fd, "wb") as tmp_file:
                tmp_file.write(content)

            requested_id = (provider_name or self.settings.STT_PROVIDER).strip().lower()
            candidate_ids = [requested_id]
            if self.settings.SPEECH_FALLBACK_ENABLED:
                for fallback_id in ("openai", "whisper"):
                    if fallback_id not in candidate_ids and requested_id != "mock":
                        candidate_ids.append(fallback_id)

            last_error: SpeechError | None = None
            for idx, cid in enumerate(candidate_ids):
                try:
                    provider = SpeechProviderFactory.get_stt_provider(cid, self.settings)
                    available, reason = provider.is_available()
                    if not available:
                        last_error = SpeechError(
                            reason or f"STT provider '{cid}' is unavailable.",
                            status_code=503,
                        )
                        continue

                    result = await provider.transcribe(
                        audio_path=tmp_path,
                        mime_type=validated.mime_type,
                        language=lang,
                        timeout_seconds=float(self.settings.SPEECH_TIMEOUT_SECONDS),
                    )
                    if result.audio_duration_seconds is None:
                        result.audio_duration_seconds = validated.duration_seconds
                    result.fallback_used = idx > 0

                    # Privacy-safe observability (never log transcripts or raw audio)
                    telemetry = get_current_telemetry()
                    if telemetry:
                        telemetry.speech_operation = "stt"
                        telemetry.speech_provider = result.provider
                        telemetry.audio_duration_seconds = result.audio_duration_seconds
                        telemetry.audio_size_bytes = validated.size_bytes
                        telemetry.speech_latency_ms = result.processing_duration_ms
                    logger.info(
                        "STT completed: provider=%s model=%s bytes=%d duration_s=%s latency_ms=%.1f fallback=%s",
                        result.provider,
                        result.model,
                        validated.size_bytes,
                        result.audio_duration_seconds,
                        result.processing_duration_ms,
                        result.fallback_used,
                    )
                    return result
                except SpeechError as exc:
                    last_error = exc
                    if not self.settings.SPEECH_FALLBACK_ENABLED or exc.status_code == 400:
                        break
                    continue

            self._stats["stt_failures"] += 1
            raise last_error or SpeechError("No STT provider is currently available.", status_code=503)
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                logger.warning("Failed to remove ephemeral audio file.")

    def _prepare_tts_text(
        self,
        text: str,
        normalize_markdown: bool = True,
        skip_code_blocks: bool = True,
        skip_urls: bool = True,
        skip_citations: bool = True,
    ) -> str:
        raw = AudioValidator.validate_tts_text(text, max_length=self.settings.MAX_TTS_TEXT_LENGTH)
        if not normalize_markdown:
            return raw
        normalized = AudioValidator.normalize_markdown_for_speech(
            raw,
            skip_code_blocks=skip_code_blocks,
            skip_urls=skip_urls,
            skip_citations=skip_citations,
        )
        if not normalized:
            raise SpeechError("Text contains no speakable content after normalization.", status_code=400)
        return normalized

    def _cache_key(self, provider_id: str, voice: str | None, language: str | None, speed: float, text: str) -> str:
        digest = hashlib.sha256(
            f"{provider_id}|{voice or ''}|{language or ''}|{speed:.2f}|{text}".encode()
        ).hexdigest()
        return digest

    async def synthesize_text(
        self,
        text: str,
        provider_name: str | None = None,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        normalize_markdown: bool = True,
        skip_code_blocks: bool = True,
        skip_urls: bool = True,
        skip_citations: bool = True,
    ) -> SynthesisResult:
        """Validate, normalize Markdown, and synthesize speech with optional caching/fallback."""
        if not self.settings.TTS_ENABLED:
            raise SpeechError("Text-to-Speech is disabled by server configuration.", status_code=503)

        prepared_text = self._prepare_tts_text(
            text=text,
            normalize_markdown=normalize_markdown,
            skip_code_blocks=skip_code_blocks,
            skip_urls=skip_urls,
            skip_citations=skip_citations,
        )
        lang = self._validate_language(language)
        clamped_speed = max(0.5, min(2.0, float(speed)))
        requested_id = (provider_name or self.settings.TTS_PROVIDER).strip().lower()

        cache_k = self._cache_key(requested_id, voice, lang, clamped_speed, prepared_text)
        if self.settings.TTS_CACHE_ENABLED:
            with self._cache_lock:
                cached = self._tts_cache.get(cache_k)
                if cached is not None:
                    self._tts_cache.move_to_end(cache_k)
                    return SynthesisResult(
                        audio_bytes=cached.audio_bytes,
                        content_type=cached.content_type,
                        provider=cached.provider,
                        model=cached.model,
                        voice=cached.voice,
                        language=cached.language,
                        processing_duration_ms=0.0,
                        cached=True,
                    )

        self._stats["tts_requests"] += 1
        candidate_ids = [requested_id]
        if self.settings.SPEECH_FALLBACK_ENABLED and requested_id != "mock":
            for fallback_id in ("openai", "local"):
                if fallback_id not in candidate_ids:
                    candidate_ids.append(fallback_id)

        last_error: SpeechError | None = None
        for idx, cid in enumerate(candidate_ids):
            try:
                provider = SpeechProviderFactory.get_tts_provider(cid, self.settings)
                available, reason = provider.is_available()
                if not available:
                    last_error = SpeechError(
                        reason or f"TTS provider '{cid}' is unavailable.",
                        status_code=503,
                    )
                    continue

                result = await provider.synthesize(
                    text=prepared_text,
                    voice=voice,
                    language=lang,
                    speed=clamped_speed,
                    timeout_seconds=float(self.settings.SPEECH_TIMEOUT_SECONDS),
                )
                result.fallback_used = idx > 0

                if self.settings.TTS_CACHE_ENABLED:
                    with self._cache_lock:
                        self._tts_cache[cache_k] = result
                        self._tts_cache.move_to_end(cache_k)
                        while len(self._tts_cache) > _TTS_CACHE_MAX_ENTRIES:
                            self._tts_cache.popitem(last=False)

                telemetry = get_current_telemetry()
                if telemetry:
                    telemetry.speech_operation = "tts"
                    telemetry.speech_provider = result.provider
                    telemetry.audio_size_bytes = result.size_bytes
                    telemetry.speech_latency_ms = result.processing_duration_ms
                logger.info(
                    "TTS completed: provider=%s model=%s voice=%s bytes=%d latency_ms=%.1f fallback=%s",
                    result.provider,
                    result.model,
                    result.voice,
                    result.size_bytes,
                    result.processing_duration_ms,
                    result.fallback_used,
                )
                return result
            except SpeechError as exc:
                last_error = exc
                if not self.settings.SPEECH_FALLBACK_ENABLED or exc.status_code == 400:
                    break
                continue

        self._stats["tts_failures"] += 1
        raise last_error or SpeechError("No TTS provider is currently available.", status_code=503)

    async def stream_synthesis(
        self,
        text: str,
        provider_name: str | None = None,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        normalize_markdown: bool = True,
        skip_code_blocks: bool = True,
        skip_urls: bool = True,
        skip_citations: bool = True,
    ) -> tuple[AsyncIterator[bytes], str, str]:
        """Stream audio bytes from a TTS provider supporting streaming."""
        if not self.settings.TTS_ENABLED:
            raise SpeechError("Text-to-Speech is disabled by server configuration.", status_code=503)

        prepared_text = self._prepare_tts_text(
            text=text,
            normalize_markdown=normalize_markdown,
            skip_code_blocks=skip_code_blocks,
            skip_urls=skip_urls,
            skip_citations=skip_citations,
        )
        lang = self._validate_language(language)
        clamped_speed = max(0.5, min(2.0, float(speed)))
        requested_id = (provider_name or self.settings.TTS_PROVIDER).strip().lower()
        provider = SpeechProviderFactory.get_tts_provider(requested_id, self.settings)
        available, reason = provider.is_available()
        if not available:
            raise SpeechError(reason or f"TTS provider '{requested_id}' is unavailable.", status_code=503)

        self._stats["tts_requests"] += 1
        iterator, content_type = await provider.stream(
            text=prepared_text,
            voice=voice,
            language=lang,
            speed=clamped_speed,
            timeout_seconds=float(self.settings.SPEECH_TIMEOUT_SECONDS),
        )
        return iterator, content_type, provider.provider_id
