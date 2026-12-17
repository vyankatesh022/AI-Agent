"""Deterministic offline mock STT/TTS providers for automated testing."""

import io
import struct
import time
import wave

from app.speech.base import BaseSTTProvider, BaseTTSProvider
from app.speech.models import (
    ProcessingMode,
    SpeechError,
    SynthesisResult,
    TranscriptionResult,
    VoiceInfo,
)


def _generate_silent_wav(duration_seconds: float = 0.25, sample_rate: int = 16000) -> bytes:
    """Generate a valid minimal PCM WAV byte payload."""
    frame_count = max(1, int(duration_seconds * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * frame_count)
    return buf.getvalue()


class MockSTTProvider(BaseSTTProvider):
    """Deterministic STT provider requiring no network or API credentials."""

    def __init__(
        self,
        transcript: str = "Mock transcribed message.",
        detected_language: str = "en",
        simulate_error: str | None = None,
    ) -> None:
        self.transcript = transcript
        self.detected_language = detected_language
        self.simulate_error = simulate_error
        self.call_count = 0

    @property
    def provider_id(self) -> str:
        return "mock"

    @property
    def display_name(self) -> str:
        return "Mock STT (Offline Test)"

    @property
    def model_name(self) -> str:
        return "mock-stt-v1"

    @property
    def processing_mode(self) -> ProcessingMode:
        return "mock"

    @property
    def supported_languages(self) -> list[str]:
        return ["auto", "en", "hi", "mr", "es", "fr", "de", "ja"]

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    async def transcribe(
        self,
        audio_path: str,
        mime_type: str,
        language: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> TranscriptionResult:
        start = time.perf_counter()
        self.call_count += 1
        if self.simulate_error:
            raise SpeechError(self.simulate_error, status_code=502)

        resolved_lang = (
            language if (language and language != "auto") else self.detected_language
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return TranscriptionResult(
            text=self.transcript,
            provider=self.provider_id,
            model=self.model_name,
            detected_language=resolved_lang,
            processing_duration_ms=round(elapsed_ms, 2),
        )


class MockTTSProvider(BaseTTSProvider):
    """Deterministic TTS provider returning a valid minimal WAV payload."""

    def __init__(self, simulate_error: str | None = None) -> None:
        self.simulate_error = simulate_error
        self.call_count = 0

    @property
    def provider_id(self) -> str:
        return "mock"

    @property
    def display_name(self) -> str:
        return "Mock TTS (Offline Test)"

    @property
    def model_name(self) -> str:
        return "mock-tts-v1"

    @property
    def processing_mode(self) -> ProcessingMode:
        return "mock"

    @property
    def supported_languages(self) -> list[str]:
        return ["en", "hi", "mr", "es", "fr", "de", "ja"]

    def list_voices(self) -> list[VoiceInfo]:
        return [
            VoiceInfo(
                id="mock-default",
                name="Mock Voice",
                provider=self.provider_id,
                languages=self.supported_languages,
                gender="neutral",
            )
        ]

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        timeout_seconds: float = 60.0,
    ) -> SynthesisResult:
        start = time.perf_counter()
        self.call_count += 1
        if self.simulate_error:
            raise SpeechError(self.simulate_error, status_code=502)

        wav_bytes = _generate_silent_wav(duration_seconds=0.25)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SynthesisResult(
            audio_bytes=wav_bytes,
            content_type="audio/wav",
            provider=self.provider_id,
            model=self.model_name,
            voice=voice or "mock-default",
            language=language or "en",
            processing_duration_ms=round(elapsed_ms, 2),
        )
