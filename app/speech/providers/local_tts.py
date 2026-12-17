"""Optional local offline Text-to-Speech provider backed by pyttsx3."""

import asyncio
import logging
import os
import tempfile
import threading
import time

from app.speech.base import BaseTTSProvider
from app.speech.models import ProcessingMode, SpeechError, SynthesisResult, VoiceInfo

logger = logging.getLogger(__name__)


class LocalTTSProvider(BaseTTSProvider):
    """Offline TTS adapter using pyttsx3 (optional dependency), writing to ephemeral WAV."""

    _lock: threading.Lock = threading.Lock()

    def __init__(self, default_voice: str = "default") -> None:
        self._default_voice = default_voice

    @property
    def provider_id(self) -> str:
        return "local"

    @property
    def display_name(self) -> str:
        return "Local TTS (Offline pyttsx3)"

    @property
    def model_name(self) -> str:
        return "pyttsx3-system"

    @property
    def processing_mode(self) -> ProcessingMode:
        return "local"

    @property
    def supported_languages(self) -> list[str]:
        return ["en"]

    def list_voices(self) -> list[VoiceInfo]:
        available, _ = self.is_available()
        if not available:
            return []
        try:
            import pyttsx3

            with self._lock:
                engine = pyttsx3.init()
                voices = engine.getProperty("voices") or []
                return [
                    VoiceInfo(
                        id=str(v.id),
                        name=str(getattr(v, "name", v.id)),
                        provider=self.provider_id,
                        languages=self.supported_languages,
                    )
                    for v in voices
                ]
        except Exception:
            return [
                VoiceInfo(
                    id="default",
                    name="System Default Voice",
                    provider=self.provider_id,
                    languages=self.supported_languages,
                )
            ]

    def is_available(self) -> tuple[bool, str | None]:
        try:
            import pyttsx3  # noqa: F401
        except ImportError:
            return False, "Optional dependency 'pyttsx3' is not installed."
        return True, None

    def _run_sync(self, text: str, voice: str | None, speed: float) -> bytes:
        import pyttsx3

        fd, tmp_path = tempfile.mkstemp(prefix="tts_", suffix=".wav")
        os.close(fd)
        try:
            with self._lock:
                engine = pyttsx3.init()
                base_rate = int(engine.getProperty("rate") or 175)
                engine.setProperty("rate", max(80, min(360, int(base_rate * speed))))
                if voice and voice != "default":
                    try:
                        engine.setProperty("voice", voice)
                    except Exception:
                        pass
                engine.save_to_file(text, tmp_path)
                engine.runAndWait()
            with open(tmp_path, "rb") as f:
                return f.read()
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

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
            raise SpeechError(reason or "Local TTS unavailable.", status_code=503)

        start = time.perf_counter()
        try:
            audio_bytes = await asyncio.wait_for(
                asyncio.to_thread(self._run_sync, text, voice, float(speed)),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise SpeechError(
                f"Local TTS synthesis timed out after {timeout_seconds:.0f}s.",
                status_code=504,
            ) from exc
        except Exception as exc:
            logger.warning("Local TTS synthesis failed: %s", type(exc).__name__)
            raise SpeechError("Local speech synthesis failed.", status_code=500) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SynthesisResult(
            audio_bytes=audio_bytes,
            content_type="audio/wav",
            provider=self.provider_id,
            model=self.model_name,
            voice=voice or self._default_voice,
            language=language or "en",
            processing_duration_ms=round(elapsed_ms, 2),
        )
