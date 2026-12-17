"""Comprehensive deterministic tests for multilingual STT/TTS voice features."""

import asyncio
import io
import os
import struct
import wave

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.security.rate_limit import limiter
from app.speech.factory import SpeechProviderFactory
from app.speech.models import SpeechError
from app.speech.providers.mock import MockSTTProvider, MockTTSProvider
from app.speech.service import SpeechService
from app.speech.validator import AudioValidator


def _make_wav(duration_seconds: float = 0.5, sample_rate: int = 8000) -> bytes:
    frames = max(1, int(duration_seconds * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * frames)
    return buf.getvalue()


def _test_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "SECRET_KEY": "s" * 32,
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/test",
        "STT_ENABLED": True,
        "TTS_ENABLED": True,
        "STT_PROVIDER": "mock",
        "TTS_PROVIDER": "mock",
        "MAX_AUDIO_SIZE_MB": 2,
        "MAX_AUDIO_DURATION_SECONDS": 5,
        "MAX_TTS_TEXT_LENGTH": 500,
        "TTS_CACHE_ENABLED": True,
        "SPEECH_FALLBACK_ENABLED": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_audio_validator_accepts_valid_wav_mp3_webm_m4a() -> None:
    wav_info = AudioValidator.validate_audio(_make_wav(0.5), "clip.wav", "audio/wav")
    assert wav_info.format_name == "wav"
    assert wav_info.duration_seconds is not None and 0.4 < wav_info.duration_seconds < 0.6

    mp3_info = AudioValidator.validate_audio(b"ID3\x03\x00\x00\x00\x00\x00\x00data", "clip.mp3", "audio/mpeg")
    assert mp3_info.format_name == "mp3"

    webm_info = AudioValidator.validate_audio(b"\x1a\x45\xdf\xa3" + b"\x00" * 16, "clip.webm", "audio/webm")
    assert webm_info.format_name == "webm"

    m4a_info = AudioValidator.validate_audio(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00", "clip.m4a", "audio/mp4")
    assert m4a_info.format_name == "m4a"


def test_audio_validator_rejects_invalid_spoofed_oversized_and_long_audio() -> None:
    with pytest.raises(SpeechError, match="Unsupported audio format"):
        AudioValidator.validate_audio(b"not-audio", "malware.exe", "application/octet-stream")

    with pytest.raises(SpeechError, match="signature"):
        AudioValidator.validate_audio(b"fake wav header content", "fake.wav", "audio/wav")

    with pytest.raises(SpeechError, match="maximum allowed size"):
        AudioValidator.validate_audio(_make_wav(0.2), "big.wav", "audio/wav", max_size_mb=0)

    with pytest.raises(SpeechError, match="duration"):
        AudioValidator.validate_audio(_make_wav(3.0), "long.wav", "audio/wav", max_duration_seconds=1)


def test_markdown_normalization_for_speech() -> None:
    raw = (
        "# Heading\n"
        "See the [policy guide](https://example.com/very/long/url) for details [S1].\n"
        "```python\nprint('secret code')\n```\n"
        "Plain URL https://example.org/skip and **bold** text."
    )
    spoken = AudioValidator.normalize_markdown_for_speech(
        raw, skip_code_blocks=True, skip_urls=True, skip_citations=True
    )
    assert "policy guide" in spoken
    assert "https://" not in spoken
    assert "[S1]" not in spoken
    assert "secret code" not in spoken
    assert "Code block omitted" in spoken
    assert "bold" in spoken and "**" not in spoken


def test_transcribe_success_and_temp_file_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    SpeechProviderFactory.clear_overrides()
    seen_paths: list[str] = []
    mock_stt = MockSTTProvider(transcript="नमस्ते दुनिया", detected_language="hi")
    orig_transcribe = mock_stt.transcribe

    async def _tracking_transcribe(audio_path: str, mime_type: str, language: str | None = None, timeout_seconds: float = 60.0):
        seen_paths.append(audio_path)
        assert os.path.exists(audio_path)
        return await orig_transcribe(audio_path, mime_type, language, timeout_seconds)

    monkeypatch.setattr(mock_stt, "transcribe", _tracking_transcribe)
    SpeechProviderFactory.register_stt("mock", mock_stt)

    service = SpeechService(settings=_test_settings())
    result = asyncio.run(
        service.transcribe_bytes(_make_wav(0.5), "voice.wav", "audio/wav", language="hi")
    )
    assert result.text == "नमस्ते दुनिया"
    assert result.detected_language == "hi"
    assert len(seen_paths) == 1
    assert not os.path.exists(seen_paths[0]), "Temporary audio file must be deleted after transcription"
    SpeechProviderFactory.clear_overrides()


def test_transcribe_rejects_unsupported_language() -> None:
    service = SpeechService(settings=_test_settings())
    with pytest.raises(SpeechError, match="Unsupported language"):
        asyncio.run(service.transcribe_bytes(_make_wav(0.3), "v.wav", "audio/wav", language="zz"))


def test_synthesize_success_caching_and_text_limit() -> None:
    SpeechProviderFactory.clear_overrides()
    SpeechService.clear_cache()
    mock_tts = MockTTSProvider()
    SpeechProviderFactory.register_tts("mock", mock_tts)

    service = SpeechService(settings=_test_settings())
    r1 = asyncio.run(service.synthesize_text("Hello **world**! [S1]", language="en", speed=1.1))
    r2 = asyncio.run(service.synthesize_text("Hello **world**! [S1]", language="en", speed=1.1))
    assert r1.audio_bytes.startswith(b"RIFF")
    assert r1.cached is False
    assert r2.cached is True
    assert mock_tts.call_count == 1

    with pytest.raises(SpeechError, match="maximum allowed TTS length"):
        asyncio.run(service.synthesize_text("a" * 600))
    SpeechProviderFactory.clear_overrides()
    SpeechService.clear_cache()


def test_speech_provider_fallback_on_failure() -> None:
    SpeechProviderFactory.clear_overrides()
    failing = MockSTTProvider(simulate_error="primary down")
    backup = MockSTTProvider(transcript="Fallback transcript")
    SpeechProviderFactory.register_stt("openai", failing)
    SpeechProviderFactory.register_stt("whisper", backup)

    service = SpeechService(
        settings=_test_settings(STT_PROVIDER="openai", SPEECH_FALLBACK_ENABLED=True)
    )
    res = asyncio.run(service.transcribe_bytes(_make_wav(0.3), "clip.wav", "audio/wav"))
    assert res.text == "Fallback transcript"
    assert res.fallback_used is True
    SpeechProviderFactory.clear_overrides()


def test_speech_endpoints_require_authentication(client: TestClient) -> None:
    assert client.get("/speech/providers").status_code == 401
    assert client.get("/speech/voices").status_code == 401
    assert client.post("/speech/synthesize", json={"text": "hi"}).status_code == 401
    assert client.post(
        "/speech/transcribe",
        files={"file": ("clip.wav", _make_wav(0.3), "audio/wav")},
    ).status_code == 401


def test_speech_rate_limiter_enforces_quota() -> None:
    limiter.clear()
    for _ in range(10):
        allowed, _ = limiter.is_allowed("stt:user-1", limit=10, window_seconds=60)
        assert allowed is True
    allowed, retry = limiter.is_allowed("stt:user-1", limit=10, window_seconds=60)
    assert allowed is False
    assert retry >= 1
    limiter.clear()
