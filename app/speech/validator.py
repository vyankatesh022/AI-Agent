"""Audio file security validator and Markdown-to-speech text normalizer."""

import io
import re
import wave
from pathlib import Path

from app.speech.models import SpeechError, ValidatedAudio

ALLOWED_AUDIO_EXTENSIONS: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
}

ALLOWED_AUDIO_MIMES: set[str] = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/webm",
    "video/webm",  # MediaRecorder sometimes tags audio-only WebM as video/webm
    "audio/mp4",
    "audio/x-m4a",
    "audio/m4a",
    "audio/ogg",
    "audio/opus",
    "application/octet-stream",  # Fallback only when magic bytes strictly verify audio
}

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_URL_RE = re.compile(r"https?://\S+")
_CITATION_RE = re.compile(r"\[(?:S\d+|Source:[^\]]+)\]", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_LIST_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_)")
_WHITESPACE_RE = re.compile(r"\s+")


def _detect_magic_format(header: bytes) -> tuple[str, str, str] | None:
    """Inspect binary file signatures to prevent extension/MIME spoofing."""
    if len(header) < 4:
        return None
    # WAV (RIFF....WAVE)
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WAVE":
        return ("wav", "audio/wav", ".wav")
    # WebM / Matroska EBML
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return ("webm", "audio/webm", ".webm")
    # OGG / Opus
    if header.startswith(b"OggS"):
        return ("ogg", "audio/ogg", ".ogg")
    # MP3 (ID3 tag or MPEG frame sync)
    if header.startswith(b"ID3") or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return ("mp3", "audio/mpeg", ".mp3")
    # M4A / MP4 ISO BMFF (`ftyp` box at offset 4)
    if len(header) >= 12 and header[4:8] == b"ftyp":
        return ("m4a", "audio/mp4", ".m4a")
    return None


def _extract_wav_duration(content: bytes) -> float | None:
    """Deterministically compute duration in seconds for valid PCM WAV payloads."""
    try:
        with wave.open(io.BytesIO(content), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return round(frames / float(rate), 3)
    except Exception:
        return None
    return None


class AudioValidator:
    """Validates uploaded audio payloads and normalizes text for TTS synthesis."""

    @staticmethod
    def validate_audio(
        content: bytes,
        filename: str,
        content_type: str | None,
        max_size_mb: int = 25,
        max_duration_seconds: int = 120,
        reported_duration_seconds: float | None = None,
    ) -> ValidatedAudio:
        """Strictly validate audio size, format, magic bytes, and duration."""
        if not content:
            raise SpeechError("Uploaded audio file is empty.", status_code=400)

        max_bytes = max_size_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise SpeechError(
                f"Audio file exceeds maximum allowed size of {max_size_mb}MB.",
                status_code=413,
            )

        ext = Path(filename or "recording.webm").suffix.lower()
        if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
            raise SpeechError(
                f"Unsupported audio format '{ext}'. Supported formats: {allowed}",
                status_code=400,
            )

        mime = (content_type or "").split(";")[0].strip().lower()
        if mime and mime not in ALLOWED_AUDIO_MIMES:
            raise SpeechError(
                f"Unsupported audio MIME type '{mime}'.",
                status_code=400,
            )

        detected = _detect_magic_format(content[:32])
        if detected is None:
            raise SpeechError(
                "Invalid or corrupted audio file signature. Supported formats: WAV, MP3, WebM, M4A, OGG.",
                status_code=400,
            )

        fmt_name, canonical_mime, canonical_ext = detected

        # Compute exact WAV duration when possible; fall back to client-reported duration
        duration: float | None = (
            _extract_wav_duration(content) if fmt_name == "wav" else None
        )
        if duration is None and reported_duration_seconds is not None:
            if reported_duration_seconds < 0:
                raise SpeechError("Audio duration cannot be negative.", status_code=400)
            duration = round(float(reported_duration_seconds), 3)

        if duration is not None and duration > max_duration_seconds:
            raise SpeechError(
                f"Audio duration ({duration:.1f}s) exceeds maximum allowed limit of "
                f"{max_duration_seconds} seconds.",
                status_code=400,
            )

        return ValidatedAudio(
            format_name=fmt_name,
            mime_type=canonical_mime,
            extension=canonical_ext,
            size_bytes=len(content),
            duration_seconds=duration,
        )

    @staticmethod
    def validate_tts_text(text: str, max_length: int = 4000) -> str:
        """Validate TTS input length and ensure non-empty content."""
        if not text or not text.strip():
            raise SpeechError("Text to synthesize cannot be empty.", status_code=400)
        cleaned = text.strip()
        if len(cleaned) > max_length:
            raise SpeechError(
                f"Text exceeds maximum allowed TTS length of {max_length} characters.",
                status_code=400,
            )
        return cleaned

    @staticmethod
    def normalize_markdown_for_speech(
        text: str,
        skip_code_blocks: bool = True,
        skip_urls: bool = True,
        skip_citations: bool = True,
    ) -> str:
        """Strip Markdown syntax and noisy elements while preserving spoken meaning."""
        if not text:
            return ""

        out = text
        if skip_code_blocks:
            out = _FENCED_CODE_RE.sub(" Code block omitted. ", out)
        else:
            out = out.replace("```", " ")

        # Preserve link display text while removing target URL
        out = _MD_LINK_RE.sub(r"\1", out)
        if skip_urls:
            out = _URL_RE.sub("", out)
        if skip_citations:
            out = _CITATION_RE.sub("", out)

        out = _INLINE_CODE_RE.sub(r"\1", out)
        out = _MD_HEADING_RE.sub("", out)
        out = _MD_LIST_RE.sub("", out)
        out = _MD_EMPHASIS_RE.sub("", out)
        out = _WHITESPACE_RE.sub(" ", out).strip()
        return out
