"""Modular multilingual Speech-to-Text and Text-to-Speech subsystem."""

from app.speech.base import BaseSTTProvider, BaseTTSProvider
from app.speech.factory import SpeechProviderFactory
from app.speech.models import (
    SUPPORTED_LANGUAGES,
    ProviderCapability,
    SpeechError,
    SynthesisResult,
    TranscriptionResult,
    VoiceInfo,
)
from app.speech.service import SpeechService
from app.speech.validator import AudioValidator

__all__ = [
    "SUPPORTED_LANGUAGES",
    "AudioValidator",
    "BaseSTTProvider",
    "BaseTTSProvider",
    "ProviderCapability",
    "SpeechError",
    "SpeechProviderFactory",
    "SpeechService",
    "SynthesisResult",
    "TranscriptionResult",
    "VoiceInfo",
]
