"""Provider factory and registry for Speech-to-Text and Text-to-Speech adapters."""

import threading
from typing import ClassVar

from app.config import Settings, get_settings
from app.speech.base import BaseSTTProvider, BaseTTSProvider
from app.speech.models import ProviderCapability, SpeechError, VoiceInfo
from app.speech.providers.local_tts import LocalTTSProvider
from app.speech.providers.mock import MockSTTProvider, MockTTSProvider
from app.speech.providers.openai_stt import OpenAISTTProvider
from app.speech.providers.openai_tts import OpenAITTSProvider
from app.speech.providers.whisper_stt import WhisperSTTProvider


class SpeechProviderFactory:
    """Thread-safe registry resolving, caching, and inspecting STT/TTS providers."""

    _custom_stt: ClassVar[dict[str, BaseSTTProvider]] = {}
    _custom_tts: ClassVar[dict[str, BaseTTSProvider]] = {}
    _stt_cache: ClassVar[dict[tuple[object, ...], BaseSTTProvider]] = {}
    _tts_cache: ClassVar[dict[tuple[object, ...], BaseTTSProvider]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def register_stt(cls, name: str, provider: BaseSTTProvider) -> None:
        with cls._lock:
            cls._custom_stt[name.strip().lower()] = provider

    @classmethod
    def register_tts(cls, name: str, provider: BaseTTSProvider) -> None:
        with cls._lock:
            cls._custom_tts[name.strip().lower()] = provider

    @classmethod
    def clear_overrides(cls) -> None:
        with cls._lock:
            cls._custom_stt.clear()
            cls._custom_tts.clear()
            cls._stt_cache.clear()
            cls._tts_cache.clear()

    @classmethod
    def get_stt_provider(
        cls,
        provider_name: str | None = None,
        settings: Settings | None = None,
    ) -> BaseSTTProvider:
        app_settings = settings or get_settings()
        selected = (provider_name or app_settings.STT_PROVIDER).strip().lower()
        if selected == "browser":
            raise SpeechError(
                "Browser Web Speech API runs directly in the browser and does not require /speech/transcribe.",
                status_code=400,
            )

        with cls._lock:
            if selected in cls._custom_stt:
                return cls._custom_stt[selected]

            key = (
                selected,
                app_settings.STT_MODEL,
                bool(app_settings.OPENAI_API_KEY),
                app_settings.WHISPER_DEVICE,
                app_settings.WHISPER_COMPUTE_TYPE,
            )
            if key in cls._stt_cache:
                return cls._stt_cache[key]

            provider: BaseSTTProvider
            if selected == "openai":
                provider = OpenAISTTProvider(
                    api_key=app_settings.OPENAI_API_KEY,
                    model_name=app_settings.STT_MODEL,
                )
            elif selected == "whisper":
                provider = WhisperSTTProvider(
                    model_name=app_settings.STT_MODEL,
                    device=app_settings.WHISPER_DEVICE,
                    compute_type=app_settings.WHISPER_COMPUTE_TYPE,
                )
            elif selected == "mock":
                provider = MockSTTProvider()
            else:
                raise SpeechError(
                    f"Unsupported STT provider '{selected}'. Allowed: browser, openai, whisper, mock.",
                    status_code=400,
                )

            cls._stt_cache[key] = provider
            return provider

    @classmethod
    def get_tts_provider(
        cls,
        provider_name: str | None = None,
        settings: Settings | None = None,
    ) -> BaseTTSProvider:
        app_settings = settings or get_settings()
        selected = (provider_name or app_settings.TTS_PROVIDER).strip().lower()
        if selected == "browser":
            raise SpeechError(
                "Browser Speech Synthesis API runs directly in the browser and does not require /speech/synthesize.",
                status_code=400,
            )

        with cls._lock:
            if selected in cls._custom_tts:
                return cls._custom_tts[selected]

            key = (
                selected,
                app_settings.TTS_MODEL,
                app_settings.TTS_DEFAULT_VOICE,
                bool(app_settings.OPENAI_API_KEY),
            )
            if key in cls._tts_cache:
                return cls._tts_cache[key]

            provider: BaseTTSProvider
            if selected == "openai":
                provider = OpenAITTSProvider(
                    api_key=app_settings.OPENAI_API_KEY,
                    model_name=app_settings.TTS_MODEL,
                    default_voice=app_settings.TTS_DEFAULT_VOICE,
                )
            elif selected == "local":
                provider = LocalTTSProvider(default_voice=app_settings.TTS_DEFAULT_VOICE)
            elif selected == "mock":
                provider = MockTTSProvider()
            else:
                raise SpeechError(
                    f"Unsupported TTS provider '{selected}'. Allowed: browser, openai, local, mock.",
                    status_code=400,
                )

            cls._tts_cache[key] = provider
            return provider

    @classmethod
    def list_stt_capabilities(cls, settings: Settings | None = None) -> list[ProviderCapability]:
        app_settings = settings or get_settings()
        caps: list[ProviderCapability] = [
            ProviderCapability(
                id="browser",
                name="Browser Web Speech API",
                kind="stt",
                processing_mode="browser",
                available=True,
                configured=True,
                model="browser-native",
                supported_languages=["auto", "en", "hi", "mr", "es", "fr", "de", "ja"],
                supports_language_detection=False,
                supports_streaming=True,
            )
        ]
        for pid in ("openai", "whisper"):
            caps.append(cls.get_stt_provider(pid, app_settings).capability())
        with cls._lock:
            for pid, custom in cls._custom_stt.items():
                if pid not in {"openai", "whisper"}:
                    caps.append(custom.capability())
        return caps

    @classmethod
    def list_tts_capabilities(cls, settings: Settings | None = None) -> list[ProviderCapability]:
        app_settings = settings or get_settings()
        caps: list[ProviderCapability] = [
            ProviderCapability(
                id="browser",
                name="Browser Speech Synthesis",
                kind="tts",
                processing_mode="browser",
                available=True,
                configured=True,
                model="browser-native",
                supported_languages=["en", "hi", "mr", "es", "fr", "de", "ja"],
                supports_language_detection=False,
                supports_streaming=True,
            )
        ]
        for pid in ("openai", "local"):
            caps.append(cls.get_tts_provider(pid, app_settings).capability())
        with cls._lock:
            for pid, custom in cls._custom_tts.items():
                if pid not in {"openai", "local"}:
                    caps.append(custom.capability())
        return caps

    @classmethod
    def list_voices(cls, settings: Settings | None = None) -> dict[str, list[VoiceInfo]]:
        app_settings = settings or get_settings()
        result: dict[str, list[VoiceInfo]] = {}
        for pid in ("openai", "local"):
            prov = cls.get_tts_provider(pid, app_settings)
            avail, _ = prov.is_available()
            result[pid] = prov.list_voices() if avail else []
        with cls._lock:
            for pid, custom in cls._custom_tts.items():
                result[pid] = custom.list_voices()
        return result
