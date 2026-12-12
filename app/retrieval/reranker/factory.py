"""Factory for resolving, registering, and caching reranking providers."""

import logging
import threading
from typing import ClassVar

from app.config import Settings, get_settings
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.reranker.cross_encoder import CrossEncoderReranker
from app.retrieval.reranker.mock import MockReranker

logger = logging.getLogger(__name__)


class RerankerFactory:
    """Thread-safe factory resolving configured or registered reranker instances."""

    SUPPORTED_PROVIDERS: ClassVar[set[str]] = {"cross_encoder", "mock", "none"}
    _custom_rerankers: ClassVar[dict[str, BaseReranker]] = {}
    _instance_cache: ClassVar[dict[tuple[object, ...], BaseReranker]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def register_reranker(cls, name: str, reranker: BaseReranker) -> None:
        """Register a custom or test reranker provider."""
        with cls._lock:
            cls._custom_rerankers[name.strip().lower()] = reranker

    @classmethod
    def clear_custom_rerankers(cls) -> None:
        """Clear custom registered rerankers and cached instances."""
        with cls._lock:
            cls._custom_rerankers.clear()
            cls._instance_cache.clear()

    @classmethod
    def create_reranker(
        cls,
        provider_name: str | None = None,
        model_name: str | None = None,
        settings: Settings | None = None,
    ) -> BaseReranker | None:
        """Create or return a cached reranker provider instance.

        Returns None when reranking is disabled or provider is 'none'.
        """
        app_settings = settings or get_settings()
        if not app_settings.RERANKER_ENABLED and provider_name is None:
            return None

        selected = (provider_name or app_settings.RERANKER_PROVIDER).strip().lower()
        if selected == "none":
            return None

        with cls._lock:
            if selected in cls._custom_rerankers:
                return cls._custom_rerankers[selected]

        if selected not in cls.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported RERANKER_PROVIDER '{selected}'. "
                f"Supported providers: {', '.join(sorted(cls.SUPPORTED_PROVIDERS))}"
            )

        selected_model = model_name or app_settings.RERANKER_MODEL
        cache_key = (
            selected,
            selected_model,
            app_settings.RERANKER_DEVICE,
            app_settings.RERANKER_BATCH_SIZE,
            app_settings.RERANKER_TIMEOUT_SECONDS,
            app_settings.RERANKER_MIN_RELEVANCE_SCORE,
            app_settings.RERANKER_FALLBACK_ON_ERROR,
        )

        with cls._lock:
            if cache_key in cls._instance_cache:
                return cls._instance_cache[cache_key]

            instance: BaseReranker
            if selected == "cross_encoder":
                instance = CrossEncoderReranker(
                    model_name=selected_model,
                    device=app_settings.RERANKER_DEVICE,
                    batch_size=app_settings.RERANKER_BATCH_SIZE,
                    timeout_seconds=app_settings.RERANKER_TIMEOUT_SECONDS,
                    min_score=app_settings.RERANKER_MIN_RELEVANCE_SCORE,
                    fallback_on_error=app_settings.RERANKER_FALLBACK_ON_ERROR,
                )
            elif selected == "mock":
                instance = MockReranker(
                    model_name=model_name or "mock-lexical-reranker-v1",
                    min_score=app_settings.RERANKER_MIN_RELEVANCE_SCORE
                    if app_settings.RERANKER_MIN_RELEVANCE_SCORE is not None
                    else 0.05,
                    fallback_on_error=app_settings.RERANKER_FALLBACK_ON_ERROR,
                    batch_size=app_settings.RERANKER_BATCH_SIZE,
                )
            else:
                raise ValueError(f"Unhandled reranker provider: {selected}")

            cls._instance_cache[cache_key] = instance
            return instance
