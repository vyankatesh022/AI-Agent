"""Authenticated Speech-to-Text and Text-to-Speech API endpoints."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from app.config import Settings, get_settings
from app.dependencies import get_current_user
from app.models import User
from app.schemas import (
    SpeechProvidersResponse,
    SpeechSynthesizeRequest,
    SpeechTranscribeResponse,
    SpeechVoicesResponse,
)
from app.security import RateLimitChecker
from app.speech.factory import SpeechProviderFactory
from app.speech.models import SUPPORTED_LANGUAGES, SpeechError
from app.speech.service import SpeechService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/speech", tags=["Speech (STT & TTS)"])


@router.get(
    "/providers",
    response_model=SpeechProvidersResponse,
    summary="List available STT and TTS providers and limits",
)
def get_speech_providers(
    current_user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SpeechProvidersResponse:
    """Return configured STT and TTS provider capabilities without exposing secrets."""
    _ = current_user
    stt_caps = [c.to_dict() for c in SpeechProviderFactory.list_stt_capabilities(settings)]
    tts_caps = [c.to_dict() for c in SpeechProviderFactory.list_tts_capabilities(settings)]
    return SpeechProvidersResponse(
        stt_enabled=settings.STT_ENABLED,
        tts_enabled=settings.TTS_ENABLED,
        default_stt_provider=settings.STT_PROVIDER,
        default_tts_provider=settings.TTS_PROVIDER,
        default_voice=settings.TTS_DEFAULT_VOICE,
        default_language=settings.SPEECH_DEFAULT_LANGUAGE,
        max_audio_size_mb=settings.MAX_AUDIO_SIZE_MB,
        max_audio_duration_seconds=settings.MAX_AUDIO_DURATION_SECONDS,
        auto_voice_response=settings.AUTO_VOICE_RESPONSE,
        stt_providers=stt_caps,
        tts_providers=tts_caps,
    )


@router.get(
    "/voices",
    response_model=SpeechVoicesResponse,
    summary="List supported voices and languages per available TTS provider",
)
def get_speech_voices(
    current_user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SpeechVoicesResponse:
    """Return voices and languages strictly matching available provider capabilities."""
    _ = current_user
    voices_by_provider = {
        pid: [v.to_dict() for v in voice_list]
        for pid, voice_list in SpeechProviderFactory.list_voices(settings).items()
    }
    languages = [
        {"code": info["code"], "label": info["label"], "bcp47": info["bcp47"]}
        for info in SUPPORTED_LANGUAGES.values()
    ]
    return SpeechVoicesResponse(languages=languages, voices=voices_by_provider)


@router.post(
    "/transcribe",
    response_model=SpeechTranscribeResponse,
    summary="Transcribe uploaded audio into editable text",
    dependencies=[
        Depends(RateLimitChecker("stt", "RATE_LIMIT_STT_PER_MINUTE", "user"))
    ],
)
async def transcribe_audio(
    file: Annotated[UploadFile, File(description="Audio file (WAV, MP3, WebM, M4A, OGG)")],
    current_user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
    language: Annotated[str | None, Form(description="Optional ISO language code or 'auto'")] = None,
    provider: Annotated[str | None, Form(description="Optional STT provider override")] = None,
    duration_seconds: Annotated[
        float | None,
        Form(description="Optional client-measured recording duration in seconds"),
    ] = None,
) -> SpeechTranscribeResponse:
    """Validate, transcribe via ephemeral temp storage, and immediately delete uploaded audio."""
    _ = current_user
    try:
        content = await file.read()
    except Exception as exc:
        logger.warning("Failed reading uploaded audio stream: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not read uploaded audio file.",
        ) from exc

    service = SpeechService(settings=settings)
    try:
        result = await service.transcribe_bytes(
            content=content,
            filename=file.filename or "recording.webm",
            content_type=file.content_type,
            provider_name=provider,
            language=language,
            reported_duration_seconds=duration_seconds,
        )
    except SpeechError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return SpeechTranscribeResponse(
        text=result.text,
        detected_language=result.detected_language,
        audio_duration_seconds=result.audio_duration_seconds,
        provider=result.provider,
        model=result.model,
        processing_duration_ms=result.processing_duration_ms,
        fallback_used=result.fallback_used,
    )


@router.post(
    "/synthesize",
    summary="Convert assistant response text into playable audio",
    dependencies=[
        Depends(RateLimitChecker("tts", "RATE_LIMIT_TTS_PER_MINUTE", "user"))
    ],
)
async def synthesize_speech(
    payload: SpeechSynthesizeRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Synthesize text into audio bytes or stream chunks when supported."""
    _ = current_user
    service = SpeechService(settings=settings)
    try:
        if payload.stream:
            iterator, content_type, provider_id = await service.stream_synthesis(
                text=payload.text,
                provider_name=payload.provider,
                voice=payload.voice,
                language=payload.language,
                speed=payload.speed,
                normalize_markdown=payload.normalize_markdown,
                skip_code_blocks=payload.skip_code_blocks,
                skip_urls=payload.skip_urls,
                skip_citations=payload.skip_citations,
            )
            return StreamingResponse(
                iterator,
                media_type=content_type,
                headers={
                    "X-Speech-Provider": provider_id,
                    "Cache-Control": "no-store",
                },
            )

        result = await service.synthesize_text(
            text=payload.text,
            provider_name=payload.provider,
            voice=payload.voice,
            language=payload.language,
            speed=payload.speed,
            normalize_markdown=payload.normalize_markdown,
            skip_code_blocks=payload.skip_code_blocks,
            skip_urls=payload.skip_urls,
            skip_citations=payload.skip_citations,
        )
    except SpeechError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return Response(
        content=result.audio_bytes,
        media_type=result.content_type,
        headers={
            "X-Speech-Provider": result.provider,
            "X-Speech-Model": result.model,
            "X-Speech-Voice": result.voice,
            "X-Speech-Cached": "true" if result.cached else "false",
            "X-Speech-Fallback": "true" if result.fallback_used else "false",
            "Cache-Control": "no-store",
        },
    )
