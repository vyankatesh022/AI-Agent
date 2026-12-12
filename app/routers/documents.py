"""Document management and RAG retrieval endpoints with strict tenant isolation."""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.agent.agentic.runner import AgenticRAGRunner
from app.config import Settings, get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.documents.service import DocumentService
from app.llm.factory import LLMFactory
from app.models import Document, User
from app.observability import log_security_event
from app.rag.pipeline import RAGPipeline
from app.retrieval.hybrid import HybridRetriever
from app.schemas import (
    DocumentListResponse,
    DocumentResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from app.security import RateLimitChecker

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents & RAG"])


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF document for RAG",
    dependencies=[
        Depends(RateLimitChecker("upload", "RATE_LIMIT_UPLOAD_PER_MINUTE", "user"))
    ],
)
async def upload_document(
    file: Annotated[
        UploadFile,
        File(description="PDF document file to upload and index"),
    ],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DocumentResponse:
    """Validate, store, extract, chunk, embed, and index a PDF document.

    Enforces:
    - User ownership: Indexing and storage are scoped strictly to the caller.
    - File validation: Validates size, .pdf extension, magic bytes, and PDF structure.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename.",
        )

    # Read binary content
    try:
        content = await file.read()
    except Exception as exc:
        logger.error("Failed to read uploaded file: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not read uploaded file.",
        ) from exc

    service = DocumentService()
    try:
        document = service.process_and_store_document(
            db=db,
            user_id=current_user.id,
            file_bytes=content,
            original_filename=file.filename,
            content_type=file.content_type,
        )
        return DocumentResponse.model_validate(document)
    except ValueError as exc:
        logger.warning("Document ingestion rejected: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all documents owned by authenticated user",
)
def list_documents(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> DocumentListResponse:
    """Return all document records owned by the calling user."""
    service = DocumentService()
    docs = service.list_user_documents(db=db, user_id=current_user.id)
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in docs],
        total=len(docs),
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document metadata by ID",
)
def get_document(
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> DocumentResponse:
    """Fetch metadata for a single document owned by the calling user."""
    service = DocumentService()
    doc = service.get_user_document(
        db=db, user_id=current_user.id, document_id=document_id
    )
    if not doc:
        doc_any = db.query(Document).filter(Document.id == document_id).first()
        if doc_any and doc_any.user_id != current_user.id:
            log_security_event(
                event_type="UNAUTHORIZED_ACCESS_ATTEMPT",
                severity="WARNING",
                details={
                    "resource": "document",
                    "target_document_id": str(document_id),
                },
                user_id=str(current_user.id),
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return DocumentResponse.model_validate(doc)


@router.delete(
    "/{document_id}",
    summary="Delete a document and purge it from vector index",
)
def delete_document(
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict[str, str]:
    """Purge document from database, disk storage, and FAISS index."""
    service = DocumentService()
    deleted = service.delete_user_document(
        db=db, user_id=current_user.id, document_id=document_id
    )
    if not deleted:
        doc_any = db.query(Document).filter(Document.id == document_id).first()
        if doc_any and doc_any.user_id != current_user.id:
            log_security_event(
                event_type="UNAUTHORIZED_ACCESS_ATTEMPT",
                severity="WARNING",
                details={
                    "resource": "document",
                    "target_document_id": str(document_id),
                },
                user_id=str(current_user.id),
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return {
        "detail": "Document successfully deleted",
        "document_id": str(document_id),
    }


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="Perform a direct grounded RAG query over user documents",
    dependencies=[
        Depends(RateLimitChecker("rag_query", "RATE_LIMIT_AGENT_PER_MINUTE", "user"))
    ],
)
async def query_documents(
    payload: RAGQueryRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RAGQueryResponse:
    """Query user documents with two-stage hybrid retrieval, optional Agentic RAG, and citations."""
    target_provider = (payload.provider or settings.LLM_PROVIDER).strip().lower()
    if target_provider not in LLMFactory.SUPPORTED_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported provider '{payload.provider}'. "
                f"Allowed: {sorted(LLMFactory.SUPPORTED_PROVIDERS)}"
            ),
        )

    if payload.model:
        allowed = LLMFactory.ALLOWED_MODELS.get(target_provider, set())
        if payload.model not in allowed:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Unsupported model '{payload.model}'. Allowed: {sorted(allowed)}"
                ),
            )

    if payload.fusion_strategy and payload.fusion_strategy.lower() not in {"rrf", "weighted"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported fusion_strategy. Allowed: ['rrf', 'weighted']",
        )

    try:
        llm_provider = LLMFactory.create_provider(
            provider_name=target_provider,
            model_name=payload.model,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Language model provider is not properly configured.",
        ) from exc

    use_agentic = (
        payload.agentic_rag
        if payload.agentic_rag is not None
        else settings.AGENTIC_RAG_ENABLED
    )
    retriever = HybridRetriever(
        fusion_strategy=payload.fusion_strategy,
        rerank_enabled=payload.rerank,
        db_session=db,
    )

    if use_agentic:
        runner = AgenticRAGRunner(retriever=retriever)
        agentic_result = await runner.run(
            user_id=current_user.id,
            query=payload.query,
            llm_provider=llm_provider,
            top_k=payload.top_k,
            db=db,
            rerank=payload.rerank,
            fusion_strategy=payload.fusion_strategy,
        )
        return RAGQueryResponse(
            query=payload.query,
            response=agentic_result.response,
            citations=[c.to_dict() for c in agentic_result.citations],
            sources=[s.to_dict() for s in agentic_result.sources],
            retrieved_count=agentic_result.retrieved_count,
            retrieval_mode=agentic_result.retrieval_mode,
            provider=llm_provider.provider_name,
            model=llm_provider.model_name,
            retrieval_strategy=agentic_result.retrieval_strategy,
            retrieved_candidate_count=agentic_result.retrieved_candidate_count,
            reranked_candidate_count=agentic_result.reranked_candidate_count,
            retrieval_iterations=agentic_result.retrieval_iterations,
            grounding_status=agentic_result.grounding_status,
            relevance_scores=agentic_result.relevance_scores,
            execution_duration_ms=agentic_result.execution_duration_ms,
            execution_status=agentic_result.execution_status,
            status_steps=agentic_result.status_steps,
        )

    pipeline = RAGPipeline(retriever=retriever)
    result = await pipeline.run(
        user_id=current_user.id,
        query=payload.query,
        llm_provider=llm_provider,
        top_k=payload.top_k,
        db=db,
    )

    return RAGQueryResponse(
        query=payload.query,
        response=result.response,
        citations=[
            c.to_dict() if hasattr(c, "to_dict") else c for c in result.citations
        ],
        sources=[s.to_dict() for s in result.sources],
        retrieved_count=result.retrieved_count,
        retrieval_mode=result.retrieval_mode,
        provider=llm_provider.provider_name,
        model=llm_provider.model_name,
        retrieval_strategy="hybrid",
        retrieved_candidate_count=result.retrieved_count,
        reranked_candidate_count=result.retrieved_count,
        retrieval_iterations=1,
        grounding_status="grounded" if result.citations else "abstained",
        execution_status="completed",
    )
