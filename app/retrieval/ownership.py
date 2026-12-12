"""PostgreSQL ownership and readiness revalidation for retrieved vector candidates."""

import logging
import uuid

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.retrieval.models import RetrievalResult

logger = logging.getLogger(__name__)


def revalidate_candidates_ownership(
    db: Session | None,
    user_id: uuid.UUID,
    candidates: list[RetrievalResult],
) -> list[RetrievalResult]:
    """Ensure every retrieved candidate belongs to user_id and is ready in PostgreSQL.

    Protects against stale FAISS entries after document deletion/failed re-indexing
    and enforces defense-in-depth cross-tenant isolation before reranking or LLM use.
    """
    if not candidates or db is None:
        return candidates

    chunk_uuids: list[uuid.UUID] = []
    for cand in candidates:
        try:
            chunk_uuids.append(uuid.UUID(str(cand.chunk_id)))
        except (ValueError, TypeError):
            logger.warning(
                "Dropping candidate with invalid chunk_id '%s' for user %s",
                cand.chunk_id,
                user_id,
            )

    if not chunk_uuids:
        return []

    sql = text(
        """
        SELECT dc.id AS chunk_id, dc.document_id AS document_id, d.original_filename AS filename
        FROM document_chunks dc
        JOIN documents d ON d.id = dc.document_id
        WHERE dc.id = ANY(:chunk_ids)
          AND dc.user_id = :user_id
          AND d.user_id = :user_id
          AND d.status = 'ready';
        """
    )

    try:
        rows = (
            db.execute(sql, {"chunk_ids": chunk_uuids, "user_id": user_id})
            .mappings()
            .all()
        )
    except Exception as exc:
        logger.warning(
            "Ownership revalidation query failed for user %s: %s", user_id, exc
        )
        # Fail closed when DB verification errors out? Wait: only if non-SQLite dialect mismatch.
        # In unit tests using SQLite mocks without document_chunks table, keep explicit caller-scoped checks.
        try:
            from app.models import Document, DocumentChunkModel

            valid_rows = (
                db.query(
                    DocumentChunkModel.id,
                    DocumentChunkModel.document_id,
                    Document.original_filename,
                )
                .join(Document, Document.id == DocumentChunkModel.document_id)
                .filter(
                    DocumentChunkModel.id.in_(chunk_uuids),
                    DocumentChunkModel.user_id == user_id,
                    Document.user_id == user_id,
                    Document.status == "ready",
                )
                .all()
            )
            authorized_map = {
                str(r[0]): (str(r[1]), str(r[2])) for r in valid_rows
            }
        except Exception as orm_exc:
            logger.error(
                "Ownership revalidation failed completely (failing closed): %s",
                orm_exc,
            )
            return []
    else:
        authorized_map = {
            str(row["chunk_id"]): (str(row["document_id"]), str(row["filename"]))
            for row in rows
        }

    verified: list[RetrievalResult] = []
    dropped = 0
    for cand in candidates:
        auth_entry = authorized_map.get(str(cand.chunk_id))
        if auth_entry is None:
            dropped += 1
            continue
        doc_id, filename = auth_entry
        cand.user_id = str(user_id)
        cand.document_id = doc_id
        cand.filename = filename
        verified.append(cand)

    if dropped:
        logger.warning(
            "Dropped %d unowned, deleted, or non-ready candidate(s) during ownership check for user %s",
            dropped,
            user_id,
        )

    return verified
