"""PostgreSQL tables.

Every row under User belongs to one user, through Repository, and is deleted
with that user. Access functions in app/db/access.py are how other code reads
these rows. This module has no status transitions and no search ranking.

The embedding column has no fixed length: each repository records its own
model and dimension. There is no approximate vector index.
"""

import uuid
from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.schema import Computed

# A generated column cannot read File.path, so CodeChunk stores its own copy.
# Slashes and dots become spaces: the simple configuration indexes words, not
# file-path tokens, so uniqpath/widget.py would otherwise be invisible.
SEARCH_VECTOR_SQL = (
    "to_tsvector('simple', "
    "coalesce(text, '') || ' ' || coalesce(identifiers, '') || ' ' || "
    "coalesce(symbol_name, '') || ' ' || coalesce(section_title, '') || ' ' || "
    "replace(replace(coalesce(path, ''), '/', ' '), '.', ' '))"
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"
    __table_args__ = (UniqueConstraint("email", name="uq_user_email"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


class Repository(Base):
    __tablename__ = "repository"
    __table_args__ = (
        CheckConstraint(
            "source_kind IN ('github', 'documentation')",
            name="ck_repository_source_kind",
        ),
        CheckConstraint(
            "status IN ('pending', 'indexing', 'ready', 'failed')",
            name="ck_repository_status",
        ),
        Index("ix_repository_owner_id", "owner_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("user.id", ondelete="CASCADE")
    )
    source_kind: Mapped[str] = mapped_column(String(32))
    origin: Mapped[str] = mapped_column(String(1024))
    requested_ref: Mapped[str] = mapped_column(String(256), default="")
    commit_sha: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(
        String(32), default="pending", server_default="pending"
    )
    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)
    embedding_model: Mapped[str | None] = mapped_column(String(128))
    embedding_dims: Mapped[int | None] = mapped_column(Integer)
    repo_map: Mapped[str | None] = mapped_column(Text)
    file_count: Mapped[int | None] = mapped_column(Integer)
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    indexed_bytes: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class SourceUpload(Base):
    """Bytes of one documentation upload. GitHub sources have no row here."""

    __tablename__ = "source_upload"

    repository_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("repository.id", ondelete="CASCADE"), primary_key=True
    )
    filename: Mapped[str] = mapped_column(String(1024))
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


class IndexJob(Base):
    __tablename__ = "index_job"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_index_job_status",
        ),
        CheckConstraint(
            "stage IS NULL OR stage IN "
            "('fetch', 'extract', 'filter', 'chunk', 'embed', 'map', 'done')",
            name="ck_index_job_stage",
        ),
        Index("ix_index_job_repository_id", "repository_id"),
        Index("ix_index_job_status_created_at", "status", "created_at"),
        Index(
            "uq_index_job_one_active",
            "repository_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    repository_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("repository.id", ondelete="CASCADE")
    )
    attempt: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(
        String(32), default="queued", server_default="queued"
    )
    stage: Mapped[str | None] = mapped_column(String(32))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    files_seen: Mapped[int | None] = mapped_column(Integer)
    files_kept: Mapped[int | None] = mapped_column(Integer)
    files_skipped: Mapped[dict[str, int]] = mapped_column(JSONB, default=dict)
    secrets_redacted: Mapped[int | None] = mapped_column(Integer)
    tokens_embedded: Mapped[int | None] = mapped_column(Integer)
    embedding_cost_usd: Mapped[float | None] = mapped_column(Numeric(14, 6))
    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)
    retryable: Mapped[bool | None]
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


class File(Base):
    __tablename__ = "file"
    __table_args__ = (
        CheckConstraint(
            "file_kind IN ('code', 'documentation')",
            name="ck_file_kind",
        ),
        UniqueConstraint("repository_id", "path", name="uq_file_repository_path"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    repository_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("repository.id", ondelete="CASCADE")
    )
    path: Mapped[str] = mapped_column(Text)
    file_kind: Mapped[str] = mapped_column(String(32))
    language: Mapped[str] = mapped_column(String(64))
    text: Mapped[str] = mapped_column(Text)
    byte_size: Mapped[int] = mapped_column(Integer)
    line_count: Mapped[int] = mapped_column(Integer)
    redaction_count: Mapped[int] = mapped_column(Integer)


class CodeChunk(Base):
    __tablename__ = "code_chunk"
    __table_args__ = (
        CheckConstraint(
            "chunk_kind IN ('code', 'documentation')",
            name="ck_code_chunk_kind",
        ),
        Index("ix_code_chunk_repository_id", "repository_id"),
        Index("ix_code_chunk_file_id", "file_id"),
        Index("ix_code_chunk_search_tsv", "search_tsv", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    repository_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("repository.id", ondelete="CASCADE")
    )
    file_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("file.id", ondelete="CASCADE")
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    chunk_kind: Mapped[str] = mapped_column(String(32))
    symbol_name: Mapped[str | None] = mapped_column(String(512))
    symbol_kind: Mapped[str | None] = mapped_column(String(32))
    section_title: Mapped[str | None] = mapped_column(Text)
    start_line: Mapped[int] = mapped_column(Integer)
    end_line: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    identifiers: Mapped[str] = mapped_column(Text, default="")
    # Copy of File.path, included in the generated search column.
    path: Mapped[str] = mapped_column(Text)
    search_tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed(SEARCH_VECTOR_SQL, persisted=True)
    )
    embedding: Mapped[list[float] | None] = mapped_column(Vector())


class Query(Base):
    __tablename__ = "query"
    __table_args__ = (
        CheckConstraint("origin IN ('user', 'eval')", name="ck_query_origin"),
        CheckConstraint(
            "retrieval_mode IS NULL OR retrieval_mode IN ('general', 'scoped')",
            name="ck_query_retrieval_mode",
        ),
        CheckConstraint(
            "status IN ('running', 'answered', 'insufficient', 'failed')",
            name="ck_query_status",
        ),
        CheckConstraint(
            "insufficient_reason IS NULL OR insufficient_reason IN "
            "('gate', 'model', 'no_valid_citation')",
            name="ck_query_insufficient_reason",
        ),
        Index("ix_query_repository_id", "repository_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    repository_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("repository.id", ondelete="CASCADE")
    )
    origin: Mapped[str] = mapped_column(String(16))
    question: Mapped[str] = mapped_column(Text)
    target_path: Mapped[str | None] = mapped_column(Text)
    target_start_line: Mapped[int | None] = mapped_column(Integer)
    target_end_line: Mapped[int | None] = mapped_column(Integer)
    retrieval_mode: Mapped[str | None] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(
        String(32), default="running", server_default="running"
    )
    insufficient_reason: Mapped[str | None] = mapped_column(String(32))
    answer: Mapped[str | None] = mapped_column(Text)
    prompt_version: Mapped[str | None] = mapped_column(String(64))
    llm_model: Mapped[str | None] = mapped_column(String(128))
    embedding_model: Mapped[str | None] = mapped_column(String(128))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Numeric(14, 6))
    first_token_ms: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class QueryContext(Base):
    __tablename__ = "query_context"
    __table_args__ = (Index("ix_query_context_chunk_id", "chunk_id"),)

    query_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("query.id", ondelete="CASCADE"), primary_key=True
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("code_chunk.id", ondelete="CASCADE"), primary_key=True
    )
    semantic_rank: Mapped[int | None] = mapped_column(Integer)
    semantic_distance: Mapped[float | None]
    lexical_rank: Mapped[int | None] = mapped_column(Integer)
    lexical_score: Mapped[float | None]
    fused_rank: Mapped[int] = mapped_column(Integer)
    sent_to_model: Mapped[bool]
    label: Mapped[str | None] = mapped_column(String(16))


class Citation(Base):
    __tablename__ = "citation"
    __table_args__ = (
        CheckConstraint("kind IN ('span', 'map')", name="ck_citation_kind"),
        Index("ix_citation_chunk_id", "chunk_id"),
    )

    query_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("query.id", ondelete="CASCADE"), primary_key=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True)
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("code_chunk.id", ondelete="CASCADE")
    )
    kind: Mapped[str] = mapped_column(String(16))
    start_line: Mapped[int | None] = mapped_column(Integer)
    end_line: Mapped[int | None] = mapped_column(Integer)
    answer_offset: Mapped[int] = mapped_column(Integer)


class EvalRun(Base):
    __tablename__ = "eval_run"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    eval_set_version: Mapped[str] = mapped_column(String(64))
    app_version: Mapped[str] = mapped_column(String(64))
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    passed: Mapped[bool | None]
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Evaluation(Base):
    __tablename__ = "evaluation"
    __table_args__ = (
        Index("ix_evaluation_run_id", "run_id"),
        Index("ix_evaluation_query_id", "query_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("eval_run.id", ondelete="CASCADE")
    )
    case_id: Mapped[str] = mapped_column(String(128))
    query_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("query.id", ondelete="CASCADE")
    )
    expected_answerable: Mapped[bool]
    retrieval_hit: Mapped[bool | None]
    retrieval_rank: Mapped[int | None] = mapped_column(Integer)
    citation_hit: Mapped[bool | None]
    citation_support: Mapped[float | None]
    groundedness: Mapped[float | None]
    abstention_correct: Mapped[bool | None]
    judge_model: Mapped[str | None] = mapped_column(String(128))
    judge_notes: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
