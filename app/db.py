"""Tables and the functions that read and write them."""

import uuid
from datetime import UTC, datetime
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
    delete,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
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


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"
    __table_args__ = (UniqueConstraint("email", name="uq_user_email"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now()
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
        DateTime(timezone=True), default=_utcnow, server_default=func.now()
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
        DateTime(timezone=True), default=_utcnow, server_default=func.now()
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
    description_cost_usd: Mapped[float | None] = mapped_column(Numeric(14, 6))
    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)
    retryable: Mapped[bool | None]
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now()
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
    # Plain-language summary written at index time (app/describe.py) and
    # its vector, searched as a second semantic list. Tests and
    # documentation have none.
    description: Mapped[str | None] = mapped_column(Text)
    description_embedding: Mapped[list[float] | None] = mapped_column(Vector())


class Query(Base):
    __tablename__ = "query"
    __table_args__ = (
        CheckConstraint("origin IN ('user', 'eval', 'mcp')", name="ck_query_origin"),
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
    # NULL for the classic pipeline. "agentic" rows keep the graph's steps:
    # tool calls, policy denials, guardrail decisions.
    answer_mode: Mapped[str | None] = mapped_column(String(16))
    agent_steps: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now()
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
        DateTime(timezone=True), default=_utcnow, server_default=func.now()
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


# Records that are not owned by a user. Everything else takes owner_id.
# get_job is the worker's read of one claimed job.
UNSCOPED = frozenset({"create_user", "get_job", "create_eval_run", "get_eval_run"})


def create_user(session: Session, email: str) -> User:
    user = User(email=email)
    session.add(user)
    session.flush()
    return user


def create_source(
    session: Session,
    owner_id: uuid.UUID,
    *,
    source_kind: str,
    origin: str,
    requested_ref: str = "",
) -> Repository | None:
    if session.get(User, owner_id) is None:
        return None
    source = Repository(
        owner_id=owner_id,
        source_kind=source_kind,
        origin=origin,
        requested_ref=requested_ref,
    )
    session.add(source)
    session.flush()
    return source


def get_source(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID
) -> Repository | None:
    return session.scalar(
        select(Repository).where(
            Repository.id == source_id, Repository.owner_id == owner_id
        )
    )


def list_sources(session: Session, owner_id: uuid.UUID) -> list[Repository]:
    return list(
        session.scalars(
            select(Repository)
            .where(Repository.owner_id == owner_id)
            .order_by(Repository.created_at, Repository.id)
        )
    )


def delete_source(session: Session, owner_id: uuid.UUID, source_id: uuid.UUID) -> bool:
    result = session.execute(
        delete(Repository).where(
            Repository.id == source_id, Repository.owner_id == owner_id
        )
    )
    # A core DELETE does not clear objects already loaded in this session.
    session.expire_all()
    return result.rowcount == 1


def create_upload(
    session: Session,
    owner_id: uuid.UUID,
    source_id: uuid.UUID,
    filename: str,
    data: bytes,
) -> SourceUpload | None:
    if get_source(session, owner_id, source_id) is None:
        return None
    upload = SourceUpload(repository_id=source_id, filename=filename, data=data)
    session.add(upload)
    session.flush()
    return upload


def get_upload(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID
) -> SourceUpload | None:
    if get_source(session, owner_id, source_id) is None:
        return None
    return session.get(SourceUpload, source_id)


def create_job(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID, *, attempt: int
) -> IndexJob | None:
    if get_source(session, owner_id, source_id) is None:
        return None
    job = IndexJob(repository_id=source_id, attempt=attempt)
    session.add(job)
    session.flush()
    return job


def get_job(session: Session, job_id: uuid.UUID) -> IndexJob | None:
    """Worker read. The caller already holds this job id."""
    return session.get(IndexJob, job_id)


def get_job_for_owner(
    session: Session, owner_id: uuid.UUID, job_id: uuid.UUID
) -> IndexJob | None:
    return session.scalar(
        select(IndexJob)
        .join(Repository, IndexJob.repository_id == Repository.id)
        .where(IndexJob.id == job_id, Repository.owner_id == owner_id)
    )


def list_jobs(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID
) -> list[IndexJob]:
    if get_source(session, owner_id, source_id) is None:
        return []
    return list(
        session.scalars(
            select(IndexJob)
            .where(IndexJob.repository_id == source_id)
            .order_by(IndexJob.attempt, IndexJob.id)
        )
    )


def create_file(
    session: Session,
    owner_id: uuid.UUID,
    source_id: uuid.UUID,
    *,
    path: str,
    file_kind: str,
    language: str,
    text: str,
    byte_size: int,
    line_count: int,
    redaction_count: int,
) -> File | None:
    if get_source(session, owner_id, source_id) is None:
        return None
    file = File(
        repository_id=source_id,
        path=path,
        file_kind=file_kind,
        language=language,
        text=text,
        byte_size=byte_size,
        line_count=line_count,
        redaction_count=redaction_count,
    )
    session.add(file)
    session.flush()
    return file


def get_file(session: Session, owner_id: uuid.UUID, file_id: uuid.UUID) -> File | None:
    return session.scalar(
        select(File)
        .join(Repository, File.repository_id == Repository.id)
        .where(File.id == file_id, Repository.owner_id == owner_id)
    )


def get_file_by_path(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID, path: str
) -> File | None:
    if get_source(session, owner_id, source_id) is None:
        return None
    return session.scalar(
        select(File).where(File.repository_id == source_id, File.path == path)
    )


def list_files(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID
) -> list[File]:
    if get_source(session, owner_id, source_id) is None:
        return []
    return list(
        session.scalars(
            select(File).where(File.repository_id == source_id).order_by(File.path)
        )
    )


def create_chunk(
    session: Session,
    owner_id: uuid.UUID,
    file_id: uuid.UUID,
    *,
    ordinal: int,
    chunk_kind: str,
    start_line: int,
    end_line: int,
    text: str,
    token_count: int,
    identifiers: str = "",
    symbol_name: str | None = None,
    symbol_kind: str | None = None,
    section_title: str | None = None,
    embedding: list[float] | None = None,
) -> CodeChunk | None:
    file = get_file(session, owner_id, file_id)
    if file is None:
        return None
    chunk = CodeChunk(
        repository_id=file.repository_id,
        file_id=file.id,
        ordinal=ordinal,
        chunk_kind=chunk_kind,
        symbol_name=symbol_name,
        symbol_kind=symbol_kind,
        section_title=section_title,
        start_line=start_line,
        end_line=end_line,
        text=text,
        token_count=token_count,
        identifiers=identifiers,
        path=file.path,
        embedding=embedding,
    )
    session.add(chunk)
    session.flush()
    session.refresh(chunk)
    return chunk


def get_chunk(
    session: Session, owner_id: uuid.UUID, chunk_id: uuid.UUID
) -> CodeChunk | None:
    return session.scalar(
        select(CodeChunk)
        .join(Repository, CodeChunk.repository_id == Repository.id)
        .where(CodeChunk.id == chunk_id, Repository.owner_id == owner_id)
    )


def list_chunks(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID
) -> list[CodeChunk]:
    if get_source(session, owner_id, source_id) is None:
        return []
    return list(
        session.scalars(
            select(CodeChunk)
            .where(CodeChunk.repository_id == source_id)
            .order_by(CodeChunk.path, CodeChunk.ordinal, CodeChunk.id)
        )
    )


def list_file_chunks(
    session: Session, owner_id: uuid.UUID, file_id: uuid.UUID
) -> list[CodeChunk]:
    if get_file(session, owner_id, file_id) is None:
        return []
    return list(
        session.scalars(
            select(CodeChunk)
            .where(CodeChunk.file_id == file_id)
            .order_by(CodeChunk.ordinal, CodeChunk.id)
        )
    )


def create_query(
    session: Session,
    owner_id: uuid.UUID,
    source_id: uuid.UUID,
    *,
    origin: str,
    question: str,
    target_path: str | None = None,
    target_start_line: int | None = None,
    target_end_line: int | None = None,
) -> Query | None:
    if get_source(session, owner_id, source_id) is None:
        return None
    query = Query(
        repository_id=source_id,
        origin=origin,
        question=question,
        target_path=target_path,
        target_start_line=target_start_line,
        target_end_line=target_end_line,
    )
    session.add(query)
    session.flush()
    return query


def get_query(
    session: Session, owner_id: uuid.UUID, query_id: uuid.UUID
) -> Query | None:
    return session.scalar(
        select(Query)
        .join(Repository, Query.repository_id == Repository.id)
        .where(Query.id == query_id, Repository.owner_id == owner_id)
    )


def list_queries(
    session: Session, owner_id: uuid.UUID, source_id: uuid.UUID
) -> list[Query]:
    if get_source(session, owner_id, source_id) is None:
        return []
    return list(
        session.scalars(
            select(Query)
            .where(Query.repository_id == source_id)
            .order_by(Query.created_at, Query.id)
        )
    )


def add_query_context(
    session: Session,
    owner_id: uuid.UUID,
    query_id: uuid.UUID,
    chunk_id: uuid.UUID,
    *,
    fused_rank: int,
    sent_to_model: bool,
    semantic_rank: int | None = None,
    semantic_distance: float | None = None,
    lexical_rank: int | None = None,
    lexical_score: float | None = None,
    label: str | None = None,
) -> QueryContext | None:
    query = get_query(session, owner_id, query_id)
    chunk = get_chunk(session, owner_id, chunk_id)
    if query is None or chunk is None or query.repository_id != chunk.repository_id:
        return None
    context = QueryContext(
        query_id=query.id,
        chunk_id=chunk.id,
        semantic_rank=semantic_rank,
        semantic_distance=semantic_distance,
        lexical_rank=lexical_rank,
        lexical_score=lexical_score,
        fused_rank=fused_rank,
        sent_to_model=sent_to_model,
        label=label,
    )
    session.add(context)
    session.flush()
    return context


def list_query_contexts(
    session: Session, owner_id: uuid.UUID, query_id: uuid.UUID
) -> list[QueryContext]:
    if get_query(session, owner_id, query_id) is None:
        return []
    return list(
        session.scalars(
            select(QueryContext)
            .where(QueryContext.query_id == query_id)
            .order_by(QueryContext.fused_rank, QueryContext.chunk_id)
        )
    )


def add_citation(
    session: Session,
    owner_id: uuid.UUID,
    query_id: uuid.UUID,
    *,
    ordinal: int,
    kind: str,
    answer_offset: int,
    chunk_id: uuid.UUID | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
) -> Citation | None:
    query = get_query(session, owner_id, query_id)
    if query is None:
        return None
    if chunk_id is not None:
        chunk = get_chunk(session, owner_id, chunk_id)
        if chunk is None or chunk.repository_id != query.repository_id:
            return None
    citation = Citation(
        query_id=query.id,
        ordinal=ordinal,
        chunk_id=chunk_id,
        kind=kind,
        start_line=start_line,
        end_line=end_line,
        answer_offset=answer_offset,
    )
    session.add(citation)
    session.flush()
    return citation


def list_citations(
    session: Session, owner_id: uuid.UUID, query_id: uuid.UUID
) -> list[Citation]:
    if get_query(session, owner_id, query_id) is None:
        return []
    return list(
        session.scalars(
            select(Citation)
            .where(Citation.query_id == query_id)
            .order_by(Citation.ordinal)
        )
    )


def create_eval_run(
    session: Session,
    *,
    eval_set_version: str,
    app_version: str,
    config: dict[str, Any],
    summary: dict[str, Any] | None = None,
    passed: bool | None = None,
) -> EvalRun:
    run = EvalRun(
        eval_set_version=eval_set_version,
        app_version=app_version,
        config=config,
        summary=summary,
        passed=passed,
    )
    session.add(run)
    session.flush()
    return run


def get_eval_run(session: Session, run_id: uuid.UUID) -> EvalRun | None:
    return session.get(EvalRun, run_id)


def create_evaluation(
    session: Session,
    owner_id: uuid.UUID,
    *,
    run_id: uuid.UUID,
    case_id: str,
    query_id: uuid.UUID,
    expected_answerable: bool,
    retrieval_hit: bool | None = None,
    retrieval_rank: int | None = None,
    citation_hit: bool | None = None,
    citation_support: float | None = None,
    groundedness: float | None = None,
    abstention_correct: bool | None = None,
    judge_model: str | None = None,
    judge_notes: str | None = None,
    latency_ms: int | None = None,
) -> Evaluation | None:
    if get_query(session, owner_id, query_id) is None:
        return None
    if session.get(EvalRun, run_id) is None:
        return None
    evaluation = Evaluation(
        run_id=run_id,
        case_id=case_id,
        query_id=query_id,
        expected_answerable=expected_answerable,
        retrieval_hit=retrieval_hit,
        retrieval_rank=retrieval_rank,
        citation_hit=citation_hit,
        citation_support=citation_support,
        groundedness=groundedness,
        abstention_correct=abstention_correct,
        judge_model=judge_model,
        judge_notes=judge_notes,
        latency_ms=latency_ms,
    )
    session.add(evaluation)
    session.flush()
    return evaluation


def get_evaluation(
    session: Session, owner_id: uuid.UUID, evaluation_id: uuid.UUID
) -> Evaluation | None:
    return session.scalar(
        select(Evaluation)
        .join(Query, Evaluation.query_id == Query.id)
        .join(Repository, Query.repository_id == Repository.id)
        .where(Evaluation.id == evaluation_id, Repository.owner_id == owner_id)
    )


def list_evaluations(
    session: Session, owner_id: uuid.UUID, run_id: uuid.UUID
) -> list[Evaluation]:
    return list(
        session.scalars(
            select(Evaluation)
            .join(Query, Evaluation.query_id == Query.id)
            .join(Repository, Query.repository_id == Repository.id)
            .where(Evaluation.run_id == run_id, Repository.owner_id == owner_id)
            .order_by(Evaluation.case_id, Evaluation.id)
        )
    )
