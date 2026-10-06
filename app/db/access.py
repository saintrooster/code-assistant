"""Reads and inserts that always check the owner.

A function that touches a repository or anything under it takes owner_id and
returns nothing when that user does not own the row. Handlers turn that into
404. get_job is the exception: the worker loads a job it has already claimed,
and a job id is not a user-facing handle.

Nothing here changes status, claims a job, or ranks chunks.
"""

import uuid
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import (
    Citation,
    CodeChunk,
    EvalRun,
    Evaluation,
    File,
    IndexJob,
    Query,
    QueryContext,
    Repository,
    SourceUpload,
    User,
)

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
