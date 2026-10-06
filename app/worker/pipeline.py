"""Index one claimed job: scan, store, chunk, embed, map, then mark ready.

Repository.status and IndexJob.status change in the same transaction.
The worker talks only to the database, the scanner, and the embedder.
"""

import time
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Protocol

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.chunking import build_repo_map, chunk_file
from app.db.models import CodeChunk, File, IndexJob, Repository, SourceUpload
from app.providers.embeddings import EmbeddingBatch, EmbeddingError
from app.scanner import (
    GitHubRef,
    ScanError,
    ScanResult,
    TransientScanError,
    scan_github,
    scan_upload,
)
from app.settings import Settings


class EmbedderLike(Protocol):
    def embed(self, texts: list[str]) -> EmbeddingBatch: ...


Clock = Callable[[], datetime]
Sleeper = Callable[[float], None]


def clock_now() -> datetime:
    return datetime.now(timezone.utc)


def claim_next_job(
    session: Session, settings: Settings, clock: Clock = clock_now
) -> uuid.UUID | None:
    """Oldest queued job, locked with SKIP LOCKED. Caller commits."""
    job = session.scalar(
        select(IndexJob)
        .where(IndexJob.status == "queued")
        .order_by(IndexJob.created_at, IndexJob.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if job is None:
        return None
    source = session.get(Repository, job.repository_id)
    if source is None:
        return None
    now = clock()
    job.status = "running"
    job.started_at = now
    job.lease_expires_at = now + timedelta(seconds=settings.index_lease_seconds)
    source.status = "indexing"
    source.error_code = None
    source.error_message = None
    session.flush()
    return job.id


def reap_expired(session: Session, settings: Settings, clock: Clock = clock_now) -> int:
    """Re-queue or fail running jobs whose lease has expired. Caller commits."""
    now = clock()
    jobs = session.scalars(
        select(IndexJob)
        .where(
            IndexJob.status == "running",
            IndexJob.lease_expires_at.is_not(None),
            IndexJob.lease_expires_at < now,
        )
        .order_by(IndexJob.created_at)
        .with_for_update(skip_locked=True)
    ).all()
    for job in jobs:
        source = session.get(Repository, job.repository_id)
        if source is None:
            continue
        _close_attempt(
            session,
            settings,
            job,
            source,
            "timeout",
            "indexing lease expired",
            retryable=True,
            clock=clock,
        )
    return len(jobs)


def run_index_job(
    job_id: uuid.UUID,
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    *,
    clock: Clock = clock_now,
    sleep: Sleeper = time.sleep,
    stop: Callable[[], bool] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> None:
    """Run the stages for a job that is already `running`."""
    try:
        _run(job_id, session_factory, settings, embedder, clock, sleep, stop, on_stage)
    except Exception as error:  # noqa: BLE001 - a crashed attempt must not stay running
        _fail(
            session_factory,
            settings,
            job_id,
            "worker_error",
            str(error)[:500],
            retryable=False,
            clock=clock,
        )


class AttemptTimeout(Exception):
    def __init__(self) -> None:
        super().__init__("indexing attempt exceeded 15 minutes")
        self.code = "timeout"
        self.message = "indexing attempt exceeded 15 minutes"


def _run(
    job_id: uuid.UUID,
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    clock: Clock,
    sleep: Sleeper,
    stop: Callable[[], bool] | None,
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        job = session.get(IndexJob, job_id)
        source = session.get(Repository, job.repository_id) if job is not None else None
        if job is None or source is None or job.status != "running":
            return
        _delete_stored(session, source.id)
        _heartbeat(session, job, "fetch", settings, clock, on_stage)
        origin = source.origin
        requested_ref = source.requested_ref
        source_kind = source.source_kind
        upload = session.get(SourceUpload, source.id)
        upload_name = upload.filename if upload is not None else None
        upload_data = bytes(upload.data) if upload is not None else None
        session.commit()

    def halted() -> bool:
        return bool(stop and stop())

    try:
        if halted():
            return
        _ensure_time(session_factory, settings, job_id, clock)
        result = _scan_with_retry(
            settings,
            source_kind,
            origin,
            requested_ref,
            upload_name,
            upload_data,
            sleep,
        )
    except ScanError as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=False,
            clock=clock,
        )
        return
    except (TransientScanError, AttemptTimeout) as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return

    if halted():
        return
    index_from_result(
        session_factory,
        settings,
        embedder,
        job_id,
        result,
        clock,
        sleep,
        halted,
        on_stage,
    )


def index_from_result(
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    sleep: Sleeper,
    halted: Callable[[], bool],
    on_stage: Callable[[str], None] | None,
) -> None:
    """Store, chunk, embed, and mark ready from a scan that already succeeded."""
    _stage(session_factory, settings, job_id, "extract", clock, on_stage)

    if halted():
        return
    try:
        _ensure_time(session_factory, settings, job_id, clock)
    except AttemptTimeout as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return
    _store_files(session_factory, settings, job_id, result, clock, on_stage)

    if halted():
        return
    chunks = _store_chunks(session_factory, settings, job_id, result, clock, on_stage)
    estimate = sum(chunk.token_count for chunk in chunks)
    if estimate > settings.embedding_budget_tokens:
        _fail(
            session_factory,
            settings,
            job_id,
            "embedding_budget_exceeded",
            f"estimated {estimate} tokens, budget is {settings.embedding_budget_tokens}",
            retryable=False,
            clock=clock,
        )
        return

    if halted():
        return
    try:
        _embed(
            session_factory, settings, embedder, job_id, clock, sleep, halted, on_stage
        )
    except EmbeddingError as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=error.retryable,
            clock=clock,
        )
        return
    except AttemptTimeout as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return

    if halted():
        return
    try:
        _ensure_time(session_factory, settings, job_id, clock)
    except AttemptTimeout as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return
    _store_map(session_factory, settings, job_id, result, chunks, clock, on_stage)
    _mark_ready(session_factory, settings, job_id, result, clock, on_stage)


def _scan_with_retry(
    settings: Settings,
    source_kind: str,
    origin: str,
    requested_ref: str,
    upload_name: str | None,
    upload_data: bytes | None,
    sleep: Sleeper,
) -> ScanResult:
    delay = 0.5
    last: TransientScanError | None = None
    for attempt in range(settings.transient_max_retries):
        try:
            return _scan(
                settings, source_kind, origin, requested_ref, upload_name, upload_data
            )
        except TransientScanError as error:
            last = error
            if attempt + 1 == settings.transient_max_retries:
                raise
            sleep(delay)
            delay *= 2
    raise last or TransientScanError("timeout", "scan failed")


def _scan(
    settings: Settings,
    source_kind: str,
    origin: str,
    requested_ref: str,
    upload_name: str | None,
    upload_data: bytes | None,
) -> ScanResult:
    if source_kind == "github":
        owner, _, repo = origin.partition("/")
        ref = GitHubRef(owner=owner, repo=repo, ref=requested_ref or None)
        return scan_github(ref, settings)
    if upload_name is None or upload_data is None:
        raise ScanError("unsupported_upload", "documentation source has no upload")
    return scan_upload(upload_name, upload_data, settings)


def _store_files(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return
        _heartbeat(session, job, "filter", settings, clock, on_stage)
        job.files_seen = result.report.entries_seen
        job.files_kept = result.report.files_kept
        job.files_skipped = dict(result.report.skipped)
        job.secrets_redacted = result.report.secrets_redacted
        if result.commit_sha:
            source.commit_sha = result.commit_sha
        for scanned in result.files:
            session.add(
                File(
                    repository_id=source.id,
                    path=scanned.path,
                    file_kind=scanned.file_kind,
                    language=scanned.language,
                    text=scanned.text,
                    byte_size=scanned.byte_size,
                    line_count=scanned.line_count,
                    redaction_count=scanned.redaction_count,
                )
            )
        session.commit()


def _store_chunks(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> list:
    chunks = [chunk for scanned in result.files for chunk in chunk_file(scanned)]
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return chunks
        _heartbeat(session, job, "chunk", settings, clock, on_stage)
        files = {
            row.path: row
            for row in session.scalars(
                select(File).where(File.repository_id == source.id)
            )
        }
        for chunk in chunks:
            stored = files.get(chunk.path)
            if stored is None:
                continue
            session.add(
                CodeChunk(
                    repository_id=source.id,
                    file_id=stored.id,
                    ordinal=chunk.ordinal,
                    chunk_kind=chunk.chunk_kind,
                    symbol_name=chunk.symbol_name,
                    symbol_kind=chunk.symbol_kind,
                    section_title=chunk.section_title,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    identifiers=chunk.identifiers,
                    path=chunk.path,
                )
            )
        session.commit()
    return chunks


def _embed(
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    job_id: uuid.UUID,
    clock: Clock,
    sleep: Sleeper,
    halted: Callable[[], bool],
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        rows = session.scalars(
            select(CodeChunk)
            .join(IndexJob, IndexJob.repository_id == CodeChunk.repository_id)
            .where(IndexJob.id == job_id)
            .order_by(CodeChunk.path, CodeChunk.ordinal, CodeChunk.id)
        ).all()
        pending = [(row.id, row.text) for row in rows]
        session.commit()

    tokens = 0
    cost = Decimal(0)
    model: str | None = None
    dims: int | None = None
    size = settings.embedding_batch_size
    for start in range(0, len(pending), size):
        if halted():
            return
        _ensure_time(session_factory, settings, job_id, clock)
        batch = pending[start : start + size]
        texts = [text for _, text in batch]
        embedded = _embed_with_retry(embedder, texts, settings, sleep)
        if dims is None:
            dims = len(embedded.vectors[0])
        elif any(len(vector) != dims for vector in embedded.vectors):
            raise EmbeddingError(
                "rejected",
                "embedding provider changed vector length",
                retryable=False,
            )
        model = embedded.model or model
        tokens += embedded.token_count
        cost += _cost(embedded.token_count, settings)
        with session_factory() as session:
            job, source = _locked(session, job_id)
            if job is None or source is None:
                return
            _heartbeat(session, job, "embed", settings, clock, on_stage)
            by_id = {
                row.id: row
                for row in session.scalars(
                    select(CodeChunk).where(
                        CodeChunk.id.in_([chunk_id for chunk_id, _ in batch])
                    )
                )
            }
            for (chunk_id, _), vector in zip(batch, embedded.vectors, strict=True):
                by_id[chunk_id].embedding = vector
            job.tokens_embedded = tokens
            job.embedding_cost_usd = cost
            source.embedding_model = model
            source.embedding_dims = dims
            session.commit()


def _embed_with_retry(
    embedder: EmbedderLike, texts: list[str], settings: Settings, sleep: Sleeper
):
    delay = 0.5
    last: EmbeddingError | None = None
    for attempt in range(settings.transient_max_retries):
        try:
            return embedder.embed(texts)
        except EmbeddingError as error:
            if not error.retryable or attempt + 1 == settings.transient_max_retries:
                raise
            last = error
            sleep(delay)
            delay *= 2
    raise last or EmbeddingError("unavailable", "embedding failed", retryable=True)


def _store_map(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    chunks: list,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    outline = build_repo_map(result.files, chunks)
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return
        _heartbeat(session, job, "map", settings, clock, on_stage)
        source.repo_map = outline
        session.commit()


def _mark_ready(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return
        missing = session.scalar(
            select(func.count())
            .select_from(CodeChunk)
            .where(
                CodeChunk.repository_id == source.id,
                CodeChunk.embedding.is_(None),
            )
        )
        if missing:
            _close_attempt(
                session,
                settings,
                job,
                source,
                "missing_embedding",
                f"{missing} chunks have no embedding",
                retryable=False,
                clock=clock,
            )
            session.commit()
            return
        now = clock()
        source.status = "ready"
        source.ready_at = now
        source.file_count = len(result.files)
        source.chunk_count = session.scalar(
            select(func.count())
            .select_from(CodeChunk)
            .where(CodeChunk.repository_id == source.id)
        )
        source.indexed_bytes = result.report.total_bytes
        source.error_code = None
        source.error_message = None
        job.status = "succeeded"
        job.stage = "done"
        job.finished_at = now
        job.retryable = False
        job.lease_expires_at = now + timedelta(seconds=settings.index_lease_seconds)
        if on_stage is not None:
            on_stage("done")
        session.commit()


def _stage(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    stage: str,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        job, _source = _locked(session, job_id)
        if job is None:
            return
        _heartbeat(session, job, stage, settings, clock, on_stage)
        session.commit()


def _ensure_time(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    clock: Clock,
) -> None:
    with session_factory() as session:
        job = session.get(IndexJob, job_id)
        if job is None or job.started_at is None:
            return
        elapsed = (clock() - job.started_at).total_seconds()
        if elapsed >= settings.index_attempt_seconds:
            raise AttemptTimeout


def _fail(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    code: str,
    message: str,
    *,
    retryable: bool,
    clock: Clock,
) -> None:
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None or job.status != "running":
            return
        _close_attempt(
            session,
            settings,
            job,
            source,
            code,
            message,
            retryable=retryable,
            clock=clock,
        )
        session.commit()


def _close_attempt(
    session: Session,
    settings: Settings,
    job: IndexJob,
    source: Repository,
    code: str,
    message: str,
    *,
    retryable: bool,
    clock: Clock,
) -> None:
    now = clock()
    job.status = "failed"
    job.error_code = code
    job.error_message = message
    job.retryable = retryable and job.attempt < settings.index_max_attempts
    job.finished_at = now
    # Flush the failure before inserting the next attempt. The partial unique
    # index allows only one queued or running job per source.
    session.flush()
    if job.retryable:
        source.status = "pending"
        source.error_code = None
        source.error_message = None
        session.add(
            IndexJob(repository_id=source.id, attempt=job.attempt + 1, status="queued")
        )
    else:
        source.status = "failed"
        source.error_code = code
        source.error_message = message
    session.flush()


def _heartbeat(
    session: Session,
    job: IndexJob,
    stage: str,
    settings: Settings,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    job.stage = stage
    job.lease_expires_at = clock() + timedelta(seconds=settings.index_lease_seconds)
    if on_stage is not None:
        on_stage(stage)
    session.flush()


def _locked(
    session: Session, job_id: uuid.UUID
) -> tuple[IndexJob | None, Repository | None]:
    job = session.scalar(
        select(IndexJob).where(IndexJob.id == job_id).with_for_update()
    )
    if job is None:
        return None, None
    source = session.scalar(
        select(Repository).where(Repository.id == job.repository_id).with_for_update()
    )
    return job, source


def _delete_stored(session: Session, source_id: uuid.UUID) -> None:
    session.execute(delete(CodeChunk).where(CodeChunk.repository_id == source_id))
    session.execute(delete(File).where(File.repository_id == source_id))


def _cost(tokens: int, settings: Settings) -> Decimal:
    price = Decimal(str(settings.embedding_usd_per_million_tokens))
    return Decimal(tokens) * price / Decimal(1_000_000)
