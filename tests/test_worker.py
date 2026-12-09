"""Indexing worker against PostgreSQL, with a fake embedder."""

import threading
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker

from app.db import (
    CodeChunk,
    File,
    IndexJob,
    Repository,
    SourceUpload,
    User,
)
from app.prepare import (
    claim_next_job,
    clock_now,
    main,
    reap_expired,
    run_index_job,
    serve,
)
from app.providers import FakeEmbedder
from app.settings import Settings

SOURCE = "# Alpha\n\nalpha text here\n\n# Beta\n\nbeta text here\n"


class Clock:
    def __init__(self) -> None:
        self.now = clock_now()

    def __call__(self):
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class TickEmbedder(FakeEmbedder):
    def __init__(self, clock: Clock) -> None:
        super().__init__()
        self.clock = clock

    def embed(self, texts: list[str]):
        self.clock.advance(5)
        return super().embed(texts)


def make_settings(**overrides) -> Settings:
    return Settings(
        _env_file=None, github_token=None, embedding_api_key=None, **overrides
    )


@pytest.fixture
def factory(engine):
    maker = sessionmaker(bind=engine)

    def make():
        return maker()

    yield make
    with maker() as session:
        session.execute(delete(CodeChunk))
        session.execute(delete(File))
        session.execute(delete(SourceUpload))
        session.execute(delete(IndexJob))
        session.execute(delete(Repository))
        session.execute(delete(User))
        session.commit()


def queue_upload(
    factory, filename: str = "hello.md", data: bytes | None = None
) -> uuid.UUID:
    session = factory()
    user = User(email="owner@example.com")
    session.add(user)
    session.flush()
    source = Repository(
        owner_id=user.id,
        source_kind="documentation",
        origin=filename,
        status="pending",
    )
    session.add(source)
    session.flush()
    session.add(
        SourceUpload(
            repository_id=source.id,
            filename=filename,
            data=data if data is not None else SOURCE.encode(),
        )
    )
    session.add(IndexJob(repository_id=source.id, attempt=1, status="queued"))
    session.commit()
    source_id = source.id
    session.close()
    return source_id


def source_of(factory, source_id: uuid.UUID) -> Repository:
    session = factory()
    source = session.get(Repository, source_id)
    session.expunge(source)
    session.close()
    return source


def jobs_of(factory, source_id: uuid.UUID) -> list[IndexJob]:
    session = factory()
    rows = list(
        session.scalars(
            select(IndexJob)
            .where(IndexJob.repository_id == source_id)
            .order_by(IndexJob.attempt)
        )
    )
    for row in rows:
        session.expunge(row)
    session.close()
    return rows


def run_claimed(factory, settings, embedder, clock):
    stages: list[str] = []
    with factory() as session:
        job_id = claim_next_job(session, settings, clock)
        session.commit()
    assert job_id is not None
    run_index_job(
        job_id,
        factory,
        settings,
        embedder,
        clock=clock,
        sleep=lambda _seconds: None,
        on_stage=stages.append,
    )
    return job_id, stages


def test_upload_becomes_ready(factory) -> None:
    source_id = queue_upload(factory)
    clock = Clock()
    embedder = TickEmbedder(clock)
    _job_id, stages = run_claimed(factory, make_settings(), embedder, clock)
    source = source_of(factory, source_id)
    assert source.status == "ready"
    assert source.repo_map
    assert source.embedding_model == "fake-embedder"
    assert source.embedding_dims == 4
    assert source.file_count == 1
    assert source.chunk_count >= 2
    session = factory()
    chunks = list(
        session.scalars(select(CodeChunk).where(CodeChunk.repository_id == source_id))
    )
    files = list(session.scalars(select(File).where(File.repository_id == source_id)))
    session.close()
    assert len(files) == 1
    assert chunks
    assert all(
        chunk.embedding is not None and len(list(chunk.embedding)) == 4
        for chunk in chunks
    )
    job = jobs_of(factory, source_id)[0]
    assert job.status == "succeeded"
    assert job.stage == "done"
    assert job.files_kept == 1
    assert job.lease_expires_at == clock() + timedelta(seconds=120)
    assert job.lease_expires_at > job.started_at + timedelta(seconds=120)
    assert stages[:4] == ["fetch", "extract", "filter", "chunk"]
    assert "embed" in stages and "map" in stages and stages[-1] == "done"


def test_only_one_worker_claims(factory) -> None:
    queue_upload(factory)
    settings = make_settings()
    clock = Clock()
    started = threading.Event()
    release = threading.Event()
    claimed: list = []

    def hold() -> None:
        session = factory()
        claimed.append(claim_next_job(session, settings, clock))
        started.set()
        release.wait(5)
        session.commit()
        session.close()

    def other() -> None:
        assert started.wait(5)
        session = factory()
        claimed.append(claim_next_job(session, settings, clock))
        session.rollback()
        session.close()

    threads = [threading.Thread(target=hold), threading.Thread(target=other)]
    for thread in threads:
        thread.start()
    threads[1].join(5)
    release.set()
    threads[0].join(5)
    assert claimed[0] is not None
    assert claimed[1] is None


def test_expired_lease_is_requeued(factory) -> None:
    source_id = queue_upload(factory)
    clock = Clock()
    settings = make_settings()
    with factory() as session:
        job_id = claim_next_job(session, settings, clock)
        session.commit()
    clock.advance(121)
    with factory() as session:
        job = session.get(IndexJob, job_id)
        job.lease_expires_at = clock() - timedelta(seconds=1)
        session.commit()
    with factory() as session:
        assert reap_expired(session, settings, clock) == 1
        session.commit()
    source = source_of(factory, source_id)
    jobs = jobs_of(factory, source_id)
    assert source.status == "pending"
    assert [job.attempt for job in jobs] == [1, 2]
    assert jobs[0].status == "failed"
    assert jobs[0].error_code == "timeout"
    assert jobs[1].status == "queued"


def test_attempts_run_out(factory) -> None:
    source_id = queue_upload(factory)
    settings = make_settings(transient_max_retries=1)
    embedder = FakeEmbedder(fail_times=20)
    clock = Clock()
    for _ in range(5):
        with factory() as session:
            job_id = claim_next_job(session, settings, clock)
            session.commit()
        if job_id is None:
            break
        run_index_job(
            job_id,
            factory,
            settings,
            embedder,
            clock=clock,
            sleep=lambda _seconds: None,
        )
    source = source_of(factory, source_id)
    jobs = jobs_of(factory, source_id)
    assert source.status == "failed"
    assert source.error_code == "unavailable"
    assert len(jobs) == 3
    assert all(job.status == "failed" for job in jobs)


def test_permanent_scan_error_fails_at_once(factory) -> None:
    source_id = queue_upload(factory, filename="notes.bin", data=b"not text")
    embedder = FakeEmbedder()
    run_claimed(factory, make_settings(), embedder, Clock())
    source = source_of(factory, source_id)
    jobs = jobs_of(factory, source_id)
    assert source.status == "failed"
    assert source.error_code == "unsupported_upload"
    assert len(jobs) == 1
    assert embedder.calls == 0


def test_transient_embedding_failure_is_retried(factory) -> None:
    source_id = queue_upload(factory)
    embedder = FakeEmbedder(fail_times=1)
    run_claimed(factory, make_settings(), embedder, Clock())
    assert source_of(factory, source_id).status == "ready"
    assert embedder.calls == 2


def test_budget_check_fails_before_embedding(factory) -> None:
    source_id = queue_upload(factory)
    embedder = FakeEmbedder()
    run_claimed(factory, make_settings(embedding_budget_tokens=0), embedder, Clock())
    source = source_of(factory, source_id)
    assert source.status == "failed"
    assert source.error_code == "embedding_budget_exceeded"
    assert "estimated" in source.error_message
    assert embedder.calls == 0


def test_failure_partway_never_reaches_ready(factory) -> None:
    source_id = queue_upload(factory)
    embedder = FakeEmbedder(fail_after=1)
    run_claimed(factory, make_settings(embedding_batch_size=1), embedder, Clock())
    source = source_of(factory, source_id)
    session = factory()
    chunks = list(
        session.scalars(select(CodeChunk).where(CodeChunk.repository_id == source_id))
    )
    session.close()
    assert source.status == "failed"
    assert chunks
    assert any(chunk.embedding is not None for chunk in chunks)
    assert any(chunk.embedding is None for chunk in chunks)


def test_attempt_wall_clock_limit(factory) -> None:
    source_id = queue_upload(factory)
    settings = make_settings()
    clock = Clock()
    with factory() as session:
        job_id = claim_next_job(session, settings, clock)
        session.commit()
    clock.advance(settings.index_attempt_seconds)
    run_index_job(
        job_id, factory, settings, FakeEmbedder(), clock=clock, sleep=lambda _s: None
    )
    source = source_of(factory, source_id)
    jobs = jobs_of(factory, source_id)
    assert source.status == "pending"
    assert jobs[0].error_code == "timeout"
    assert jobs[1].status == "queued"


def test_serve_indexes_then_stops(factory) -> None:
    source_id = queue_upload(factory)
    stop = threading.Event()
    settings = make_settings()

    def watch() -> None:
        while not stop.is_set():
            if source_of(factory, source_id).status in {"ready", "failed"}:
                stop.set()
                return
            stop.wait(0.05)

    watcher = threading.Thread(target=watch)
    watcher.start()
    serve(
        settings,
        factory,
        FakeEmbedder(),
        stop,
        clock=Clock(),
        sleep=lambda _seconds: None,
        poll_seconds=0.05,
    )
    watcher.join(5)
    assert source_of(factory, source_id).status == "ready"


def test_main_returns_on_interrupt(monkeypatch) -> None:
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("app.prepare.serve", interrupted)
    assert main() == 0


class _DescribeAll:
    """Describes every chunk it is given, or fails like a model outage."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.seen: list[str] = []

    def describe(self, items):
        from app.describe import DescribeResult

        self.seen.extend(item.path for item in items)
        if self.fail:
            return DescribeResult(failed_batches=1)
        return DescribeResult(
            texts={item.key: f"Explains {item.path}" for item in items},
            input_tokens=1_000_000,
            output_tokens=0,
        )


def _index_code_tree(factory, tmp_path, describer):
    from app.prepare import index_from_result, scan_tree

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text(
        "def run():\n    return 1\n", encoding="utf-8"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_core.py").write_text(
        "def test_run():\n    assert True\n", encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("# Pkg\n\nAbout pkg.\n", encoding="utf-8")
    settings = make_settings()
    scanned = scan_tree(tmp_path, settings, allow_code=True, commit_sha="a" * 40)
    with factory() as session:
        user = User(email="owner@example.com")
        session.add(user)
        session.flush()
        source = Repository(
            owner_id=user.id, source_kind="github", origin="o/pkg", status="indexing"
        )
        session.add(source)
        session.flush()
        job = IndexJob(
            repository_id=source.id,
            attempt=1,
            status="running",
            started_at=clock_now(),
            lease_expires_at=clock_now() + timedelta(minutes=15),
        )
        session.add(job)
        session.commit()
        source_id, job_id = source.id, job.id
    index_from_result(
        factory,
        settings,
        FakeEmbedder(),
        job_id,
        scanned,
        clock_now,
        lambda _seconds: None,
        lambda: False,
        None,
        describer=describer,
    )
    with factory() as session:
        chunks = {
            chunk.path: chunk
            for chunk in session.scalars(
                select(CodeChunk).where(CodeChunk.repository_id == source_id)
            )
        }
        for chunk in chunks.values():
            session.expunge(chunk)
        job = session.get(IndexJob, job_id)
        session.expunge(job)
    return source_of(factory, source_id), job, chunks


def test_code_chunks_get_descriptions_and_their_vectors(factory, tmp_path) -> None:
    describer = _DescribeAll()
    source, job, chunks = _index_code_tree(factory, tmp_path, describer)
    assert source.status == "ready"
    assert describer.seen == ["pkg/core.py"]
    core = chunks["pkg/core.py"]
    assert core.description == "Explains pkg/core.py"
    assert core.description_embedding is not None
    assert len(core.description_embedding) == 4
    assert chunks["tests/test_core.py"].description is None
    assert chunks["README.md"].description_embedding is None
    assert float(job.description_cost_usd) == 0.10


def test_a_model_outage_still_indexes_without_descriptions(factory, tmp_path) -> None:
    source, _job, chunks = _index_code_tree(factory, tmp_path, _DescribeAll(fail=True))
    assert source.status == "ready"
    assert chunks["pkg/core.py"].description is None
    assert chunks["pkg/core.py"].embedding is not None


def test_no_describer_leaves_chunks_undescribed(factory, tmp_path) -> None:
    source, job, chunks = _index_code_tree(factory, tmp_path, None)
    assert source.status == "ready"
    assert all(chunk.description is None for chunk in chunks.values())
    assert job.description_cost_usd is None
