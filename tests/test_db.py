"""Task 3: migrations, constraints, and owner-scoped access against PostgreSQL."""

import inspect
from collections.abc import Callable

import pytest
from alembic import command
from sqlalchemy import create_engine, delete, func, select, text
from sqlalchemy.exc import IntegrityError

from app.db import access
from app.db.access import (
    add_citation,
    add_query_context,
    create_chunk,
    create_eval_run,
    create_evaluation,
    create_file,
    create_job,
    create_query,
    create_source,
    create_upload,
    create_user,
    delete_source,
    get_chunk,
    get_eval_run,
    get_evaluation,
    get_file,
    get_file_by_path,
    get_job,
    get_job_for_owner,
    get_query,
    get_source,
    get_upload,
    list_chunks,
    list_citations,
    list_evaluations,
    list_file_chunks,
    list_files,
    list_jobs,
    list_queries,
    list_query_contexts,
    list_sources,
)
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
from tests.database import alembic_config, public_tables, recreate_database

TABLES = {
    "user",
    "repository",
    "source_upload",
    "index_job",
    "file",
    "code_chunk",
    "query",
    "query_context",
    "citation",
    "eval_run",
    "evaluation",
}

FILE = {
    "path": "uniqpath/widget.py",
    "file_kind": "code",
    "language": "python",
    "text": "running\n",
    "byte_size": 8,
    "line_count": 1,
    "redaction_count": 0,
}


def count(db, model) -> int:
    return db.scalar(select(func.count()).select_from(model))


class Graph:
    def __init__(self, db):
        self.owner = create_user(db, "owner@example.com")
        self.other = create_user(db, "other@example.com")
        self.source = create_source(
            db, self.owner.id, source_kind="github", origin="octo/demo"
        )
        self.upload = create_upload(
            db, self.owner.id, self.source.id, "notes.md", b"hello"
        )
        self.job = create_job(db, self.owner.id, self.source.id, attempt=1)
        self.file = create_file(db, self.owner.id, self.source.id, **FILE)
        self.chunk = create_chunk(
            db,
            self.owner.id,
            self.file.id,
            ordinal=0,
            chunk_kind="code",
            start_line=1,
            end_line=1,
            text="running\n",
            token_count=2,
            identifiers="splittoken",
            symbol_name="Widget",
            symbol_kind="class",
            embedding=[0.1, 0.2],
        )
        self.query = create_query(
            db, self.owner.id, self.source.id, origin="user", question="where?"
        )
        self.context = add_query_context(
            db,
            self.owner.id,
            self.query.id,
            self.chunk.id,
            fused_rank=1,
            sent_to_model=True,
            label="S1",
        )
        self.citation = add_citation(
            db,
            self.owner.id,
            self.query.id,
            ordinal=1,
            kind="span",
            answer_offset=0,
            chunk_id=self.chunk.id,
            start_line=1,
            end_line=1,
        )
        self.run = create_eval_run(
            db, eval_set_version="v1", app_version="dev", config={"gate": None}
        )
        self.evaluation = create_evaluation(
            db,
            self.owner.id,
            run_id=self.run.id,
            case_id="case-1",
            query_id=self.query.id,
            expected_answerable=True,
            retrieval_hit=True,
        )


# ---------------------------------------------------------------------------
# Migrations
# ---------------------------------------------------------------------------


def test_migration_upgrades_and_downgrades() -> None:
    url = recreate_database("pr1_migrate")
    config = alembic_config(url)
    command.upgrade(config, "head")

    assert public_tables(url) == TABLES | {"alembic_version"}
    engine = create_engine(url)
    with engine.connect() as connection:
        indexes = {
            row[0]
            for row in connection.execute(
                text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
            )
        }
        generated = connection.scalar(
            text(
                "SELECT is_generated FROM information_schema.columns "
                "WHERE table_name = 'code_chunk' AND column_name = 'search_tsv'"
            )
        )
        typmod = connection.scalar(
            text(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'code_chunk'::regclass AND attname = 'embedding'"
            )
        )
        active = connection.scalar(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE indexname = 'uq_index_job_one_active'"
            )
        )
        extension = connection.scalar(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
    engine.dispose()

    assert {
        "uq_index_job_one_active",
        "uq_file_repository_path",
        "ix_index_job_status_created_at",
        "ix_code_chunk_search_tsv",
        "ix_code_chunk_repository_id",
    } <= indexes
    assert generated == "ALWAYS"
    assert typmod == -1
    assert "queued" in active and "running" in active
    assert extension == "vector"

    command.downgrade(config, "base")
    assert public_tables(url) <= {"alembic_version"}
    engine = create_engine(url)
    with engine.connect() as connection:
        extension = connection.scalar(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
    engine.dispose()
    assert extension is None

    command.upgrade(config, "head")
    assert TABLES <= public_tables(url)


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


def test_second_active_job_is_rejected(db) -> None:
    user = create_user(db, "a@example.com")
    source = create_source(db, user.id, source_kind="github", origin="octo/demo")
    create_job(db, user.id, source.id, attempt=1)
    with pytest.raises(IntegrityError):
        create_job(db, user.id, source.id, attempt=2)


def test_finished_job_does_not_block_the_next_attempt(db) -> None:
    user = create_user(db, "a@example.com")
    source = create_source(db, user.id, source_kind="github", origin="octo/demo")
    first = create_job(db, user.id, source.id, attempt=1)
    first.status = "succeeded"
    db.flush()
    second = create_job(db, user.id, source.id, attempt=2)
    assert second.status == "queued"


def test_duplicate_path_is_rejected(db) -> None:
    user = create_user(db, "a@example.com")
    source = create_source(db, user.id, source_kind="github", origin="octo/demo")
    other = create_source(db, user.id, source_kind="documentation", origin="notes.md")
    create_file(db, user.id, source.id, **FILE)
    create_file(db, user.id, other.id, **FILE)
    with pytest.raises(IntegrityError):
        create_file(db, user.id, source.id, **FILE)


def test_deleting_a_repository_removes_its_children(db) -> None:
    graph = Graph(db)
    assert delete_source(db, graph.owner.id, graph.source.id) is True
    for model in (
        Repository,
        SourceUpload,
        IndexJob,
        File,
        CodeChunk,
        Query,
        QueryContext,
        Citation,
        Evaluation,
    ):
        assert count(db, model) == 0
    assert count(db, EvalRun) == 1
    assert count(db, User) == 2


def test_deleting_a_user_removes_their_repositories(db) -> None:
    graph = Graph(db)
    kept = create_source(
        db, graph.other.id, source_kind="documentation", origin="kept.md"
    )
    source_id = graph.source.id
    kept_id = kept.id
    db.execute(delete(User).where(User.id == graph.owner.id))
    db.expire_all()
    assert db.scalar(select(Repository.id).where(Repository.id == source_id)) is None
    assert db.scalar(select(Repository.id).where(Repository.id == kept_id)) == kept_id
    assert count(db, File) == 0


@pytest.mark.parametrize(
    "spoil",
    [
        lambda db, source: setattr(source, "status", "finished"),
        lambda db, source: setattr(source, "source_kind", "upload"),
        lambda db, source: setattr(
            create_job(db, source.owner_id, source.id, attempt=1), "status", "pending"
        ),
        lambda db, source: setattr(
            create_job(db, source.owner_id, source.id, attempt=1), "stage", "upload"
        ),
        lambda db, source: db.add(
            File(
                repository_id=source.id,
                path="a.py",
                file_kind="binary",
                language="python",
                text="x",
                byte_size=1,
                line_count=1,
                redaction_count=0,
            )
        ),
        lambda db, source: _bad_chunk(db, source, chunk_kind="note"),
        lambda db, source: setattr(
            create_query(db, source.owner_id, source.id, origin="user", question="q"),
            "status",
            "queued",
        ),
        lambda db, source: setattr(
            create_query(db, source.owner_id, source.id, origin="user", question="q"),
            "origin",
            "api",
        ),
        lambda db, source: setattr(
            create_query(db, source.owner_id, source.id, origin="user", question="q"),
            "retrieval_mode",
            "hybrid",
        ),
        lambda db, source: setattr(
            create_query(db, source.owner_id, source.id, origin="user", question="q"),
            "insufficient_reason",
            "timeout",
        ),
        lambda db, source: _bad_citation(db, source),
    ],
)
def test_only_documented_values_are_stored(db, spoil: Callable) -> None:
    user = create_user(db, "a@example.com")
    source = create_source(db, user.id, source_kind="github", origin="octo/demo")
    with pytest.raises(IntegrityError):
        spoil(db, source)
        db.flush()


def _bad_chunk(db, source, **overrides) -> None:
    file = create_file(db, source.owner_id, source.id, **FILE)
    fields = {
        "repository_id": source.id,
        "file_id": file.id,
        "ordinal": 0,
        "chunk_kind": "code",
        "start_line": 1,
        "end_line": 1,
        "text": "x",
        "token_count": 1,
        "identifiers": "",
        "path": file.path,
    }
    fields.update(overrides)
    db.add(CodeChunk(**fields))


def _bad_citation(db, source) -> None:
    query = create_query(db, source.owner_id, source.id, origin="user", question="q")
    db.add(Citation(query_id=query.id, ordinal=1, kind="file", answer_offset=0))


def test_search_vector_uses_the_simple_configuration(db) -> None:
    graph = Graph(db)
    matched = db.scalar(
        text(
            "SELECT count(*) FROM code_chunk "
            "WHERE search_tsv @@ plainto_tsquery('simple', :term)"
        ),
        {"term": "splittoken"},
    )
    stemmed = db.scalar(
        text(
            "SELECT count(*) FROM code_chunk "
            "WHERE search_tsv @@ plainto_tsquery('simple', 'run')"
        )
    )
    path_hit = db.scalar(
        text(
            "SELECT count(*) FROM code_chunk "
            "WHERE search_tsv @@ plainto_tsquery('simple', 'uniqpath')"
        )
    )
    assert matched == 1
    assert stemmed == 0
    assert path_hit == 1
    assert "splittoken" in graph.chunk.search_tsv


def test_embedding_has_no_fixed_dimension(db) -> None:
    user = create_user(db, "a@example.com")
    source = create_source(db, user.id, source_kind="github", origin="octo/demo")
    file = create_file(db, user.id, source.id, **FILE)
    short = create_chunk(
        db,
        user.id,
        file.id,
        ordinal=0,
        chunk_kind="code",
        start_line=1,
        end_line=1,
        text="a",
        token_count=1,
        embedding=[0.1, 0.2, 0.3],
    )
    wide = create_chunk(
        db,
        user.id,
        file.id,
        ordinal=1,
        chunk_kind="code",
        start_line=1,
        end_line=1,
        text="b",
        token_count=1,
        embedding=[0.5] * 8,
    )
    assert list(short.embedding) == pytest.approx([0.1, 0.2, 0.3])
    assert len(list(wide.embedding)) == 8


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------


def test_every_source_function_takes_owner_id() -> None:
    names = {
        name
        for name, value in vars(access).items()
        if inspect.isfunction(value)
        and value.__module__ == access.__name__
        and not name.startswith("_")
    }
    assert names - access.UNSCOPED
    assert access.UNSCOPED <= names
    for name in names:
        parameters = inspect.signature(getattr(access, name)).parameters
        if name in access.UNSCOPED:
            assert "owner_id" not in parameters
        else:
            assert "owner_id" in parameters


def test_other_owner_gets_nothing(db) -> None:
    graph = Graph(db)
    other = graph.other.id
    source_id = graph.source.id
    before = {
        model: count(db, model)
        for model in (
            File,
            CodeChunk,
            IndexJob,
            SourceUpload,
            Query,
            Citation,
            Evaluation,
        )
    }

    assert get_source(db, other, source_id) is None
    assert list_sources(db, other) == []
    assert delete_source(db, other, source_id) is False
    assert get_upload(db, other, source_id) is None
    assert create_upload(db, other, source_id, "x.md", b"x") is None
    assert get_job_for_owner(db, other, graph.job.id) is None
    assert list_jobs(db, other, source_id) == []
    assert create_job(db, other, source_id, attempt=9) is None
    assert get_file(db, other, graph.file.id) is None
    assert get_file_by_path(db, other, source_id, graph.file.path) is None
    assert list_files(db, other, source_id) == []
    assert (
        create_file(
            db,
            other,
            source_id,
            path="other.py",
            file_kind="code",
            language="python",
            text="x",
            byte_size=1,
            line_count=1,
            redaction_count=0,
        )
        is None
    )
    assert get_chunk(db, other, graph.chunk.id) is None
    assert list_chunks(db, other, source_id) == []
    assert list_file_chunks(db, other, graph.file.id) == []
    assert (
        create_chunk(
            db,
            other,
            graph.file.id,
            ordinal=3,
            chunk_kind="code",
            start_line=1,
            end_line=1,
            text="x",
            token_count=1,
        )
        is None
    )
    assert get_query(db, other, graph.query.id) is None
    assert list_queries(db, other, source_id) == []
    assert create_query(db, other, source_id, origin="user", question="nope") is None
    assert list_query_contexts(db, other, graph.query.id) == []
    assert (
        add_query_context(
            db,
            other,
            graph.query.id,
            graph.chunk.id,
            fused_rank=1,
            sent_to_model=False,
        )
        is None
    )
    assert list_citations(db, other, graph.query.id) == []
    assert (
        add_citation(db, other, graph.query.id, ordinal=2, kind="map", answer_offset=1)
        is None
    )
    assert get_evaluation(db, other, graph.evaluation.id) is None
    assert list_evaluations(db, other, graph.run.id) == []
    assert (
        create_evaluation(
            db,
            other,
            run_id=graph.run.id,
            case_id="stolen",
            query_id=graph.query.id,
            expected_answerable=False,
        )
        is None
    )

    assert get_source(db, graph.owner.id, source_id) is not None
    assert get_job(db, graph.job.id) is not None
    assert get_eval_run(db, graph.run.id) is not None
    assert {model: count(db, model) for model in before} == before


def test_context_cannot_cite_another_source(db) -> None:
    graph = Graph(db)
    other = create_source(
        db, graph.owner.id, source_kind="documentation", origin="notes.md"
    )
    other_file = create_file(db, graph.owner.id, other.id, **FILE)
    other_chunk = create_chunk(
        db,
        graph.owner.id,
        other_file.id,
        ordinal=0,
        chunk_kind="documentation",
        start_line=1,
        end_line=1,
        text="docs",
        token_count=1,
    )
    assert (
        add_query_context(
            db,
            graph.owner.id,
            graph.query.id,
            other_chunk.id,
            fused_rank=2,
            sent_to_model=False,
        )
        is None
    )
