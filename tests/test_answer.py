"""Answer generation against PostgreSQL, with a fake model."""

from app.ask import (
    ASSISTANT_ANSWER,
    INSUFFICIENT_MESSAGE,
    ErrorEvent,
    FinalEvent,
    TokenEvent,
    answer_question,
)
from app.db import (
    Citation,
    Query,
    QueryContext,
)
from app.providers import (
    FakeEmbedder,
    FakeLLM,
    LLMError,
)
from app.settings import Settings
from tests.test_retrieval import QUESTION_VECTOR, _chunk, _source


def _ready(db, *, github: bool = False):
    source = _source(db)
    source.repo_map = "pkg/app.py — alpha"
    if github:
        source.source_kind = "github"
        source.origin = "acme/app"
        source.commit_sha = "abc123"
    chunk = _chunk(
        db,
        source,
        "pkg/app.py",
        "def alpha():\n    return 1\n",
        symbol_name="alpha",
        symbol_kind="function",
        start_line=1,
        end_line=2,
        embedding=list(QUESTION_VECTOR),
    )
    db.flush()
    return source, chunk


def _run(db, source, question, llm, **settings):
    embedder = FakeEmbedder()
    events = list(
        answer_question(
            db,
            source,
            question,
            settings=Settings(
                _env_file=None, github_token=None, embedding_api_key=None, **settings
            ),
            embedder=embedder,
            llm=llm,
        )
    )
    return events, embedder


def test_answered_query_stores_citation_and_usage(db) -> None:
    source, chunk = _ready(db, github=True)
    llm = FakeLLM("alpha returns 1 [S1].")
    events, _embedder = _run(
        db, source, "What does alpha do?", llm, verify_claims=False
    )
    tokens = [event.text for event in events if isinstance(event, TokenEvent)]
    final = events[-1]
    assert "".join(tokens) == "alpha returns 1 [S1]."
    assert isinstance(final, FinalEvent)
    assert final.status == "answered"
    assert final.sources[0].permalink == (
        "https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2"
    )
    assert llm.max_output_tokens == 1500
    query = db.get(Query, final.query_id)
    assert query.status == "answered"
    assert query.prompt_version == "3"
    assert query.llm_model == "fake-llm"
    assert query.embedding_model == "fake-embedder"
    assert query.input_tokens is not None
    assert query.output_tokens is not None
    assert query.cost_usd is not None
    assert query.first_token_ms is not None
    assert query.latency_ms is not None
    stored = db.query(Citation).filter_by(query_id=query.id).one()
    assert stored.kind == "span"
    assert stored.chunk_id == chunk.id
    assert stored.start_line == 1
    assert stored.end_line == 2
    assert stored.answer_offset == query.answer.index("[S1]")
    trace = (
        db.query(QueryContext)
        .filter_by(query_id=query.id, chunk_id=stored.chunk_id)
        .one()
    )
    assert trace.sent_to_model is True


def test_every_citation_was_sent_to_the_model(db) -> None:
    source, _chunk_row = _ready(db)
    events, _embedder = _run(db, source, "What does alpha do?", FakeLLM("see [S1]."))
    final = events[-1]
    rows = db.query(Citation).filter_by(query_id=final.query_id).all()
    assert rows
    for row in rows:
        trace = db.get(QueryContext, (final.query_id, row.chunk_id))
        assert trace is not None
        assert trace.sent_to_model is True


def test_insufficient_answer_from_the_model(db) -> None:
    source, _chunk_row = _ready(db)
    llm = FakeLLM("INSUFFICIENT_EVIDENCE\nThe file never returns a value.")
    events, _embedder = _run(db, source, "What does alpha do?", llm)
    final = events[-1]
    assert isinstance(final, FinalEvent)
    assert final.status == "insufficient"
    assert final.insufficient_reason == "model"
    assert final.sources == []
    query = db.get(Query, final.query_id)
    assert query.insufficient_reason == "model"
    assert query.answer.startswith("INSUFFICIENT_EVIDENCE")
    assert db.query(Citation).filter_by(query_id=query.id).count() == 0
    assert llm.calls == 1


def test_gated_question_does_not_call_the_model(db) -> None:
    source = _source(db)
    _chunk(
        db,
        source,
        "notes.md",
        "Sign-in uses a password.\n",
        embedding=[1.0, 0.0, 0.0, 0.0],
        file_kind="documentation",
        language="markdown",
    )
    llm = FakeLLM("should not be called [S1].")
    events, _embedder = _run(
        db,
        source,
        "How do people authenticate?",
        llm,
        evidence_distance_threshold=0.2,
    )
    assert events == [
        FinalEvent(
            query_id=events[0].query_id,
            status="insufficient",
            answer=INSUFFICIENT_MESSAGE,
            insufficient_reason="gate",
        )
    ]
    assert llm.calls == 0
    query = db.get(Query, events[0].query_id)
    assert query.status == "insufficient"
    assert query.insufficient_reason == "gate"
    assert query.llm_model is None
    assert db.query(Citation).filter_by(query_id=query.id).count() == 0


def test_provider_error_stores_no_citations(db) -> None:
    source, _chunk_row = _ready(db)
    llm = FakeLLM(error=LLMError("unavailable", "down", retryable=False))
    events, _embedder = _run(db, source, "What does alpha do?", llm)
    assert len(events) == 1
    assert isinstance(events[0], ErrorEvent)
    assert events[0].code == "unavailable"
    query = db.get(Query, events[0].query_id)
    assert query.status == "failed"
    assert query.error_code == "unavailable"
    assert query.answer is None
    assert db.query(Citation).filter_by(query_id=query.id).count() == 0


def test_a_question_about_the_assistant_does_not_search_the_repository(db) -> None:
    source, _chunk_row = _ready(db)
    llm = FakeLLM("INSUFFICIENT_EVIDENCE")
    events, embedder = _run(
        db,
        source,
        "что ты умеешь делать ? какую роль ты выполняешь?",
        llm,
    )
    final = events[-1]
    assert isinstance(final, FinalEvent)
    assert final.status == "answered"
    assert final.answer == ASSISTANT_ANSWER
    assert llm.prompts == []
    assert embedder.calls == 0
    query = db.get(Query, final.query_id)
    assert query.answer == ASSISTANT_ANSWER
    assert db.query(Citation).filter_by(query_id=query.id).count() == 0


def test_later_question_includes_this_chat_and_eval_does_not(db) -> None:
    source, _chunk_row = _ready(db)
    first = FakeLLM("alpha returns 1 [S1].")
    _run(db, source, "What does alpha do?", first)
    assert "<<<HISTORY>>>" not in first.prompts[0]

    second = FakeLLM("It returns 1 [S1].")
    _run(db, source, "Say that more simply.", second)
    assert "What does alpha do?" in second.prompts[0]
    assert "alpha returns 1 [S1]." in second.prompts[0]
    assert second.prompts[0].index("<<<HISTORY>>>") < second.prompts[0].index(
        "<<<QUESTION>>>"
    )
    question_block = second.prompts[0].split("<<<QUESTION>>>", 1)[1]
    assert "Say that more simply." in question_block
    assert "What does alpha do?" not in question_block
    stored = db.query(Query).filter_by(question="Say that more simply.").one()
    assert stored.question == "Say that more simply."

    alone = FakeLLM("alpha returns 1 [S1].")
    list(
        answer_question(
            db,
            source,
            "What does alpha do?",
            settings=Settings(
                _env_file=None, github_token=None, embedding_api_key=None
            ),
            embedder=FakeEmbedder(),
            llm=alone,
            origin="eval",
        )
    )
    assert "<<<HISTORY>>>" not in alone.prompts[0]


def test_a_source_indexed_with_another_embedding_model_is_not_searched(db) -> None:
    source, _chunk_row = _ready(db)
    source.embedding_model = "text-embedding-3-small"
    llm = FakeLLM("alpha returns 1 [S1].")
    events, embedder = _run(
        db, source, "What does alpha do?", llm, embedding_model="text-embedding-3-large"
    )
    assert len(events) == 1
    assert isinstance(events[0], ErrorEvent)
    assert events[0].code == "index_outdated"
    assert "text-embedding-3-small" in events[0].message
    assert llm.calls == 0
    assert embedder.calls == 0


def test_a_source_indexed_with_the_same_model_is_searched(db) -> None:
    source, _chunk_row = _ready(db)
    source.embedding_model = "text-embedding-3-large"
    llm = FakeLLM("alpha returns 1 [S1].")
    events, _embedder = _run(
        db, source, "What does alpha do?", llm, embedding_model="text-embedding-3-large"
    )
    assert isinstance(events[-1], FinalEvent)
