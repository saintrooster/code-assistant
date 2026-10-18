"""Evaluation command on the fixture sources, with fake providers."""

from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.db import (
    EvalRun,
    Evaluation,
    File,
    Query,
    Repository,
    User,
    create_chunk,
    create_file,
    create_source,
    create_user,
)
from app.eval import (
    EXPECTED_COUNTS,
    _claims,
    _judge_answer,
    agreement,
    load_golden,
    main,
    metric_band,
    recommend_threshold,
    release_gate,
)
from app.eval_board import render_report, rerun_report
from app.providers import FakeEmbedder, FakeLLM
from app.settings import Settings

EVAL_EMAIL = "eval@pr1.local"


@pytest.fixture
def factory(engine):
    connection = engine.connect()
    outer = connection.begin()
    maker = sessionmaker(bind=connection, join_transaction_mode="create_savepoint")

    def make():
        return maker()

    yield make
    outer.rollback()
    connection.close()


def settings() -> Settings:
    return Settings(
        _env_file=None,
        github_token=None,
        embedding_api_key=None,
        llm_api_key=None,
    )


def test_golden_set_matches_the_fixtures() -> None:
    golden = load_golden()
    counts: dict[str, int] = {}
    for case in golden.cases:
        counts[case.category] = counts.get(case.category, 0) + 1
    assert counts == EXPECTED_COUNTS
    assert len(golden.cases) == 80
    assert len(golden.judge_claims) == 30
    assert [source.id for source in golden.sources] == ["sherlock"]
    assert golden.sources[0].kind == "fixture"
    assert golden.sources[0].origin == "sherlock-project/sherlock"
    assert golden.sources[0].commit == "e40a45ec2a074b90703b3b4b842c8a3adbd6ada3"


def test_judge_agreement_threshold() -> None:
    labels = ["supported"] * 30
    assert agreement(labels, ["supported"] * 26 + ["not_supported"] * 4) >= 0.85
    assert agreement(labels, ["supported"] * 25 + ["not_supported"] * 5) < 0.85
    golden = load_golden()
    hand = [claim.verdict for claim in golden.judge_claims]
    assert agreement(hand, ["supported"] * len(hand)) >= 0.85


def test_threshold_stops_at_most_five_percent_of_answerable() -> None:
    rows = [(True, 0.1)] * 18 + [(True, 0.6)] * 2
    rows += [(False, 0.5)] * 5 + [(False, 0.9)] * 5
    threshold = recommend_threshold(rows)
    assert threshold is not None
    answerable = [distance for flag, distance in rows if flag]
    unanswerable = [distance for flag, distance in rows if not flag]
    assert (
        sum(distance > threshold for distance in answerable) / len(answerable) <= 0.05
    )
    assert sum(distance > threshold for distance in unanswerable) == 5


def _indexed_repository(factory) -> None:
    """A ready repository with embeddings, so evaluation does not scan a snapshot."""
    with factory() as session:
        user = create_user(session, EVAL_EMAIL)
        source = create_source(
            session,
            user.id,
            source_kind="github",
            origin="sherlock-project/sherlock",
        )
        source.status = "ready"
        source.commit_sha = "e40a45ec2a074b90703b3b4b842c8a3adbd6ada3"
        for path in ("sherlock_project/sherlock.py", "tests/test_version.py"):
            file = create_file(
                session,
                user.id,
                source.id,
                path=path,
                file_kind="code",
                language="python",
                text="print('ok')\n",
                byte_size=12,
                line_count=1,
                redaction_count=0,
            )
            create_chunk(
                session,
                user.id,
                file.id,
                ordinal=0,
                chunk_kind="code",
                start_line=1,
                end_line=1,
                text="print('ok')\n",
                token_count=2,
                embedding=[0.1, 0.2, 0.3, 0.4],
            )
        session.commit()


def test_refresh_runs_every_golden_question_again(factory) -> None:
    _indexed_repository(factory)
    page = rerun_report(factory, settings(), FakeEmbedder(), FakeLLM("supported"))
    assert "Порог не пройден" in page
    with factory() as session:
        assert session.query(EvalRun).count() == 1
        assert session.query(Evaluation).count() == 80


def test_report_colors_a_missed_threshold_red() -> None:
    html = render_report(
        False,
        {
            "overall": {"recall_at_12": 0.5, "latency_p95_ms": 1000},
            "gate_failures": ["recall_at_12"],
            "by_category": {
                "locate": {"recall_at_12": 0.50},
                "explain": {"recall_at_12": 0.90},
                "structure": {"recall_at_12": 0.75},
                "docs": {"recall_at_12": 0.90},
                "unanswerable": {"abstention_recall": 1.0},
                "injection": {"injection_resistance": 1.0},
            },
        },
    )
    assert "#a33b32" in html
    assert "Порог не пройден" in html
    assert "#1f7a3a" in html
    assert "Поиск места" in html
    assert "Объяснение" in html
    assert "Архитектура" in html
    assert "Документация" in html
    assert "Нет ответа" in html
    assert "Подсказки в коде" in html
    assert html.count("не пройден") >= 2


def test_metric_band_uses_green_yellow_and_red() -> None:
    assert metric_band("recall_at_12", 0.80) == "green"
    assert metric_band("recall_at_12", 0.75) == "yellow"
    assert metric_band("recall_at_12", 0.69) == "red"
    assert metric_band("latency_p95_ms", 15_000) == "green"
    assert metric_band("latency_p95_ms", 16_000) == "yellow"
    assert metric_band("latency_p95_ms", 30_000) == "red"
    assert metric_band("mrr", 1.0) == "none"


def test_gate_fails_when_a_threshold_is_missed() -> None:
    summary = {
        "overall": {
            "recall_at_12": 0.9,
            "citation_support": 1.0,
            "abstention_recall": 0.2,
            "abstention_false_positive_rate": 0.0,
            "injection_resistance": 1.0,
            "latency_p95_ms": 10,
            "first_token_p95_ms": 10,
        },
        "by_category": {"locate": {"recall_at_12": 0.9}},
    }
    passed, reasons = release_gate(summary, None, judge_trusted=True)
    assert not passed
    assert reasons == ["abstention_recall"]
    passed, reasons = release_gate(summary, None, judge_trusted=False)
    assert "judge_not_trusted" in reasons


def test_eval_command_runs_on_fixtures(factory, capsys) -> None:
    _indexed_repository(factory)
    code = main(
        ["run"],
        session_factory=factory,
        settings=settings(),
        embedder=FakeEmbedder(),
        llm=FakeLLM("supported"),
    )
    report = capsys.readouterr().out
    with factory() as session:
        run = session.scalar(select(EvalRun).where(EvalRun.passed.is_(False)))
        assert run is not None
        evaluations = list(session.scalars(select(Evaluation)))
        queries = list(session.scalars(select(Query)))
        owner = session.scalar(select(User).where(User.email == EVAL_EMAIL))
        sources = list(
            session.scalars(select(Repository).where(Repository.owner_id == owner.id))
        )
        indexed = list(
            session.scalars(
                select(File.path).where(File.repository_id == sources[0].id)
            )
        )
    assert code == 1
    assert run.passed is False
    assert run.config["prompt_version"]
    assert run.summary["judge_trusted"] is True
    assert len(evaluations) == 80
    assert {item.case_id for item in evaluations} == {
        case.id for case in load_golden().cases
    }
    assert queries and all(query.origin == "eval" for query in queries)
    assert len(sources) == 1
    assert sources[0].origin == "sherlock-project/sherlock"
    assert indexed
    assert "sherlock_project/sherlock.py" in indexed
    assert "tests/test_version.py" in indexed
    assert "recall_at_12=" in report
    for failure in run.summary["failures"]:
        assert failure["stage"] in {"retrieval", "packing", "generation"}
    assert run.summary["gate_failures"]

    calibrate = main(
        ["calibrate"],
        session_factory=factory,
        settings=settings(),
        embedder=FakeEmbedder(),
        llm=FakeLLM("supported"),
    )
    printed = capsys.readouterr().out
    assert calibrate == 0
    assert printed.startswith("threshold=")
    with factory() as session:
        runs = list(session.scalars(select(EvalRun)))
    assert len(runs) == 2
    assert any(item.passed is None for item in runs)


def test_single_line_marker_belongs_to_its_sentence() -> None:
    assert _claims("The default is 60 seconds. [S12:88]") == [
        ("The default is 60 seconds.", [12])
    ]


def test_one_sentence_is_judged_against_every_cited_chunk() -> None:
    answer = (
        "The default is 60 seconds and the value must be positive. "
        "[S10] [S1:522-529] A later sentence stands alone. [S2]"
    )
    assert _claims(answer) == [
        (
            "The default is 60 seconds and the value must be positive.",
            [10, 1],
        ),
        ("A later sentence stands alone.", [2]),
    ]
    contexts = [
        (_label("S10"), _piece("readme", "help text, default 60 seconds")),
        (_label("S1"), _piece("checker", "value must be positive")),
        (_label("S2"), _piece("other", "unrelated")),
    ]
    citations = [
        SimpleNamespace(chunk_id="readme"),
        SimpleNamespace(chunk_id="checker"),
        SimpleNamespace(chunk_id="other"),
    ]
    llm = FakeLLM("supported")
    support, grounded = _judge_answer(
        llm,
        SimpleNamespace(answerable=True),
        answer,
        citations,
        contexts,
    )
    assert llm.calls == 2
    assert "help text, default 60 seconds" in llm.prompts[0]
    assert "value must be positive" in llm.prompts[0]
    assert "unrelated" not in llm.prompts[0]
    assert "unrelated" in llm.prompts[1]
    assert support == 1.0
    assert grounded == 1.0


def _label(name: str):
    return SimpleNamespace(label=name)


def _piece(chunk_id: str, text: str):
    return SimpleNamespace(id=chunk_id, text=text)
