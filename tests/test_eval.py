"""Evaluation command on the fixture sources, with fake providers."""

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.db.models import EvalRun, Evaluation, Query, Repository, SourceUpload, User
from app.eval.judge import agreement
from app.eval.run import main
from app.eval.schema import EXPECTED_COUNTS, load_golden
from app.eval.score import recommend_threshold, release_gate
from app.providers.embeddings import FakeEmbedder
from app.providers.llm import FakeLLM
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
    assert {source.kind for source in golden.sources if source.id == "docs"} == {
        "documentation"
    }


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
        upload = session.get(SourceUpload, _docs_id(sources))
    assert code == 1
    assert run.passed is False
    assert run.config["prompt_version"]
    assert run.summary["judge_trusted"] is True
    assert len(evaluations) == 80
    assert {item.case_id for item in evaluations} == {
        case.id for case in load_golden().cases
    }
    assert queries and all(query.origin == "eval" for query in queries)
    assert len(sources) == 4
    assert upload is not None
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


def _docs_id(sources: list[Repository]):
    for source in sources:
        if source.origin == "docs-guide":
            return source.id
    raise AssertionError("docs source was not indexed")
