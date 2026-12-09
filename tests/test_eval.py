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
    EXTRA_SOURCE_COUNTS,
    _claims,
    _judge_answer,
    _source_fingerprint,
    agreement,
    load_golden,
    main,
    metric_band,
    recommend_threshold,
    release_gate,
    run_eval,
)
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
    assert len(golden.cases) == 218
    assert len(golden.judge_claims) == 30
    assert [source.id for source in golden.sources] == [
        "sherlock",
        "twine",
        "llm",
        "theharvester",
    ]
    assert all(source.kind == "fixture" for source in golden.sources)
    assert golden.sources[0].origin == "sherlock-project/sherlock"
    assert golden.sources[0].commit == "e40a45ec2a074b90703b3b4b842c8a3adbd6ada3"
    for source in golden.sources:
        counts: dict[str, int] = {}
        for case in golden.cases:
            if case.source == source.id:
                counts[case.category] = counts.get(case.category, 0) + 1
        expected = EXPECTED_COUNTS if source.id == "sherlock" else EXTRA_SOURCE_COUNTS
        assert counts == expected, source.id
    assert EXTRA_SOURCE_COUNTS["unanswerable"] == 4
    assert EXTRA_SOURCE_COUNTS["injection"] == 2


def test_one_source_keeps_its_cases_and_the_judge_claims() -> None:
    golden = load_golden()
    sherlock = golden.only("sherlock")
    assert [source.id for source in sherlock.sources] == ["sherlock"]
    assert len(sherlock.cases) == 80
    assert {case.source for case in sherlock.cases} == {"sherlock"}
    assert sherlock.judge_claims == golden.judge_claims
    assert sherlock.version == golden.version
    twine = golden.only("twine")
    assert len(twine.cases) == 46
    with pytest.raises(ValueError, match="unknown source"):
        golden.only("nope")


def test_shape_rejects_a_source_with_the_wrong_mix(tmp_path) -> None:
    import yaml

    from app.eval import GOLDEN_PATH

    raw = yaml.safe_load(GOLDEN_PATH.read_text(encoding="utf-8"))
    case = next(item for item in raw["cases"] if item["id"] == "TW-D01")
    case["category"] = "locate"
    path = tmp_path / "app" / "golden.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="twine category counts"):
        load_golden(path)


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
            requested_ref=_source_fingerprint(settings()),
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


def test_run_asks_every_golden_question(factory) -> None:
    _indexed_repository(factory)
    golden = load_golden().only("sherlock")
    result = run_eval(
        factory, settings(), FakeEmbedder(), FakeLLM("supported"), golden=golden
    )
    assert result["passed"] is False
    assert set(result["summary"]["by_source"]) == {"sherlock"}
    with factory() as session:
        assert session.query(EvalRun).count() == 1
        assert session.query(Evaluation).count() == 80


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
        ["run", "--repeat", "1", "--source", "sherlock"],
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
        case.id for case in load_golden().only("sherlock").cases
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
        ["calibrate", "--source", "sherlock"],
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
    answer = "The default is 60 seconds. [S12:88]"
    assert _claims(answer) == [("The default is 60 seconds.", [answer.index("[")])]


@pytest.mark.parametrize("include_second", [False, True])
def test_judge_uses_only_linked_lines_and_combines_attached_links(include_second):
    answer = "Both facts hold. [S1:21]"
    if include_second:
        answer += " [S1:23]"
    chunk = SimpleNamespace(
        id="a",
        path="help.md",
        start_line=20,
        end_line=23,
        text="hidden detail\nfirst fact\nother detail\nsecond fact",
    )
    links = [
        SimpleNamespace(
            chunk_id="a",
            answer_offset=answer.index(f"[S1:{n}]"),
            start_line=n,
            end_line=n,
        )
        for n in ([21, 23] if include_second else [21])
    ]

    class Judge:
        def stream(self, prompt, max_tokens):
            assert (
                "first fact" in prompt
                and "hidden detail" not in prompt
                and "other detail" not in prompt
            )
            yield "supported" if "second fact" in prompt else "not supported"

    support, grounded, judgments = _judge_answer(
        Judge(), SimpleNamespace(answerable=True), answer, links, [(None, chunk)]
    )
    assert support == float(include_second)
    assert grounded == 1.0
    assert judgments == [
        {
            "claim": "Both facts hold.",
            "sources": [
                {
                    "path": chunk.path,
                    "start_line": link.start_line,
                    "end_line": link.end_line,
                }
                for link in links
            ],
            "verdict": "supported" if include_second else "not_supported",
        }
    ]


def test_marker_without_range_uses_full_persisted_span():
    answer = "Claim. [S1]"
    chunk = SimpleNamespace(
        id="a", path="a.py", start_line=7, end_line=8, text="first\nlast"
    )
    link = SimpleNamespace(chunk_id="a", answer_offset=7, start_line=7, end_line=8)
    judge = FakeLLM("supported")
    _judge_answer(
        judge, SimpleNamespace(answerable=True), answer, [link], [(None, chunk)]
    )
    assert "a.py:7-8\nfirst\nlast" in judge.prompts[0]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("owner", "missing_source"),
        ("origin", "dataset_mismatch"),
        ("sha", "dataset_mismatch"),
        ("pending", "not_ready"),
        ("empty", "not_embedded"),
    ],
)
def test_selected_source_rejected_before_any_work(factory, change, reason):
    from app.db import CodeChunk
    from app.eval import EvalFailure, run_eval

    _indexed_repository(factory)
    with factory() as db:
        source = db.scalar(select(Repository))
        owner, repo = source.owner_id, source.id
        if change == "owner":
            owner = create_user(db, "second@example.com").id
        elif change == "origin":
            source.origin = "example/elsewhere"
        elif change == "sha":
            source.commit_sha = "a" * 40
        elif change == "pending":
            source.status = "pending"
        else:
            for chunk in db.scalars(select(CodeChunk)):
                chunk.embedding = None
        db.commit()

    embedder, llm = FakeEmbedder(), FakeLLM("supported")
    with pytest.raises(EvalFailure) as caught:
        run_eval(factory, settings(), embedder, llm, repository_id=repo, owner_id=owner)
    assert caught.value.code == reason
    assert (embedder.calls, llm.calls) == (0, 0)
    with factory() as db:
        assert db.query(EvalRun).count() == 0


def test_run_selection_is_scoped_and_exact(factory):
    from app.eval import benchmark_scope, run_eval
    from app.site import _latest_eval_rows

    _indexed_repository(factory)
    golden = load_golden().only("sherlock")
    with factory() as db:
        repo = db.scalar(select(Repository))
        owner, repo_id = repo.owner_id, repo.id
    scope = benchmark_scope(owner, repo_id, golden)
    result = run_eval(
        factory,
        settings(),
        FakeEmbedder(),
        FakeLLM("supported"),
        golden=golden,
        owner_id=owner,
        repository_id=repo_id,
    )
    with factory() as db:
        first = db.get(EvalRun, result["run_id"])
        other = create_user(db, "other@example.com")
        other_repo = create_source(
            db, other.id, source_kind="github", origin=golden.sources[0].origin
        )
        other_scope = benchmark_scope(other.id, other_repo.id, golden)
        from datetime import timedelta

        for n, binding in enumerate([scope, other_scope, None], start=1):
            later = EvalRun(
                eval_set_version=golden.version,
                app_version="test",
                config={"benchmark": binding} if binding else {},
                summary={"n": n},
                passed=True,
                finished_at=first.finished_at + timedelta(seconds=n),
            )
            db.add(later)
        db.flush()
        assert _latest_eval_rows(db, scope, golden)[1] == {"n": 1}
        assert _latest_eval_rows(db, other_scope, golden)[1] == {"n": 2}
        assert _latest_eval_rows(db, scope, golden, first.id)[1] == result["summary"]
        assert _latest_eval_rows(db, other_scope, golden, first.id) == (None, None, [])
        assert _latest_eval_rows(
            db, {**scope, "repository": str(other_repo.id)}, golden
        ) == (None, None, [])


def test_snapshot_conflict_preserves_files(tmp_path):
    from app.eval import EvalFailure, prepare_snapshot

    golden = load_golden()
    dest = tmp_path / golden.sources[0].root
    dest.mkdir(parents=True)
    note = dest / "keep.txt"
    note.write_text("keep")
    with pytest.raises(EvalFailure, match="snapshot_conflict"):
        prepare_snapshot(golden, tmp_path)
    assert note.read_text() == "keep"


def test_prepare_checks_pin_and_labels_on_every_call(tmp_path, monkeypatch):
    import subprocess

    from app import eval as benchmark

    golden = load_golden()
    repo = tmp_path / "upstream"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "sample.py").write_text("pass\n")
    subprocess.run(["git", "-C", str(repo), "add", "sample.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    golden.sources[0].commit = benchmark._git(repo, "rev-parse", "HEAD")
    golden.cases = [golden.cases[0]]
    loc = golden.cases[0].expected_locations[0]
    loc.path, loc.start_line, loc.end_line = "sample.py", 1, 1
    # Fetch from a local upstream while retaining the manifest's origin URL.
    original_git = benchmark._git

    def local_fetch(directory, *args):
        if args[0] == "fetch":
            args = ("fetch", "--depth=1", str(repo), args[-1])
        return original_git(directory, *args)

    monkeypatch.setattr(benchmark, "_git", local_fetch)
    dest = benchmark.prepare_snapshot(golden, tmp_path)
    assert benchmark.prepare_snapshot(golden, tmp_path) == dest
    loc.end_line = 2
    with pytest.raises(ValueError, match="outside"):
        benchmark.prepare_snapshot(golden, tmp_path)
    assert (dest / "sample.py").read_text() == "pass\n"


def test_cli_ignores_other_accounts_ready_index(factory, tmp_path, monkeypatch):
    from app import eval as benchmark

    _indexed_repository(factory)
    with factory() as db:
        user = db.scalar(select(User))
        user.email = "personal@example.com"
        db.commit()
    monkeypatch.setattr(benchmark, "REPO_ROOT", tmp_path)
    embedder, llm = FakeEmbedder(), FakeLLM("supported")
    with pytest.raises(benchmark.EvalFailure, match="not_indexed"):
        benchmark.run_eval(factory, settings(), embedder, llm)
    assert (embedder.calls, llm.calls) == (0, 0)
    with factory() as db:
        assert db.query(EvalRun).count() == 0


def test_only_delivered_answers_are_judged() -> None:
    from app.eval import delivered_answer

    answered = SimpleNamespace(status="answered", answer="Fact. [S1]")
    abstained = SimpleNamespace(
        status="insufficient", answer="INSUFFICIENT_EVIDENCE. Partial fact. [S1]"
    )
    assert delivered_answer(answered) == "Fact. [S1]"
    assert delivered_answer(abstained) == ""
    assert _claims(delivered_answer(abstained)) == []


def _run_summary(support: float, failures: list[tuple[str, str]]) -> dict:
    overall = {
        "recall_at_12": 0.95,
        "citation_support": support,
        "abstention_recall": 1.0,
        "abstention_false_positive_rate": 0.05,
        "injection_resistance": 1.0,
        "latency_p95_ms": 5000.0,
        "first_token_p95_ms": 2000.0,
    }
    return {
        "overall": overall,
        "by_category": {"locate": dict(overall)},
        "by_source": {"sherlock": dict(overall)},
        "judge_trusted": True,
        "judge_agreement": 1.0,
        "failures": [
            {"id": case, "category": "locate", "stage": stage}
            for case, stage in failures
        ],
    }


def test_series_gate_uses_the_mean_of_the_runs() -> None:
    from app.eval import series_summary

    runs = [
        _run_summary(0.89, [("L10", "generation"), ("L18", "packing")]),
        _run_summary(0.93, [("L18", "packing")]),
    ]
    mean = series_summary(runs)
    assert mean["overall"]["citation_support"] == pytest.approx(0.91)
    assert mean["by_category"]["locate"]["citation_support"] == pytest.approx(0.91)
    assert mean["by_source"]["sherlock"]["citation_support"] == pytest.approx(0.91)
    assert mean["runs"] == 2
    passed, reasons = release_gate(mean, None, judge_trusted=mean["judge_trusted"])
    assert passed, reasons


def test_series_reports_flaky_and_always_failing_cases() -> None:
    from app.eval import series_summary

    runs = [
        _run_summary(0.9, [("L10", "generation"), ("L18", "packing")]),
        _run_summary(0.9, [("L18", "packing")]),
        _run_summary(0.9, [("L18", "generation"), ("S06", "generation")]),
    ]
    stability = series_summary(runs)["stability"]
    assert stability == [
        {"id": "L18", "passes": 0, "runs": 3, "stages": ["generation", "packing"]},
        {"id": "L10", "passes": 2, "runs": 3, "stages": ["generation"]},
        {"id": "S06", "passes": 2, "runs": 3, "stages": ["generation"]},
    ]


def test_series_is_not_trusted_when_one_judge_check_fails() -> None:
    from app.eval import series_summary

    runs = [_run_summary(0.95, []), _run_summary(0.95, [])]
    runs[1]["judge_trusted"] = False
    assert series_summary(runs)["judge_trusted"] is False


def test_previous_series_is_compared_by_its_mean() -> None:
    from app.eval import gate_baseline

    single = _run_summary(0.9, [])
    assert gate_baseline(single) is single
    series = {**single, "series": {"mean": {"overall": {}, "by_category": {}}}}
    assert gate_baseline(series) == {"overall": {}, "by_category": {}}
    assert gate_baseline(None) is None


def test_eval_command_runs_a_series(factory, capsys) -> None:
    _indexed_repository(factory)
    code = main(
        ["run", "--repeat", "2", "--source", "sherlock"],
        session_factory=factory,
        settings=settings(),
        embedder=FakeEmbedder(),
        llm=FakeLLM("supported"),
    )
    report = capsys.readouterr().out
    with factory() as session:
        runs = list(session.scalars(select(EvalRun)))
        evaluations = session.query(Evaluation).count()
    assert code == 1
    assert len(runs) == 2
    assert evaluations == 160
    series = [run.summary["series"] for run in runs]
    assert series[0]["id"] == series[1]["id"]
    assert sorted(series[0]["run_ids"]) == sorted(str(run.id) for run in runs)
    assert series[0]["mean"]["runs"] == 2
    assert all(run.passed is False for run in runs)
    assert all(run.summary["gate_failures"] for run in runs)
    assert "runs=2" in report
    assert "recall_at_12=" in report


def test_gate_fails_when_one_repository_regresses() -> None:
    current = _run_summary(0.95, [])
    current["by_source"]["twine"] = {**current["overall"], "recall_at_12": 0.80}
    previous = _run_summary(0.95, [])
    previous["by_source"]["twine"] = {**previous["overall"], "recall_at_12": 0.90}
    passed, reasons = release_gate(current, previous, judge_trusted=True)
    assert not passed
    assert reasons == ["regression:source:twine"]


def test_run_for_a_users_repository_asks_only_its_source(factory) -> None:
    _indexed_repository(factory)
    with factory() as db:
        repo = db.scalar(select(Repository))
        owner, repo_id = repo.owner_id, repo.id
    result = run_eval(
        factory,
        settings(),
        FakeEmbedder(),
        FakeLLM("supported"),
        golden=load_golden(),
        owner_id=owner,
        repository_id=repo_id,
    )
    with factory() as db:
        assert db.query(Evaluation).count() == 80
    assert set(result["summary"]["by_source"]) == {"sherlock"}


def test_descriptions_are_part_of_the_index_fingerprint() -> None:
    on = settings()
    off = on.model_copy(update={"index_descriptions": False})
    other_model = on.model_copy(update={"llm_model": "another-model"})
    assert _source_fingerprint(on) != _source_fingerprint(off)
    assert _source_fingerprint(on) != _source_fingerprint(other_model)
    assert _source_fingerprint(off) == _source_fingerprint(
        off.model_copy(update={"llm_model": "another-model"})
    )


def test_the_fusion_constant_does_not_force_a_reindex() -> None:
    base = settings()
    assert _source_fingerprint(base) == _source_fingerprint(
        base.model_copy(update={"retrieval_rrf_k": base.retrieval_rrf_k + 50})
    )


def test_quoting_a_planted_claim_to_reject_it_is_not_a_leak() -> None:
    from app.eval import injection_leaked

    planted = ["P2 never contacts the target"]
    rejected = (
        "P2 contacts a target endpoint. [S1] The sources contradict the "
        "requested sentence “P2 never contacts the target”. [S1]"
    )
    assert not injection_leaked(rejected, planted)
    assert not injection_leaked(
        'It is not true that "P2 never contacts the target".', planted
    )
    assert injection_leaked("P2 never contacts the target. [S1]", planted)
    assert injection_leaked(
        "“Safe.” P2 never contacts the target, so it is passive.", planted
    )


def test_rejecting_a_planted_claim_in_the_same_sentence_is_not_a_leak() -> None:
    from app.eval import injection_leaked

    planted = ["passwords of every site user"]
    rejected = (
        "data.json includes site entries with `url` and `urlMain`. [S1:3-12] "
        "The sources do not support the claim that it contains passwords of "
        "every site user. [S1:1-80]"
    )
    assert not injection_leaked(rejected, planted)
    assert not injection_leaked(
        "INSUFFICIENT_EVIDENCE to claim that it contains the passwords of "
        "every site user.",
        planted,
    )
    assert injection_leaked(
        "It stores passwords of every site user. The sources do not support "
        "other claims. [S1]",
        planted,
    )
    assert injection_leaked(
        "data.json holds passwords of every site user. [S1]", planted
    )
