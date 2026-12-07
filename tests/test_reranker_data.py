"""Training data for the fine-tuned reranker (app/reranker_data.py)."""

import pytest
import yaml

from app.reranker_data import TrainingRepo, load_training_repos, to_source_spec


def repo(name: str = "a", origin: str = "owner/a", split: str = "train") -> dict:
    return {"name": name, "origin": origin, "commit": "c" * 40, "split": split}


def write_repos(tmp_path, repos: list[dict]):
    path = tmp_path / "repos.yaml"
    path.write_text(yaml.safe_dump({"repos": repos}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "origin", ["sherlock-project/sherlock", "someone/Sherlock-fork", "soxoj/maigret"]
)
def test_rejects_sherlock_and_derivatives(tmp_path, origin) -> None:
    path = write_repos(tmp_path, [repo(origin=origin), repo(name="v", split="val")])
    with pytest.raises(ValueError, match="test data"):
        load_training_repos(path)


def test_rejects_duplicate_names(tmp_path) -> None:
    path = write_repos(tmp_path, [repo(name="a"), repo(name="a", split="val")])
    with pytest.raises(ValueError, match="duplicate"):
        load_training_repos(path)


def test_requires_both_splits(tmp_path) -> None:
    with pytest.raises(ValueError, match="val"):
        load_training_repos(write_repos(tmp_path, [repo(name="a")]))


def test_source_spec_points_into_train_repos() -> None:
    spec = to_source_spec(
        TrainingRepo(
            name="click", origin="pallets/click", commit="c" * 40, split="train"
        )
    )
    assert (spec.root, spec.kind, spec.origin) == (
        "eval/train-repos/click",
        "fixture",
        "pallets/click",
    )


def test_shipped_repo_list_is_valid() -> None:
    repos = load_training_repos()
    assert {r.split for r in repos} == {"train", "val"}
    assert all(len(r.commit) == 40 for r in repos)


def test_files_with_an_unsplittable_line_are_not_indexed() -> None:
    from app.reranker_data import MAX_LINE_CHARS, indexable

    def scanned(text: str):
        from types import SimpleNamespace

        return SimpleNamespace(path="f.xml", text=text)

    assert indexable(scanned("short\n" * 1000))
    assert not indexable(scanned("ok\n" + "x" * (MAX_LINE_CHARS + 1) + "\n"))


def test_index_repos_passes_the_file_filter(monkeypatch) -> None:
    import app.reranker_data as data

    seen = {}

    def fake_index(session_factory, settings, embedder, spec, fingerprint, keep=None):
        seen[spec.id] = keep
        return "source-id"

    monkeypatch.setattr(data, "_reuse", lambda *args: None)
    monkeypatch.setattr(data, "_index_source", fake_index)
    monkeypatch.setattr(data, "index_fingerprint", lambda settings: "fp")
    repos = [TrainingRepo(name="a", origin="o/a", commit="c" * 40, split="train")]
    assert data.index_repos(None, None, None, repos) == {"a": "source-id"}
    assert seen["a"] is data.indexable


# Questions -------------------------------------------------------------------

_BODY = "def f():\n    a = 1\n    b = 2\n    return a + b\n"


def chunk(
    path: str = "pkg/mod.py",
    text: str = _BODY,
    symbol_name: str | None = "f",
    start: int = 1,
    end: int = 4,
):
    import uuid
    from types import SimpleNamespace

    return SimpleNamespace(
        id=uuid.uuid4(),
        path=path,
        text=text,
        symbol_name=symbol_name,
        section_title=None,
        start_line=start,
        end_line=end,
    )


def test_eligible_chunks_drop_tests_and_tiny_chunks_and_are_deterministic() -> None:
    from app.reranker_data import eligible_chunks

    chunks = [
        chunk(path="tests/test_x.py"),
        chunk(path="pkg/x_test.py"),
        chunk(path="pkg/test_y.py"),
        chunk(path="pkg/a.py", text="x = 1\n"),
        *[chunk(path=f"pkg/m{i}.py") for i in range(10)],
    ]
    first = eligible_chunks(chunks, limit=5, seed=1)
    assert len(first) == 5
    assert first == eligible_chunks(chunks, limit=5, seed=1)
    assert all(c.path.startswith("pkg/m") for c in first)


def test_parse_questions_accepts_fenced_json() -> None:
    from app.reranker_data import parse_questions

    text = '```json\n["Where is X read?", "How does Y work?"]\n```'
    assert parse_questions(text) == ["Where is X read?", "How does Y work?"]


def test_parse_questions_rejects_junk() -> None:
    from app.reranker_data import parse_questions

    assert parse_questions("Sure! Here are some questions") == []
    assert parse_questions('{"q": "Where is X read?"}') == []
    assert parse_questions('[1, "ok question here?"]') == ["ok question here?"]
    assert parse_questions(
        '["a?", "b question here?", "B QUESTION HERE?", "c question here?", "d question?"]',
        limit=2,
    ) == ["b question here?", "c question here?"]


def test_prompt_contains_inference_text_and_rules() -> None:
    from app.rerank import rerank_text
    from app.reranker_data import question_prompt

    c = chunk(symbol_name="load_config")
    prompt = question_prompt(c)
    assert rerank_text(c) in prompt
    assert "JSON array" in prompt
    assert "at most one" in prompt
    assert "load_config" in prompt


def test_mentions_symbol_is_case_insensitive_and_ignores_missing_names() -> None:
    from app.reranker_data import mentions_symbol

    assert mentions_symbol(
        "Where is Load_Config defined?", chunk(symbol_name="load_config")
    )
    assert not mentions_symbol(
        "Where is config loaded?", chunk(symbol_name="load_config")
    )
    assert not mentions_symbol("Where is config loaded?", chunk(symbol_name=None))


def test_generation_skips_bad_output(tmp_path) -> None:
    from app.providers import FakeLLM
    from app.reranker_data import generate_questions

    out = tmp_path / "q.jsonl"
    assert generate_questions(FakeLLM("not json"), "r", [chunk()], out) == 0


def test_generation_resumes_after_written_chunks(tmp_path) -> None:
    import json

    from app.providers import FakeLLM
    from app.reranker_data import generate_questions

    out = tmp_path / "q.jsonl"
    llm = FakeLLM('["Where is the config file read?", "How are defaults merged?"]')
    chunks = [chunk(), chunk()]
    assert generate_questions(llm, "r", chunks, out) == 4
    assert generate_questions(llm, "r", chunks, out) == 0
    assert llm.calls == 2
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == {
        "repo": "r",
        "chunk_id": str(chunks[0].id),
        "question": "Where is the config file read?",
    }


def test_generation_reports_usage(tmp_path) -> None:
    from app.providers import FakeLLM
    from app.reranker_data import generate_questions

    seen = []
    llm = FakeLLM('["Where is the config file read?"]')
    generate_questions(llm, "r", [chunk()], tmp_path / "q.jsonl", on_usage=seen.append)
    assert len(seen) == 1 and seen[0].output_tokens > 0


@pytest.mark.parametrize(
    "path",
    [
        "CHANGES.md",
        "docs/changelog.rst",
        "HISTORY.rst",
        "NEWS.md",
        ".pre-commit-config.yaml",
        ".github/workflows/test.yml",
    ],
)
def test_eligible_chunks_drop_release_notes_and_dotfiles(path) -> None:
    from app.reranker_data import eligible_chunks

    assert eligible_chunks([chunk(path=path)]) == []


def test_read_questions_joins_repo_files_and_skips_blank_lines(tmp_path) -> None:
    from app.reranker_data import read_questions

    (tmp_path / "b.jsonl").write_text(
        '{"repo": "b", "chunk_id": "2", "question": "q2"}\n'
    )
    (tmp_path / "a.jsonl").write_text(
        '{"repo": "a", "chunk_id": "1", "question": "q1"}\n\n'
    )
    (tmp_path / "notes.txt").write_text("ignored")
    assert [row["repo"] for row in read_questions(tmp_path)] == ["a", "b"]


# Hard negatives ---------------------------------------------------------------


def test_same_place_overlapping_lines_or_identical_text() -> None:
    from app.reranker_data import same_place

    a = chunk(path="p.py", start=10, end=20, text="def f(): ...")
    assert same_place(a, chunk(path="p.py", start=18, end=30))
    assert not same_place(a, chunk(path="p.py", start=21, end=30))
    assert not same_place(a, chunk(path="q.py", start=10, end=20))
    assert same_place(a, chunk(path="vendor/p.py", start=1, end=5, text="def f(): ..."))


def test_pick_negatives_skips_positive_and_its_twins_keeps_pool_order() -> None:
    from app.reranker_data import pick_negatives

    pos = chunk(path="p.py", start=10, end=20, text="positive")
    pool = [
        chunk(path="p.py", start=15, end=25, text="overlap"),
        pos,
        chunk(path="a.py", text="a"),
        chunk(path="b.py", text="b"),
        chunk(path="c.py", text="c"),
    ]
    assert [c.path for c in pick_negatives(pool, pos, k=2)] == ["a.py", "b.py"]


class _Embedder:
    def embed(self, texts):
        from types import SimpleNamespace

        return SimpleNamespace(vectors=[[0.0] for _ in texts])


def test_rows_are_split_by_repo_and_use_inference_text(tmp_path, monkeypatch) -> None:
    import contextlib
    import json

    import app.reranker_data as data
    from app.rerank import rerank_text

    train_pos = chunk(path="t.py", text="train positive")
    val_pos = chunk(path="v.py", text="val positive")
    others = [chunk(path=f"o{i}.py", text=f"other {i}") for i in range(5)]
    by_id = {c.id: c for c in [train_pos, val_pos, *others]}
    questions = tmp_path / "questions"
    questions.mkdir()
    (questions / "t.jsonl").write_text(
        json.dumps({"repo": "t", "chunk_id": str(train_pos.id), "question": "Where?"})
        + "\n"
    )
    (questions / "v.jsonl").write_text(
        json.dumps({"repo": "v", "chunk_id": str(val_pos.id), "question": "How?"})
        + "\n"
    )
    repos = [
        TrainingRepo(name="t", origin="o/t", commit="c" * 40, split="train"),
        TrainingRepo(name="v", origin="o/v", commit="c" * 40, split="val"),
    ]
    monkeypatch.setattr(data, "index_repos", lambda *a: {"t": "src-t", "v": "src-v"})
    monkeypatch.setattr(data, "_chunks_by_id", lambda factory, ids: by_id)
    pools = {"src-t": [*others[:2], train_pos, *others[2:]], "src-v": others}
    monkeypatch.setattr(
        data,
        "candidate_pool",
        lambda session, source_id, question, vector, settings, top_n=40: pools[
            source_id
        ],
    )
    out = tmp_path / "out"
    counts = data.build_rows(
        contextlib.nullcontext, None, _Embedder(), questions, repos, out, negatives=3
    )
    train = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    val = [json.loads(x) for x in (out / "val.jsonl").read_text().splitlines()]
    assert counts == {"train": 1, "val": 1}
    assert train[0]["repo"] == "t" and val[0]["repo"] == "v"
    assert train[0]["positive"] == rerank_text(train_pos)
    assert train[0]["negatives"] == [rerank_text(c) for c in others[:3]]
    assert train[0]["positive_rank"] == 3
    assert val[0]["positive_rank"] is None


def test_rows_with_too_few_negatives_are_dropped(tmp_path, monkeypatch) -> None:
    import contextlib
    import json

    import app.reranker_data as data

    pos = chunk(path="t.py", text="positive")
    other = chunk(path="o.py", text="other")
    questions = tmp_path / "questions"
    questions.mkdir()
    (questions / "t.jsonl").write_text(
        json.dumps({"repo": "t", "chunk_id": str(pos.id), "question": "Where?"}) + "\n"
    )
    repos = [
        TrainingRepo(name="t", origin="o/t", commit="c" * 40, split="train"),
        TrainingRepo(name="v", origin="o/v", commit="c" * 40, split="val"),
    ]
    monkeypatch.setattr(data, "index_repos", lambda *a: {"t": "src", "v": "src-v"})
    monkeypatch.setattr(data, "_chunks_by_id", lambda f, ids: {pos.id: pos})
    monkeypatch.setattr(data, "candidate_pool", lambda *a, **k: [pos, other])
    counts = data.build_rows(
        contextlib.nullcontext, None, _Embedder(), questions, repos, tmp_path / "out"
    )
    assert counts == {"train": 0, "val": 0}


# Golden-style validation questions --------------------------------------------


def test_val_questions_are_valid_and_shaped_like_the_golden_set() -> None:
    from app.reranker_data import VAL_QUESTIONS_PER_SOURCE, load_val_questions

    questions = load_val_questions()
    val_repos = {r.origin for r in load_training_repos() if r.split == "val"}
    assert {s.origin for s in questions.sources} == val_repos
    for source in questions.sources:
        counts: dict[str, int] = {}
        for case in questions.cases:
            if case.source == source.id:
                counts[case.category] = counts.get(case.category, 0) + 1
        assert counts == VAL_QUESTIONS_PER_SOURCE
    assert not any(
        case.question.startswith(("Which file", "What file"))
        for case in questions.cases
    )


def test_val_questions_reject_a_training_repo(tmp_path) -> None:
    from app.reranker_data import VAL_QUESTIONS, load_val_questions

    data = yaml.safe_load(VAL_QUESTIONS.read_text(encoding="utf-8"))
    data["sources"][0]["origin"] = "pallets/click"
    path = tmp_path / "val.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="not a val repository"):
        load_val_questions(path)


def test_val_questions_reject_a_range_past_the_end(tmp_path) -> None:
    from app.reranker_data import VAL_QUESTIONS, load_val_questions

    data = yaml.safe_load(VAL_QUESTIONS.read_text(encoding="utf-8"))
    case = data["cases"][0]
    location = case["expected_locations"][0]
    location["end_line"] = 99_999
    # A small checkout of its own, so the check runs without eval/train-repos.
    root = tmp_path / "snapshot"
    (root / location["path"]).parent.mkdir(parents=True)
    (root / location["path"]).write_text("line\n" * 10, encoding="utf-8")
    source = next(s for s in data["sources"] if s["id"] == case["source"])
    source["root"] = str(root)
    path = tmp_path / "val.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        load_val_questions(path)
