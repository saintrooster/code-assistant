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
