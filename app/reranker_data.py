"""Training data for a code-tuned cross-encoder reranker.

    python -m app.reranker_data fetch      # clone training/repos.yaml snapshots
    python -m app.reranker_data index      # index them like any other source

Sherlock and the golden set are the test set: they are never used here.
"""

import argparse
import uuid
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.db import CodeChunk
from app.eval import (
    REPO_ROOT,
    EvalFailure,
    SourceSpec,
    _index_source,
    _reuse,
    checkout_snapshot,
    index_fingerprint,
)
from app.providers import Embedder
from app.settings import Settings

TRAINING_REPOS = REPO_ROOT / "training" / "repos.yaml"
TRAIN_REPOS_DIR = "eval/train-repos"
# Test data: Sherlock and the projects derived from it.
HELD_OUT_ORIGINS = ("soxoj/maigret",)
# A line the chunker cannot split and the embedding model cannot take
# (minified or generated data, e.g. a one-line XML fixture). Such files are
# left out of the training index.
MAX_LINE_CHARS = 10_000


class TrainingRepo(BaseModel):
    name: str
    origin: str
    commit: str
    split: Literal["train", "val"]


def _is_test_data(origin: str) -> bool:
    folded = origin.casefold()
    return "sherlock" in folded or folded in HELD_OUT_ORIGINS


def load_training_repos(path: Path = TRAINING_REPOS) -> list[TrainingRepo]:
    """The pinned training and validation repositories."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    repos = [TrainingRepo.model_validate(item) for item in raw.get("repos", [])]
    names: set[str] = set()
    for repo in repos:
        if _is_test_data(repo.origin):
            raise ValueError(f"{repo.origin} is test data and cannot be trained on")
        if repo.name in names:
            raise ValueError(f"duplicate repository name {repo.name!r}")
        names.add(repo.name)
    for split in ("train", "val"):
        if not any(repo.split == split for repo in repos):
            raise ValueError(f"no {split} repository in {path}")
    return repos


def to_source_spec(repo: TrainingRepo) -> SourceSpec:
    return SourceSpec(
        id=repo.name,
        kind="fixture",
        root=f"{TRAIN_REPOS_DIR}/{repo.name}",
        origin=repo.origin,
        commit=repo.commit,
    )


def indexable(file) -> bool:
    """False for a file with a line too long to chunk and embed."""
    return all(len(line) <= MAX_LINE_CHARS for line in file.text.split("\n"))


def fetch_repos(repos: list[TrainingRepo]) -> None:
    for repo in repos:
        spec = to_source_spec(repo)
        checkout_snapshot(spec, REPO_ROOT / spec.root)
        print(f"{repo.name}: {repo.origin}@{repo.commit[:7]}")


def index_repos(
    session_factory, settings: Settings, embedder, repos: list[TrainingRepo]
) -> dict[str, uuid.UUID]:
    """Repository name -> ready source id, reusing an index that still matches."""
    fingerprint = f"{index_fingerprint(settings)}|max_line={MAX_LINE_CHARS}"
    sources: dict[str, uuid.UUID] = {}
    for repo in repos:
        spec = to_source_spec(repo)
        source_id = _reuse(session_factory, spec, fingerprint)
        state = "reused"
        if source_id is None:
            source_id = _index_source(
                session_factory, settings, embedder, spec, fingerprint, indexable
            )
            state = "indexed"
        if session_factory is not None:
            with session_factory() as session:
                count = session.scalar(
                    select(func.count())
                    .select_from(CodeChunk)
                    .where(CodeChunk.repository_id == source_id)
                )
            state = f"{state}, {count} chunks"
        print(f"{repo.name}: {state}")
        sources[repo.name] = source_id
    return sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reranker_data")
    parser.add_argument("command", choices=("fetch", "index"))
    args = parser.parse_args(argv)
    repos = load_training_repos()
    try:
        if args.command == "fetch":
            fetch_repos(repos)
            return 0
        settings = Settings()
        engine = create_engine(settings.database_url)
        try:
            index_repos(sessionmaker(bind=engine), settings, Embedder(settings), repos)
        finally:
            engine.dispose()
    except EvalFailure as error:
        print(f"failed={error.code}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
