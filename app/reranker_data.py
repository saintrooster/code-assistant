"""Training data for a code-tuned cross-encoder reranker.

    python -m app.reranker_data fetch      # clone training/repos.yaml snapshots
    python -m app.reranker_data index      # index them like any other source
    python -m app.reranker_data questions  # LLM questions for sampled chunks

Sherlock and the golden set are the test set: they are never used here.
"""

import argparse
import json
import random
import re
import threading
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import yaml
from pydantic import BaseModel
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.ask import extract_identifiers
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
from app.providers import LLM, Embedder, LLMError, Usage
from app.rerank import rerank_text
from app.settings import Settings

TRAINING_REPOS = REPO_ROOT / "training" / "repos.yaml"
DATA_DIR = REPO_ROOT / ".cache" / "reranker-data"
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


# Questions -------------------------------------------------------------------

QUESTIONS_PER_CHUNK = 2
CHUNKS_PER_REPO = 300
MIN_CONTENT_LINES = 4
QUESTION_CHARS = (10, 300)
QUESTION_BUDGET_USD = 2.0
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


RELEASE_NOTES = ("changes", "changelog", "history", "news", "releases")


def _not_asked_about(path: str) -> bool:
    """Tests, release notes and dot-file configuration."""
    name = path.rsplit("/", 1)[-1]
    stem = name.split(".", 1)[0].casefold()
    return (
        path.startswith(("tests/", "test/"))
        or "/tests/" in path
        or name.startswith("test_")
        or name.endswith("_test.py")
        or stem in RELEASE_NOTES
        or any(part.startswith(".") for part in path.split("/"))
    )


def eligible_chunks(
    chunks: Sequence, limit: int = CHUNKS_PER_REPO, seed: int = 0
) -> list:
    """A reproducible sample of chunks worth asking about.

    Tests, release notes, dot-files and stubs shorter than four lines are left out.
    """
    kept = [
        chunk
        for chunk in chunks
        if not _not_asked_about(chunk.path)
        and sum(1 for line in chunk.text.splitlines() if line.strip())
        >= MIN_CONTENT_LINES
    ]
    kept.sort(key=lambda chunk: (chunk.path, chunk.start_line))
    if len(kept) > limit:
        kept = random.Random(seed).sample(kept, limit)
        kept.sort(key=lambda chunk: (chunk.path, chunk.start_line))
    return kept


def question_prompt(chunk) -> str:
    symbol = chunk.symbol_name or chunk.section_title or "this code"
    return (
        "You are a developer who is new to this repository. Below is one part "
        "of it: its file path and title, then its text.\n\n"
        f"<chunk>\n{rerank_text(chunk)}\n</chunk>\n\n"
        f"Write exactly {QUESTIONS_PER_CHUNK} questions that this part answers, "
        "as you would ask them before reading the code:\n"
        '1. a "where / which file" question;\n'
        '2. a "how / why" question about what it does.\n'
        f"Rules: at most one question may contain the exact name `{symbol}`; "
        "describe behaviour in your own words; no line numbers; no questions "
        "about the test suite.\n"
        f"Reply with only a JSON array of {QUESTIONS_PER_CHUNK} strings."
    )


def parse_questions(text: str, limit: int = QUESTIONS_PER_CHUNK) -> list[str]:
    """The model's questions, or [] when the reply is not a JSON array."""
    try:
        value = json.loads(_FENCE.sub("", text.strip()))
    except ValueError:
        return []
    if not isinstance(value, list):
        return []
    low, high = QUESTION_CHARS
    seen: set[str] = set()
    questions: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if not low <= len(item) <= high or item.casefold() in seen:
            continue
        seen.add(item.casefold())
        questions.append(item)
    return questions[:limit]


def mentions_symbol(question: str, chunk) -> bool:
    name = chunk.symbol_name
    return bool(name) and name.casefold() in question.casefold()


def _done_chunks(out: Path) -> set[str]:
    if not out.exists():
        return set()
    return {
        json.loads(line)["chunk_id"]
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def generate_questions(
    llm,
    repo_name: str,
    chunks: Sequence,
    out: Path,
    max_output_tokens: int = 300,
    on_usage: Callable[[Usage], None] | None = None,
) -> int:
    """Append questions for chunks not in ``out`` yet; return the rows written.

    A reply that is not a JSON array writes nothing, so a re-run retries it.
    """
    done = _done_chunks(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a", encoding="utf-8") as handle:
        for chunk in chunks:
            if str(chunk.id) in done:
                continue
            try:
                text, usage = _complete(llm, question_prompt(chunk), max_output_tokens)
            except LLMError as error:
                print(f"{repo_name} {chunk.path}: skipped ({error.code})")
                continue
            if on_usage is not None:
                on_usage(usage)
            for question in parse_questions(text):
                row = {
                    "repo": repo_name,
                    "chunk_id": str(chunk.id),
                    "question": question,
                }
                handle.write(json.dumps(row) + "\n")
                written += 1
            handle.flush()
    return written


def _complete(llm, prompt: str, max_output_tokens: int) -> tuple[str, Usage]:
    stream = llm.stream(prompt, max_output_tokens)
    parts: list[str] = []
    while True:
        try:
            parts.append(next(stream))
        except StopIteration as stopped:
            return "".join(parts), stopped.value


class BudgetExceeded(Exception):
    pass


def _chunks_of(session_factory, source_id) -> list[CodeChunk]:
    with session_factory() as session:
        rows = session.scalars(
            select(CodeChunk).where(CodeChunk.repository_id == source_id)
        ).all()
        session.expunge_all()
    return list(rows)


def write_questions(session_factory, settings: Settings, repos, out_dir: Path) -> None:
    """Questions for every repository, one file each, repositories in parallel."""
    sources = index_repos(session_factory, settings, None, repos)
    llm = LLM(settings)
    lock = threading.Lock()
    spent = {"usd": 0.0}

    def count(usage: Usage) -> None:
        with lock:
            spent["usd"] += (
                usage.input_tokens * settings.llm_usd_per_million_input_tokens
                + usage.output_tokens * settings.llm_usd_per_million_output_tokens
            ) / 1_000_000
            over = spent["usd"] >= QUESTION_BUDGET_USD
        if over:
            raise BudgetExceeded

    def one(repo: TrainingRepo) -> str:
        chunks = eligible_chunks(_chunks_of(session_factory, sources[repo.name]))
        out = out_dir / f"{repo.name}.jsonl"
        try:
            written = generate_questions(llm, repo.name, chunks, out, on_usage=count)
        except BudgetExceeded:
            return f"{repo.name}: stopped at the ${QUESTION_BUDGET_USD} budget"
        return f"{repo.name}: {written} new questions"

    with ThreadPoolExecutor(max_workers=len(repos)) as pool:
        for line in pool.map(one, repos):
            print(line)
    print(f"spent ${spent['usd']:.3f}")
    print(question_report(session_factory, out_dir))


def read_questions(out_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(out_dir.glob("*.jsonl")):
        text = path.read_text(encoding="utf-8")
        rows.extend(json.loads(line) for line in text.splitlines() if line.strip())
    return rows


def question_report(session_factory, out_dir: Path) -> str:
    rows = read_questions(out_dir)
    ids = {uuid.UUID(row["chunk_id"]) for row in rows}
    with session_factory() as session:
        names = dict(
            session.execute(
                select(CodeChunk.id, CodeChunk.symbol_name).where(CodeChunk.id.in_(ids))
            ).all()
        )
    named = sum(
        1
        for row in rows
        if mentions_symbol(
            row["question"],
            SimpleNamespace(symbol_name=names.get(uuid.UUID(row["chunk_id"]))),
        )
    )
    identified = sum(1 for row in rows if extract_identifiers(row["question"]))
    total = len(rows) or 1
    return (
        f"{len(rows)} questions; {named / total:.0%} name the chunk's symbol, "
        f"{identified / total:.0%} contain an identifier (golden set: 23%)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reranker_data")
    parser.add_argument("command", choices=("fetch", "index", "questions"))
    args = parser.parse_args(argv)
    repos = load_training_repos()
    try:
        if args.command == "fetch":
            fetch_repos(repos)
            return 0
        settings = Settings()
        engine = create_engine(settings.database_url)
        factory = sessionmaker(bind=engine)
        try:
            if args.command == "index":
                index_repos(factory, settings, Embedder(settings), repos)
            else:
                write_questions(factory, settings, repos, DATA_DIR / "questions")
        finally:
            engine.dispose()
    except EvalFailure as error:
        print(f"failed={error.code}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
