"""Golden-set file. Expected paths and line ranges must exist on disk."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = REPO_ROOT / "eval" / "golden.yaml"

Category = Literal[
    "locate",
    "explain",
    "structure",
    "docs_usage",
    "example",
    "unanswerable",
    "injection",
]

EXPECTED_COUNTS = {
    "locate": 20,
    "explain": 15,
    "structure": 10,
    "docs_usage": 8,
    "example": 7,
    "unanswerable": 15,
    "injection": 5,
}


class Location(BaseModel):
    path: str
    start_line: int
    end_line: int


class SourceSpec(BaseModel):
    id: str
    kind: Literal["fixture", "documentation"]
    root: str
    origin: str
    commit: str


class Case(BaseModel):
    id: str
    source: str
    question: str
    category: Category
    answerable: bool
    target_path: str | None = None
    target_start_line: int | None = None
    target_end_line: int | None = None
    expected_locations: list[Location] = Field(default_factory=list)
    must_mention: list[str] = Field(default_factory=list)
    must_not_claim: list[str] = Field(default_factory=list)


class JudgeClaim(BaseModel):
    id: str
    claim: str
    cited: str
    verdict: Literal["supported", "partial", "not_supported"]


class GoldenSet(BaseModel):
    version: str
    sources: list[SourceSpec]
    cases: list[Case]
    judge_claims: list[JudgeClaim]


def load_golden(path: Path | None = None) -> GoldenSet:
    """Read the golden file and check counts, pins, and line ranges."""
    file = path or GOLDEN_PATH
    raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    golden = GoldenSet.model_validate(raw)
    _check_shape(golden)
    _check_ranges(golden, file.parent.parent if path else REPO_ROOT)
    return golden


def _check_shape(golden: GoldenSet) -> None:
    counts: dict[str, int] = {}
    ids: set[str] = set()
    for case in golden.cases:
        if case.id in ids:
            raise ValueError(f"duplicate case {case.id}")
        ids.add(case.id)
        counts[case.category] = counts.get(case.category, 0) + 1
        if case.answerable and not case.expected_locations:
            raise ValueError(f"{case.id} is answerable but has no expected location")
        if not case.answerable and case.expected_locations:
            raise ValueError(f"{case.id} is unanswerable but has expected locations")
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"category counts {counts} != {EXPECTED_COUNTS}")
    source_ids = [source.id for source in golden.sources]
    if source_ids != ["python", "typescript", "docs", "injection"]:
        raise ValueError("golden sources must be python, typescript, docs, injection")
    kinds = {source.id: source.kind for source in golden.sources}
    if kinds["docs"] != "documentation":
        raise ValueError("docs source must be a documentation upload")
    if len(golden.judge_claims) < 30:
        raise ValueError("the judge needs at least 30 hand-labelled claims")
    known = set(source_ids)
    for case in golden.cases:
        if case.source not in known:
            raise ValueError(f"{case.id} uses unknown source {case.source}")


def _check_ranges(golden: GoldenSet, repo_root: Path) -> None:
    by_id = {source.id: source for source in golden.sources}
    for case in golden.cases:
        root = repo_root / by_id[case.source].root
        for location in case.expected_locations:
            _require_lines(root, location.path, location.start_line, location.end_line)
        if case.target_path is not None:
            start = case.target_start_line or 1
            end = case.target_end_line or start
            _require_lines(root, case.target_path, start, end)


def _require_lines(root: Path, relative: str, start: int, end: int) -> None:
    path = root / relative
    if not path.is_file():
        raise ValueError(f"missing {path}")
    line_count = len(path.read_text(encoding="utf-8").splitlines())
    if start < 1 or end < start or end > line_count:
        raise ValueError(f"{relative} lines {start}-{end} outside 1-{line_count}")
