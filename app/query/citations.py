"""Keep only citation markers that refer to spans actually sent."""

import re
import uuid
from typing import Literal

from pydantic import BaseModel

INSUFFICIENT_MESSAGE = (
    "The indexed material does not provide sufficient support for an answer."
)

_MARKER = re.compile(r"\[(MAP|S\d+)(?::(\d+)-(\d+))?\]")


class SentSpan(BaseModel):
    chunk_id: uuid.UUID
    start_line: int
    end_line: int
    path: str
    symbol_name: str | None = None
    section_title: str | None = None


class StoredCitation(BaseModel):
    ordinal: int
    kind: Literal["span", "map"]
    answer_offset: int
    marker: str
    chunk_id: uuid.UUID | None = None
    start_line: int | None = None
    end_line: int | None = None
    path: str | None = None
    symbol_name: str | None = None
    section_title: str | None = None


class ValidatedAnswer(BaseModel):
    status: Literal["answered", "insufficient"]
    insufficient_reason: Literal["model", "no_valid_citation"] | None
    answer: str
    citations: list[StoredCitation]


def validate(answer_text: str, sent_labels: dict[str, SentSpan]) -> ValidatedAnswer:
    """Drop unknown markers. Widen a line range that leaves its span.

    A path or line number written as ordinary text is not a citation.
    """
    if answer_text.lstrip().startswith("INSUFFICIENT_EVIDENCE"):
        return ValidatedAnswer(
            status="insufficient",
            insufficient_reason="model",
            answer=answer_text.strip(),
            citations=[],
        )
    citations: list[StoredCitation] = []
    pieces: list[str] = []
    cursor = 0
    for match in _MARKER.finditer(answer_text):
        pieces.append(answer_text[cursor : match.start()])
        stored = _one(match, sent_labels, len("".join(pieces)), len(citations) + 1)
        if stored is not None:
            pieces.append(stored.marker)
            citations.append(stored)
        cursor = match.end()
    pieces.append(answer_text[cursor:])
    text = "".join(pieces)
    if any(item.kind == "span" for item in citations):
        return ValidatedAnswer(
            status="answered",
            insufficient_reason=None,
            answer=text,
            citations=citations,
        )
    return ValidatedAnswer(
        status="insufficient",
        insufficient_reason="no_valid_citation",
        answer=f"{INSUFFICIENT_MESSAGE}\n\nUnverified:\n{text.strip()}",
        citations=[],
    )


def github_permalink(
    origin: str, commit_sha: str | None, path: str, start_line: int, end_line: int
) -> str | None:
    """https://github.com/{owner}/{repo}/blob/{commit}/{path}#L{start}-L{end}."""
    owner, _, repo = origin.partition("/")
    if not owner or not repo or not commit_sha:
        return None
    return (
        f"https://github.com/{owner}/{repo}/blob/{commit_sha}/{path}"
        f"#L{start_line}-L{end_line}"
    )


def _one(
    match: re.Match[str],
    sent: dict[str, SentSpan],
    offset: int,
    ordinal: int,
) -> StoredCitation | None:
    label = match.group(1)
    if label == "MAP":
        return StoredCitation(
            ordinal=ordinal,
            kind="map",
            answer_offset=offset,
            marker="[MAP]",
            section_title="repository structure",
        )
    span = sent.get(label)
    if span is None:
        return None
    if match.group(2) is None:
        start, end = span.start_line, span.end_line
        marker = f"[{label}]"
    else:
        start, end = int(match.group(2)), int(match.group(3))
        if start > end or start < span.start_line or end > span.end_line:
            start, end = span.start_line, span.end_line
        marker = f"[{label}:{start}-{end}]"
    return StoredCitation(
        ordinal=ordinal,
        kind="span",
        answer_offset=offset,
        marker=marker,
        chunk_id=span.chunk_id,
        start_line=start,
        end_line=end,
        path=span.path,
        symbol_name=span.symbol_name,
        section_title=span.section_title,
    )
