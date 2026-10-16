"""Citation markers: keep sent labels, widen bad ranges, downgrade the rest."""

import uuid

import pytest

from app.ask import (
    INSUFFICIENT_MESSAGE,
    SentSpan,
    github_permalink,
    link_source_markers,
    validate,
)

CHUNK = uuid.UUID("00000000-0000-0000-0000-00000000000a")
SENT = {
    "S1": SentSpan(
        chunk_id=CHUNK,
        start_line=10,
        end_line=20,
        path="pkg/app.py",
        symbol_name="alpha",
    )
}


def test_valid_marker() -> None:
    result = validate("alpha returns 1 [S1:12-14].", SENT)
    assert result.status == "answered"
    assert result.citations[0].chunk_id == CHUNK
    assert result.citations[0].start_line == 12
    assert result.citations[0].end_line == 14
    assert result.citations[0].answer_offset == result.answer.index("[S1:12-14]")
    assert result.citations[0].kind == "span"


def test_single_line_marker() -> None:
    result = validate("timeout default [S1:12].", SENT)
    assert result.status == "answered"
    assert result.citations[0].start_line == 12
    assert result.citations[0].end_line == 12
    assert "[S1:12-12]" in result.answer


def test_unknown_label_is_removed() -> None:
    result = validate("see [S9] and [S1].", SENT)
    assert "[S9]" not in result.answer
    assert "[S1]" in result.answer
    assert [item.chunk_id for item in result.citations] == [CHUNK]


def test_out_of_range_lines_widen_to_the_chunk() -> None:
    result = validate("look at [S1:1-999].", SENT)
    assert result.citations[0].start_line == 10
    assert result.citations[0].end_line == 20
    assert "[S1:10-20]" in result.answer


def test_map_marker_is_kept_with_a_span() -> None:
    result = validate("layout [MAP] and code [S1].", SENT)
    assert result.status == "answered"
    assert [item.kind for item in result.citations] == ["map", "span"]
    assert result.citations[0].chunk_id is None
    assert result.citations[0].section_title == "repository structure"
    assert result.citations[1].ordinal == 2


def test_insufficient_prefix() -> None:
    result = validate("INSUFFICIENT_EVIDENCE\nThe return value is absent [S1].", SENT)
    assert result.status == "insufficient"
    assert result.insufficient_reason == "model"
    assert result.citations == []
    assert result.answer.startswith("INSUFFICIENT_EVIDENCE")


def test_downgrade_when_no_span_citation_remains() -> None:
    result = validate("The bug is in auth.py line 3.", SENT)
    assert result.status == "insufficient"
    assert result.insufficient_reason == "no_valid_citation"
    assert result.citations == []
    assert result.answer.startswith(INSUFFICIENT_MESSAGE)
    assert "Unverified:" in result.answer
    assert "auth.py line 3" in result.answer


@pytest.mark.parametrize(
    ("origin", "commit", "expected"),
    [
        (
            "acme/app",
            "abc123",
            "https://github.com/acme/app/blob/abc123/pkg/app.py#L10-L20",
        ),
        ("notes", "abc123", None),
        ("acme/app", None, None),
    ],
)
def test_github_permalink(
    origin: str, commit: str | None, expected: str | None
) -> None:
    assert github_permalink(origin, commit, "pkg/app.py", 10, 20) == expected


def test_a_citation_marker_becomes_a_github_link() -> None:
    linked = link_source_markers(
        "Install with pipx [S1:38-39]. The tree is [MAP].",
        origin="acme/app",
        commit_sha="abc123",
        spans={"S1": ("docs/README.md", 1, 40)},
    )
    assert (
        "[docs/README.md:38-39]"
        "(https://github.com/acme/app/blob/abc123/docs/README.md#L38-L39)"
    ) in linked
    assert "[MAP]" in linked
    assert "[S1:38-39]" not in linked
    one_line = link_source_markers(
        "Default is 60 [S1:12].",
        origin="acme/app",
        commit_sha="abc123",
        spans={"S1": ("docs/README.md", 1, 40)},
    )
    assert (
        "[docs/README.md:12-12]"
        "(https://github.com/acme/app/blob/abc123/docs/README.md#L12-L12)"
    ) in one_line
