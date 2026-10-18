"""Questions written for one indexed repository, scored without a fixture."""

from app.repo_eval import (
    CheckResult,
    mentions_all,
    parse_phrases,
    source_tree_lines,
    summarize,
)


def test_phrases_and_mentions() -> None:
    assert parse_phrases(" timeout , sites, ") == ("timeout", "sites")
    assert mentions_all("The timeout is 60.", ("timeout",)) is True
    assert mentions_all("The timeout is 60.", ("sites",)) is False
    assert mentions_all("The timeout is 60.", ()) is None


def test_summary_uses_only_the_questions_that_were_run() -> None:
    summary = summarize(
        [
            CheckResult("one", "answered", True, True),
            CheckResult("two", "insufficient", False, False),
            CheckResult("three", "answered", False, None),
        ]
    )
    assert summary.questions == 3
    assert summary.answered == 2 / 3
    assert summary.cited == 1 / 3
    assert summary.mentioned == 0.5


def test_source_tree_indents_folders() -> None:
    assert source_tree_lines(
        ["sherlock.py", "sites/__init__.py", "sites/twitter.py"]
    ) == [
        "sherlock.py",
        "sites/",
        "  __init__.py",
        "  twitter.py",
    ]
