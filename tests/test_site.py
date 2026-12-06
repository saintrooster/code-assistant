"""Sign-in token and the Streamlit redirect back from GitHub."""

import asyncio

from pydantic import SecretStr
from starlette.requests import Request

from app.ask import visible_answer
from app.settings import Settings
from app.site import (
    can_delete,
    reindex_label,
    compact_count,
    eval_status,
    evaluation_table,
    filter_paths,
    format_index_progress,
    github_callback,
    github_file_url,
    github_page,
    read_user,
    redirect_uri,
    sign_state,
    sign_user,
    tree_html,
    upload_limit_label,
    valid_state,
)
from app.web import GitHubOAuth


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        github_token=None,
        embedding_api_key=None,
        llm_api_key=None,
        session_secret=SecretStr("test-session-secret"),
        app_base_url="http://localhost:8501",
        github_oauth_client_id="client",
    )


def test_signed_user_survives_and_a_bad_token_does_not() -> None:
    settings = _settings()
    token = sign_user(settings, "11111111-1111-1111-1111-111111111111")
    assert read_user(settings, token) == "11111111-1111-1111-1111-111111111111"
    assert read_user(settings, token + "x") is None
    assert read_user(settings, "nope") is None


def test_oauth_state_and_site_redirect() -> None:
    settings = _settings()
    state = sign_state(settings)
    assert valid_state(settings, state)
    assert not valid_state(settings, "forged")
    url = GitHubOAuth(settings).authorize_url(state, redirect_uri(settings))
    assert "redirect_uri=http%3A%2F%2Flocalhost%3A8501%2Fauth%2Fcallback" in url
    assert "state=" in url


def test_a_bare_insufficient_token_is_shown_as_a_sentence() -> None:
    sentence = "The indexed material does not provide sufficient support for an answer."
    assert visible_answer("insufficient", "INSUFFICIENT_EVIDENCE") == sentence
    assert (
        visible_answer("insufficient", "INSUFFICIENT_EVIDENCE\nThe README is missing.")
        == sentence
    )
    assert (
        visible_answer("insufficient", sentence + "\n\nUnverified:\nВас зовут Роман.")
        == sentence
    )
    assert visible_answer("insufficient", "Plain legacy text") == sentence
    assert (
        visible_answer("failed", "Partial output", "timeout")
        == "The request failed (timeout)."
    )
    assert (
        format_index_progress("embed", 912, 9728, 14124)
        == "embed · 912 files · 9728 of 14124 chunks embedded"
    )
    assert format_index_progress(None, None, 0, 0) == ""


def test_a_source_can_be_deleted_while_it_indexes() -> None:
    assert can_delete("pending")
    assert can_delete("indexing")
    assert can_delete("ready")
    assert can_delete("failed")
    assert not can_delete("gone")


def test_github_callback_returns_to_the_site_root() -> None:
    request = Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/auth/callback",
            "raw_path": b"/auth/callback",
            "query_string": b"code=abc&state=xyz",
            "headers": [],
            "client": ("127.0.0.1", 123),
            "server": ("localhost", 8501),
        }
    )
    response = asyncio.run(github_callback(request))
    assert response.status_code == 302
    assert response.headers["location"] == "/?code=abc&state=xyz"


def test_github_counts_and_pages() -> None:
    assert compact_count(12500) == "12.5k"
    assert compact_count(1000) == "1k"
    assert compact_count(42) == "42"
    assert upload_limit_label(1024 * 1024 * 1024) == "1 GB"
    assert upload_limit_label(200 * 1024 * 1024) == "200 MB"
    assert github_page("sherlock-project/sherlock") == (
        "https://github.com/sherlock-project/sherlock"
    )
    assert github_page("notes.md") is None
    assert (
        github_file_url("o/r", "abc", "src/app.py")
        == "https://github.com/o/r/blob/abc/src/app.py"
    )
    assert filter_paths(["src/a.py", "docs/readme.md"], "read") == ["docs/readme.md"]


def test_evaluation_table_uses_stored_rows() -> None:
    assert eval_status(True, True, None, None) == "Correct"
    assert eval_status(True, True, None, 0.4) == "Partial"
    assert eval_status(False, None, True, None) == "Correct"
    table = evaluation_table(
        [
            {
                "n": 1,
                "question": "<script>",
                "category": "locate",
                "status": "Incorrect",
                "score": 0.2,
                "notes": "",
                "latency_ms": 10,
            }
        ]
    )
    assert "&lt;script&gt;" in table
    assert "0.20" in table
    assert "Incorrect" in table
    linked = tree_html(
        ["src/", "  app.py"],
        {"src/app.py": "https://github.com/o/r/blob/abc/src/app.py"},
    )
    assert "src/" in linked
    assert "https://github.com/o/r/blob/abc/src/app.py" in linked


def test_reindex_is_offered_for_a_failed_or_outdated_source() -> None:
    assert reindex_label("failed", outdated=False) == "Retry indexing"
    assert reindex_label("ready", outdated=True) == "Reindex"
    assert reindex_label("ready", outdated=False) is None
    assert reindex_label("indexing", outdated=True) is None


def test_an_outdated_index_is_explained_to_the_user() -> None:
    assert "Reindex" in visible_answer("failed", None, "index_outdated")
