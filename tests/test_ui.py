"""Page templates for every source status and every answer status."""

import uuid
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.app import create_app
from app.api.ui import provider_notice, render_final, render_template
from app.settings import Settings

SOURCE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
USER = SimpleNamespace(email="owner@example.com")
NOTICE = (
    "Indexed file contents and questions are sent to the embedding provider "
    "text-embedding-3-small (api.openai.com) and the answer provider "
    "gpt-4o-mini (api.openai.com)."
)


def test_each_source_status_renders_its_details() -> None:
    page = render_template(
        "sources.html",
        user=USER,
        notice=NOTICE,
        sources=[
            _source("pending", stage="fetch"),
            _source("indexing", stage="embed", file_count=2, chunk_count=4),
            _source(
                "ready",
                stage="done",
                file_count=12,
                chunk_count=40,
                commit_sha="abc123",
            ),
            _source(
                "failed",
                stage="clone",
                error_code="not_found",
                error_message="Repository not found.",
            ),
        ],
    )
    for status in ("pending", "indexing", "ready", "failed"):
        assert f"status-{status}" in page
    assert page.count("data-poll=") == 2
    assert "fetch" in page
    assert "embed" in page
    assert "12 files, 40 chunks" in page
    assert "abc123" in page
    assert "not_found: Repository not found." in page
    assert page.count(">Retry<") == 1
    assert 'data-confirm="Delete this source and everything indexed from it?"' in page
    assert 'src="/static/app.js"' in page
    assert "<script>" not in page
    assert "text-embedding-3-small" not in page


def test_provider_notice_appears_before_the_first_source() -> None:
    empty = render_template("sources.html", user=USER, notice=NOTICE, sources=[])
    assert "provider-notice" in empty
    assert "text-embedding-3-small" in empty
    assert "gpt-4o-mini" in empty
    signed_out = render_template("sources.html", user=None, notice=None, sources=[])
    assert "provider-notice" not in signed_out
    assert "Sign in with GitHub" in signed_out


def test_question_box_is_enabled_only_when_ready() -> None:
    waiting = render_template("ask.html", source=_source("indexing"), **_ask())
    ready = render_template(
        "ask.html",
        source=_source("ready"),
        question="Explain this.",
        target_path="pkg/app.py",
        target_start=1,
        target_end=2,
    )
    assert "disabled" in _tag(waiting, "question")
    assert "disabled" in _button(waiting)
    assert "disabled" not in _tag(ready, "question")
    assert "disabled" not in _button(ready)
    assert 'value="pkg/app.py"' in ready
    assert "Explain this." in ready
    assert "lines 1–2" in ready
    assert "<script>" not in ready


def test_each_answer_status() -> None:
    location = SimpleNamespace(
        ordinal=1,
        path="pkg/app.py",
        symbol_name="alpha",
        section_title=None,
        start_line=1,
        end_line=2,
        permalink="https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2",
    )
    answered = render_final(SOURCE_ID, "answered", "alpha returns 1 [S1].", [location])
    assert "answer-answered" in answered
    assert "pkg/app.py" in answered
    assert "alpha" in answered
    assert "lines 1–2" in answered
    assert "https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2" in answered
    assert f"/sources/{SOURCE_ID}/view?path=pkg%2Fapp.py" in answered
    assert "[S1]" in answered
    assert 'class="sources"' in answered

    insufficient = render_final(
        SOURCE_ID, "insufficient", "The source does not say.", [location]
    )
    assert "answer-insufficient" in insufficient
    assert "Not enough support" in insufficient
    assert "<ol" not in insufficient
    assert "pkg/app.py" not in insufficient
    assert "Permalink" not in insufficient

    failed = render_template(
        "answer.html", status="failed", message="The model did not respond.", sources=[]
    )
    assert "answer-failed" in failed
    assert "The model did not respond." in failed
    assert "<ol" not in failed


def test_viewer_escapes_file_text_and_offers_explain_this() -> None:
    page = render_template(
        "view.html",
        source_id=SOURCE_ID,
        path="pkg/app.py",
        text="1|<script>alert(1)</script>\n",
        permalink="https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2",
        explain_url=f"/sources/{SOURCE_ID}/ask?path=pkg%2Fapp.py&start=1&end=2",
        title="pkg/app.py",
    )
    assert "<script>alert" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "Explain this" in page
    assert f"/sources/{SOURCE_ID}/ask?path=pkg%2Fapp.py&amp;start=1&amp;end=2" in page
    assert "https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2" in page
    assert 'class="file-text"' in page


def test_pages_send_a_script_free_content_security_policy() -> None:
    app = create_app(
        Settings(
            _env_file=None,
            github_token=None,
            embedding_api_key=None,
            llm_api_key=None,
            session_secret=SecretStr("test-session-secret"),
            session_https_only=True,
        )
    )
    with TestClient(app, base_url="https://testserver") as client:
        page = client.get("/")
        script = client.get("/static/app.js")
        style = client.get("/static/app.css")
    policy = page.headers["content-security-policy"]
    assert "img-src 'self'" in policy
    assert "unsafe-inline" not in policy
    assert "<script>" not in page.text
    assert script.status_code == 200
    assert "const POLL_MS = 3000" in script.text
    assert script.text.count("innerHTML") == 1
    assert style.status_code == 200
    notice = provider_notice(
        Settings(
            _env_file=None,
            github_token=None,
            embedding_api_key=None,
            llm_api_key=None,
            embedding_model="text-embedding-3-small",
            llm_model="gpt-4o-mini",
            embedding_base_url="https://api.openai.com/v1",
            llm_base_url="https://api.openai.com/v1",
        )
    )
    assert "text-embedding-3-small" in notice
    assert "gpt-4o-mini" in notice
    assert "api.openai.com" in notice


def _source(status: str, **extra: object) -> SimpleNamespace:
    fields = {
        "id": SOURCE_ID,
        "source_kind": "github",
        "origin": "acme/app",
        "requested_ref": "",
        "status": status,
        "stage": None,
        "file_count": None,
        "chunk_count": None,
        "commit_sha": None,
        "error_code": None,
        "error_message": None,
    }
    fields.update(extra)
    return SimpleNamespace(**fields)


def _ask() -> dict[str, object]:
    return {"question": "", "target_path": "", "target_start": None, "target_end": None}


def _tag(html: str, element_id: str) -> str:
    marker = f'id="{element_id}"'
    start = html.index(marker)
    open_at = html.rindex("<", 0, start)
    return html[open_at : html.index(">", start) + 1]


def _button(html: str) -> str:
    start = html.index("<button")
    return html[start : html.index(">", start) + 1]
