"""HTTP API: auth, sources, limits, streaming, and ownership."""

import json
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlparse

import anyio
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session, sessionmaker

from app.db import (
    IndexJob,
    Query,
    Repository,
)
from app.providers import FakeEmbedder, FakeLLM
from app.settings import Settings
from app.web import OAuthError, create_app
from tests.test_retrieval import QUESTION_VECTOR, _chunk

REJECTED_URLS = [
    "github.com/octo/demo",
    "http://github.com/octo/demo",
    "HTTPS://github.com/octo/demo",
    "https://www.github.com/octo/demo",
    "https://gitlab.com/octo/demo",
    "https://github.com.evil.com/octo/demo",
    "https://evil.com/github.com/octo/demo",
    "https://user:pass@github.com/octo/demo",
    "https://github.com:8443/octo/demo",
    "https://github.com/octo",
    "https://github.com/octo/",
    "https://github.com/octo/demo/extra",
    "https://github.com/octo/demo/blob/main/README.md",
    "https://github.com/octo/demo/tree",
    "https://github.com/octo/demo/tree/",
    "https://github.com/octo/demo/tree/a//b",
    "https://github.com/octo/demo/tree/../../etc",
    "https://github.com/octo/demo/tree/main?x=1",
    "https://github.com/octo/demo?tab=readme",
    "https://github.com/octo/demo#readme",
    "https://github.com/oc to/demo",
    "https://github.com/octo/de%2Fmo",
    "https://github.com/../demo",
    "https://github.com/octo/..",
    "https://github.com/octo/.git",
    "https://github.com/octo/demo\nhttps://evil.com",
    "ssh://git@github.com/octo/demo.git",
    "git@github.com:octo/demo.git",
]


class FakeOAuth:
    def __init__(self) -> None:
        self.email = "owner@example.com"

    def authorize_url(self, state: str) -> str:
        return f"https://github.com/login/oauth/authorize?state={state}"

    def email_for_code(self, code: str) -> str:
        if code != "ok":
            raise OAuthError("github_rejected", "GitHub rejected the sign-in code")
        return self.email


@pytest.fixture
def api(engine):
    connection = engine.connect()
    outer = connection.begin()
    maker = sessionmaker(bind=connection, join_transaction_mode="create_savepoint")
    holder: dict[str, Session | None] = {"session": None}

    def factory() -> Session:
        if holder["session"] is None:
            holder["session"] = maker()
        return holder["session"]

    oauth = FakeOAuth()
    llm = FakeLLM("alpha returns 1 [S1].")
    settings = Settings(
        _env_file=None,
        github_token=None,
        embedding_api_key=None,
        llm_api_key=None,
        session_secret=SecretStr("test-session-secret"),
        session_https_only=True,
        github_oauth_client_id="client",
        github_oauth_client_secret=SecretStr("secret"),
    )
    application = create_app(
        settings,
        session_factory=factory,
        close_sessions=False,
        oauth=oauth,
        embedder=FakeEmbedder(),
        llm=llm,
    )
    with TestClient(application, base_url="https://testserver") as client:
        yield client, factory(), oauth, llm
    factory().close()
    outer.rollback()
    connection.close()


def sign_in(client: TestClient, oauth: FakeOAuth, email: str) -> dict[str, str]:
    oauth.email = email
    start = client.get("/auth/login", follow_redirects=False)
    state = parse_qs(urlparse(start.headers["location"]).query)["state"][0]
    done = client.get(
        "/auth/callback", params={"code": "ok", "state": state}, follow_redirects=False
    )
    assert done.status_code == 302
    cookies = done.headers.get_list("set-cookie")
    session_cookie = next(
        item for item in cookies if item.lower().startswith("session=")
    )
    lowered = session_cookie.lower()
    assert "httponly" in lowered
    assert "secure" in lowered
    assert "samesite=lax" in lowered
    token = client.cookies.get("csrf_token")
    assert token
    return {"X-CSRF-Token": token}


def test_home_shows_the_signed_in_user(api) -> None:
    client, _session, oauth, _llm = api
    sign_in(client, oauth, "owner@example.com")
    page = client.get("/")
    assert page.status_code == 200
    assert "owner@example.com" in page.text
    assert "Sign out" in page.text


def test_health(api) -> None:
    client, _session, _oauth, _llm = api
    assert client.get("/health").json() == {"status": "ok"}


def test_session_cookie_and_csrf(api) -> None:
    client, _session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    missing = client.post("/auth/logout")
    assert missing.status_code == 403
    assert missing.json()["code"] == "csrf"
    signed_out = client.post("/auth/logout", headers=headers)
    assert signed_out.status_code == 200
    again = client.post(
        "/sources/github", json={"url": "https://github.com/acme/app"}, headers=headers
    )
    assert again.status_code == 401
    assert again.json()["code"] == "unauthenticated"


@pytest.mark.parametrize("url", REJECTED_URLS)
def test_rejected_github_urls(api, url: str) -> None:
    client, _session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    response = client.post("/sources/github", json={"url": url}, headers=headers)
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_url"


def test_unsupported_upload(api) -> None:
    client, _session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    response = client.post(
        "/sources/upload",
        headers=headers,
        files={"upload": ("notes.py", b"print(1)\n", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported_upload"


def test_indexing_busy_and_quota(api) -> None:
    client, session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    first = client.post(
        "/sources/github", json={"url": "https://github.com/acme/app"}, headers=headers
    )
    assert first.status_code == 201
    busy = client.post(
        "/sources/github",
        json={"url": "https://github.com/acme/other"},
        headers=headers,
    )
    assert busy.status_code == 429
    assert busy.json()["code"] == "indexing_busy"
    _finish_job(session, first.json()["id"])
    owner = session.get(Repository, first.json()["id"]).owner_id
    for index in range(9):
        source = Repository(
            owner_id=owner,
            source_kind="documentation",
            origin=f"notes-{index}.md",
            status="ready",
            created_at=datetime.now(UTC),
        )
        session.add(source)
    session.commit()
    blocked = client.post(
        "/sources/github",
        json={"url": "https://github.com/acme/other"},
        headers=headers,
    )
    assert blocked.status_code == 429
    assert blocked.json()["code"] == "source_quota"


def test_retry_requires_failed_and_delete_removes_the_source(api) -> None:
    client, session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    created = client.post(
        "/sources/github", json={"url": "https://github.com/acme/app"}, headers=headers
    )
    source_id = created.json()["id"]
    early = client.post(f"/sources/{source_id}/retry", headers=headers)
    assert early.status_code == 409
    assert early.json()["code"] == "not_failed"
    source = session.get(Repository, source_id)
    source.status = "failed"
    source.error_code = "not_found"
    for job in session.query(IndexJob).filter_by(repository_id=source_id):
        job.status = "failed"
    session.commit()
    retried = client.post(f"/sources/{source_id}/retry", headers=headers)
    assert retried.status_code == 200
    assert retried.json()["status"] == "pending"
    assert client.delete(f"/sources/{source_id}", headers=headers).status_code == 204
    missing = client.get(f"/sources/{source_id}", headers=headers)
    assert missing.status_code == 404
    assert missing.json()["code"] == "not_found"


def test_question_on_a_source_that_is_not_ready(api) -> None:
    client, _session, oauth, llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    created = client.post(
        "/sources/github", json={"url": "https://github.com/acme/app"}, headers=headers
    )
    response = client.post(
        f"/sources/{created.json()['id']}/questions",
        json={"question": "What does alpha do?"},
        headers=headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "not_ready"
    assert llm.calls == 0


def test_question_rate_limit(api) -> None:
    client, session, oauth, llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    source_id = _ready_source(client, session, headers)
    for _ in range(10):
        session.add(
            Query(
                repository_id=source_id,
                origin="user",
                question="earlier",
                status="answered",
                created_at=datetime.now(UTC),
            )
        )
    session.commit()
    response = client.post(
        f"/sources/{source_id}/questions",
        json={"question": "What does alpha do?"},
        headers=headers,
    )
    assert response.status_code == 429
    assert response.json()["code"] == "question_rate_limit"
    assert llm.calls == 0


def test_streamed_answer(api) -> None:
    client, session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    source_id = _ready_source(client, session, headers)
    with client.stream(
        "POST",
        f"/sources/{source_id}/questions",
        json={"question": "What does alpha do?"},
        headers=headers,
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    events = _events(body)
    final = next(item for item in events if item["event"] == "final")
    assert final["data"]["status"] == "answered"
    assert "<p>" in final["data"]["html"]
    assert final["data"]["sources"][0]["permalink"] == (
        "https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2"
    )
    assert any(item["event"] == "token" for item in events)


def test_client_disconnect_fails_the_query(api) -> None:
    client, session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    source_id = _ready_source(client, session, headers)
    payload = json.dumps({"question": "What does alpha do?"}).encode()
    cookie = client.cookies.get("session")
    assert cookie
    body_sent = False
    status_code = None
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        if body_sent:
            return {"type": "http.disconnect"}
        await anyio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal body_sent, status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body" and message.get("body"):
            body_sent = True

    async def drive() -> None:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "https",
            "path": f"/sources/{source_id}/questions",
            "raw_path": f"/sources/{source_id}/questions".encode(),
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"content-type", b"application/json"),
                (
                    b"cookie",
                    f"session={cookie}; csrf_token={headers['X-CSRF-Token']}".encode(),
                ),
                (b"x-csrf-token", headers["X-CSRF-Token"].encode()),
            ],
            "client": ("127.0.0.1", 123),
            "server": ("testserver", 443),
        }
        await client.app(scope, receive, send)

    anyio.run(drive)
    assert status_code == 200
    session.expire_all()
    query = session.query(Query).filter_by(repository_id=source_id).one()
    assert query.status == "failed"
    assert query.error_code == "client_closed"


def test_other_user_gets_not_found(api) -> None:
    client, session, oauth, llm = api
    owner_headers = sign_in(client, oauth, "owner@example.com")
    created = client.post(
        "/sources/github",
        json={"url": "https://github.com/acme/app"},
        headers=owner_headers,
    )
    source_id = created.json()["id"]
    client.post("/auth/logout", headers=owner_headers)
    other = sign_in(client, oauth, "other@example.com")
    assert client.get("/sources", headers=other).json() == []
    for response in (
        client.get(f"/sources/{source_id}", headers=other),
        client.post(f"/sources/{source_id}/retry", headers=other),
        client.delete(f"/sources/{source_id}", headers=other),
        client.post(
            f"/sources/{source_id}/questions",
            json={"question": "What does alpha do?"},
            headers=other,
        ),
        client.get(
            f"/sources/{source_id}/files", params={"path": "pkg/app.py"}, headers=other
        ),
    ):
        assert response.status_code == 404
        assert response.json()["code"] == "not_found"
    assert llm.calls == 0
    session.expire_all()
    assert session.get(Repository, source_id) is not None


def test_inspection_returns_numbered_lines_and_permalink(api) -> None:
    client, session, oauth, _llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    source_id = _ready_source(client, session, headers)
    response = client.get(
        f"/sources/{source_id}/files",
        params={"path": "pkg/app.py", "start": 0, "end": 99},
        headers=headers,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "1|def alpha():" in response.text
    assert "2|    return 1" in response.text
    assert response.headers["x-permalink"] == (
        "https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2"
    )
    missing = client.get(
        f"/sources/{source_id}/files", params={"path": "missing.py"}, headers=headers
    )
    assert missing.status_code == 404


def _ready_source(client, session, headers) -> str:
    created = client.post(
        "/sources/github", json={"url": "https://github.com/acme/app"}, headers=headers
    )
    assert created.status_code == 201
    source_id = created.json()["id"]
    source = session.get(Repository, source_id)
    source.status = "ready"
    source.commit_sha = "abc123"
    source.repo_map = "pkg/app.py — alpha"
    _finish_job(session, source_id)
    _chunk(
        session,
        source,
        "pkg/app.py",
        "def alpha():\n    return 1\n",
        symbol_name="alpha",
        symbol_kind="function",
        start_line=1,
        end_line=2,
        embedding=list(QUESTION_VECTOR),
    )
    session.commit()
    return source_id


def _finish_job(session, source_id: str) -> None:
    for job in session.query(IndexJob).filter_by(repository_id=source_id):
        job.status = "succeeded"
    session.commit()


def _events(body: str) -> list[dict]:
    events = []
    name = None
    for line in body.splitlines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and name:
            events.append({"event": name, "data": json.loads(line.split(":", 1)[1])})
            name = None
    return events


def test_a_source_indexed_with_another_model_asks_for_reindexing(api) -> None:
    client, session, oauth, llm = api
    headers = sign_in(client, oauth, "owner@example.com")
    source_id = _ready_source(client, session, headers)
    source = session.get(Repository, source_id)
    source.embedding_model = "an-older-embedding-model"
    session.commit()
    response = client.post(
        f"/sources/{source_id}/questions",
        json={"question": "What does alpha do?"},
        headers=headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "index_outdated"
    assert llm.calls == 0
    retried = client.post(f"/sources/{source_id}/retry", headers=headers)
    assert retried.status_code == 200
    assert retried.json()["status"] == "pending"
