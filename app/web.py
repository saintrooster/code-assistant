"""The pages and the HTTP API."""

# ruff: noqa: B008

import json
import re
import secrets
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime, timedelta
from html import escape
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Literal
from urllib.parse import urlencode, urlparse

import anyio
import httpx
import nh3
import uvicorn
from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markdown_it import MarkdownIt
from pydantic import BaseModel
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from starlette.datastructures import MutableHeaders
from starlette.middleware.sessions import SessionMiddleware

from app.ask import (
    ErrorEvent,
    Event,
    FinalEvent,
    Target,
    TokenEvent,
    answer_question,
    github_permalink,
    index_outdated,
    visible_answer,
)
from app.db import (
    Citation,
    CodeChunk,
    Repository,
    User,
    create_job,
    create_source,
    create_upload,
    create_user,
    delete_source,
    get_file_by_path,
    get_source,
    list_jobs,
    list_queries,
    list_sources,
)
from app.prepare import (
    ScanError,
    parse_github_url,
)
from app.providers import LLM, Embedder
from app.settings import Settings


def numbered_excerpt(
    text: str, start: int | None, end: int | None, context: int
) -> tuple[str, int, int]:
    """Clamp the range to the file and include a few lines of context on each side."""
    lines = text.splitlines()
    total = max(len(lines), 1)
    first = 1 if start is None else start
    last = total if end is None else end
    first = min(max(first, 1), total)
    last = min(max(last, first), total)
    view_from = max(1, first - context)
    view_to = min(total, last + context)
    numbered = [
        f"{number}|{lines[number - 1]}" if number <= len(lines) else f"{number}|"
        for number in range(view_from, view_to + 1)
    ]
    return "\n".join(numbered) + "\n", first, last


_MARKDOWN = MarkdownIt("commonmark", {"html": False, "linkify": False})
_MARKDOWN.disable(["image"])

_TAGS = {
    "p",
    "br",
    "ul",
    "ol",
    "li",
    "code",
    "pre",
    "strong",
    "em",
    "a",
    "blockquote",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
}


def render_answer(markdown: str) -> str:
    """Markdown with HTML disabled, then a sanitizer. Images are dropped."""
    rendered = _MARKDOWN.render(markdown or "")
    clean = nh3.clean(
        rendered,
        tags=_TAGS,
        attributes={"a": {"href"}},
        url_schemes={"https"},
        link_rel="noopener noreferrer",
    )
    return _github_links_only(clean)


def _github_links_only(html: str) -> str:
    pieces: list[str] = []
    cursor = 0
    lower = html.lower()
    while True:
        start = lower.find("<a ", cursor)
        if start < 0:
            pieces.append(html[cursor:])
            break
        open_end = lower.find(">", start)
        close = lower.find("</a>", open_end)
        if open_end < 0 or close < 0:
            pieces.append(html[cursor:])
            break
        pieces.append(html[cursor:start])
        tag = html[start : open_end + 1]
        body = html[open_end + 1 : close]
        href = _href(tag)
        if href and _is_github(href):
            pieces.append(html[start : close + 4])
        else:
            pieces.append(body)
        cursor = close + 4
    return "".join(pieces)


def _href(tag: str) -> str | None:
    marker = 'href="'
    start = tag.lower().find(marker)
    if start < 0:
        return None
    value_at = start + len(marker)
    end = tag.find('"', value_at)
    if end < 0:
        return None
    return tag[value_at:end]


def _is_github(href: str) -> bool:
    parsed = urlparse(href)
    return parsed.scheme == "https" and parsed.hostname == "github.com"


class OAuthError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class GitHubOAuth:
    """Exchange a GitHub code for the user's email address."""

    def __init__(
        self, settings: Settings, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._transport = transport

    def authorize_url(self, state: str, redirect_uri: str | None = None) -> str:
        query = urlencode(
            {
                "client_id": self._settings.github_oauth_client_id,
                "redirect_uri": redirect_uri or self._redirect(),
                "scope": "read:user user:email",
                "state": state,
            }
        )
        return f"https://github.com/login/oauth/authorize?{query}"

    def email_for_code(self, code: str, redirect_uri: str | None = None) -> str:
        token = self._token(code, redirect_uri)
        with httpx.Client(transport=self._transport, timeout=30.0) as client:
            user = client.get(
                "https://api.github.com/user",
                headers=_headers(token),
            )
            emails = client.get(
                "https://api.github.com/user/emails",
                headers=_headers(token),
            )
        if user.status_code >= 400:
            raise OAuthError("github_rejected", "GitHub did not return the user")
        body = user.json()
        email = _primary_email(emails.json() if emails.status_code < 400 else [])
        if email:
            return email
        login = str(body.get("login") or body.get("id") or "user")
        return f"{login}@users.noreply.github.com"

    def _token(self, code: str, redirect_uri: str | None = None) -> str:
        secret = self._settings.github_oauth_client_secret
        if secret is None or not secret.get_secret_value():
            raise OAuthError("oauth_not_configured", "GitHub OAuth is not configured")
        with httpx.Client(transport=self._transport, timeout=30.0) as client:
            response = client.post(
                "https://github.com/login/oauth/access_token",
                data={
                    "client_id": self._settings.github_oauth_client_id,
                    "client_secret": secret.get_secret_value(),
                    "code": code,
                    "redirect_uri": redirect_uri or self._redirect(),
                },
                headers={"Accept": "application/json"},
            )
        if response.status_code >= 400:
            raise OAuthError("github_rejected", "GitHub rejected the sign-in code")
        token = str(response.json().get("access_token") or "")
        if not token:
            raise OAuthError("github_rejected", "GitHub did not return an access token")
        return token

    def _redirect(self) -> str:
        return self._settings.app_base_url.rstrip("/") + "/auth/callback"


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "pr1",
    }


def _primary_email(payload: object) -> str | None:
    if not isinstance(payload, list):
        return None
    verified = [row for row in payload if isinstance(row, dict) and row.get("verified")]
    for row in verified:
        if row.get("primary") and row.get("email"):
            return str(row["email"])
    for row in verified:
        if row.get("email"):
            return str(row["email"])
    return None


_ROOT = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(_ROOT / "templates"))

CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


class ContentSecurityPolicy:
    """Attach the page policy. No inline scripts, and images only from this host."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_policy(message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["content-security-policy"] = CSP
            await send(message)

        await self.app(scope, receive, send_with_policy)


def provider_notice(settings: Settings) -> str:
    """Name the providers that receive file contents and questions."""
    embed_host = (
        urlparse(settings.embedding_base_url).netloc or settings.embedding_base_url
    )
    answer_host = urlparse(settings.llm_base_url).netloc or settings.llm_base_url
    return (
        "Indexed file contents and questions are sent to the embedding provider "
        f"{settings.embedding_model} ({embed_host}) and the answer provider "
        f"{settings.llm_model} ({answer_host})."
    )


def render_template(name: str, **context: object) -> str:
    context.setdefault("csrf", "")
    context.setdefault("user", None)
    context.setdefault("title", "Sources")
    return templates.env.get_template(name).render(**context)


def render_final(source_id: uuid.UUID, status: str, answer: str, sources: list) -> str:
    """Server HTML for a finished answer. Insufficient answers list no sources."""
    shown = [] if status == "insufficient" else _listed(source_id, sources)
    linked = [] if status == "insufficient" else sources
    body = _link_citations(render_answer(answer), source_id, linked)
    return render_template(
        "answer.html", status=status, body=body, sources=shown, message=""
    )


def register_pages(app: FastAPI) -> None:
    from app.db import User, get_file_by_path, get_source, list_sources

    def page(request: Request, name: str, status_code: int = 200, **context: object):
        context.setdefault("csrf", request.session.get("csrf", ""))
        context.setdefault("user", None)
        context.setdefault("title", "Sources")
        return templates.TemplateResponse(
            request, name, context, status_code=status_code
        )

    def current_user(request: Request, db) -> User | None:
        raw = request.session.get("user_id")
        if not raw:
            return None
        try:
            user_id = uuid.UUID(str(raw))
        except ValueError:
            return None
        user = db.get(User, user_id)
        return user if isinstance(user, User) else None

    def account(user: User) -> SimpleNamespace:
        # Copy the fields the template needs before the database session closes.
        return SimpleNamespace(email=user.email)

    @app.get("/")
    def sources_page(request: Request):
        user = None
        sources = []
        if request.session.get("user_id"):
            with _session(app) as db:
                signed_in = current_user(request, db)
                if signed_in is not None:
                    user = account(signed_in)
                    sources = [
                        _source_out(db, signed_in.id, source)
                        for source in list_sources(db, signed_in.id)
                    ]
        notice = provider_notice(app.state.settings) if user and not sources else None
        return page(request, "sources.html", user=user, sources=sources, notice=notice)

    @app.get("/sources/{source_id}/ask")
    def ask_page(
        request: Request,
        source_id: uuid.UUID,
        path: str = "",
        start: int | None = None,
        end: int | None = None,
    ):
        if not request.session.get("user_id"):
            return RedirectResponse("/auth/login", status_code=302)
        with _session(app) as db:
            signed_in = current_user(request, db)
            if signed_in is None:
                return RedirectResponse("/auth/login", status_code=302)
            user = account(signed_in)
            sources = _sidebar(db, signed_in.id)
            source = get_source(db, signed_in.id, source_id)
            if source is None:
                return page(
                    request,
                    "missing.html",
                    status_code=404,
                    user=user,
                    sources=sources,
                    message="Source not found.",
                    title="Not found",
                )
            shown = _source_out(db, signed_in.id, source)
            turns = _conversation(db, signed_in.id, source)
        return page(
            request,
            "ask.html",
            user=user,
            sources=sources,
            active_id=shown.id,
            source=shown,
            turns=turns,
            question="Explain this." if path else "",
            target_path=path,
            target_start=start,
            target_end=end,
            title=shown.origin,
        )

    @app.get("/sources/{source_id}/view")
    def view_page(
        request: Request,
        source_id: uuid.UUID,
        path: str,
        start: int | None = None,
        end: int | None = None,
    ):
        if not request.session.get("user_id"):
            return RedirectResponse("/auth/login", status_code=302)
        with _session(app) as db:
            signed_in = current_user(request, db)
            if signed_in is None:
                return RedirectResponse("/auth/login", status_code=302)
            user = account(signed_in)
            sources = _sidebar(db, signed_in.id)
            source = get_source(db, signed_in.id, source_id)
            if source is None:
                return page(
                    request,
                    "missing.html",
                    status_code=404,
                    user=user,
                    sources=sources,
                    message="Source not found.",
                    title="Not found",
                )
            stored = get_file_by_path(db, signed_in.id, source.id, path)
            if stored is None:
                return page(
                    request,
                    "missing.html",
                    status_code=404,
                    user=user,
                    sources=sources,
                    message="File not found.",
                    title="Not found",
                )
            file_path = stored.path
            text, first, last = numbered_excerpt(
                stored.text,
                start,
                end,
                app.state.settings.inspection_context_lines,
            )
            permalink = None
            if source.source_kind == "github":
                permalink = github_permalink(
                    source.origin, source.commit_sha, file_path, first, last
                )
        query = urlencode({"path": file_path, "start": first, "end": last})
        return page(
            request,
            "view.html",
            user=user,
            sources=sources,
            active_id=source_id,
            source_id=source_id,
            path=file_path,
            text=text,
            permalink=permalink,
            explain_url=f"/sources/{source_id}/ask?{query}",
            title=file_path,
        )

    app.mount("/static", StaticFiles(directory=str(_ROOT / "static")), name="static")


def _sidebar(db: Session, owner_id: uuid.UUID) -> list:
    return [_source_out(db, owner_id, source) for source in list_sources(db, owner_id)]


def _conversation(
    db: Session, owner_id: uuid.UUID, source: Repository
) -> list[SimpleNamespace]:
    """Past questions in this repository, ready to draw as chat bubbles."""
    turns = []
    for query in list_queries(db, owner_id, source.id):
        if query.origin != "user" or query.status not in (
            "answered",
            "insufficient",
            "failed",
        ):
            continue
        if query.status == "failed":
            html = render_template(
                "answer.html",
                status="failed",
                message=visible_answer("failed", None, query.error_code),
                sources=[],
            )
        else:
            html = render_final(
                source.id,
                query.status,
                query.answer or "",
                _stored_sources(db, source, query.id),
            )
        turns.append(SimpleNamespace(question=query.question, html=html))
    return turns


def _stored_sources(db: Session, source: Repository, query_id: uuid.UUID) -> list:
    citations = db.scalars(
        select(Citation).where(Citation.query_id == query_id).order_by(Citation.ordinal)
    )
    locations = []
    for item in citations:
        chunk = db.get(CodeChunk, item.chunk_id) if item.chunk_id else None
        path = chunk.path if chunk is not None else None
        permalink = None
        if (
            item.kind == "span"
            and source.source_kind == "github"
            and path
            and item.start_line is not None
            and item.end_line is not None
        ):
            permalink = github_permalink(
                source.origin,
                source.commit_sha,
                path,
                item.start_line,
                item.end_line,
            )
        locations.append(
            SimpleNamespace(
                ordinal=item.ordinal,
                path=path,
                symbol_name=chunk.symbol_name if chunk is not None else None,
                section_title=chunk.section_title if chunk is not None else None,
                start_line=item.start_line,
                end_line=item.end_line,
                permalink=permalink,
            )
        )
    return locations


def _listed(source_id: uuid.UUID, sources: list) -> list[SimpleNamespace]:
    listed = []
    for source in sources:
        listed.append(
            SimpleNamespace(
                path=source.path,
                symbol_name=source.symbol_name,
                section_title=source.section_title,
                start_line=source.start_line,
                end_line=source.end_line,
                permalink=source.permalink,
                viewer=_viewer_href(source_id, source),
            )
        )
    return listed


def _viewer_href(source_id: uuid.UUID, source) -> str | None:
    if not source.path:
        return None
    pairs = [("path", source.path)]
    if source.start_line:
        pairs.append(("start", source.start_line))
    if source.end_line:
        pairs.append(("end", source.end_line))
    return f"/sources/{source_id}/view?{urlencode(pairs)}"


def _link_citations(html: str, source_id: uuid.UUID, sources: list) -> str:
    by_ordinal = {source.ordinal: source for source in sources}

    def replace(match) -> str:
        source = by_ordinal.get(int(match.group(1)))
        href = _viewer_href(source_id, source) if source is not None else None
        if href is None:
            return match.group(0)
        return f'<a href="{escape(href, quote=True)}">{match.group(0)}</a>'

    return re.sub(r"\[S(\d+)\]", replace, html)


# FastAPI reads Depends() and File() from argument defaults.
# ruff: noqa: B008


UPLOAD_EXTENSIONS = {".md", ".markdown", ".rst", ".txt", ".zip"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class CSRFMiddleware:
    """Reject a signed-in state change that did not send the session CSRF token."""

    def __init__(self, app: Callable) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["method"] in SAFE_METHODS:
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if request.session.get("user_id"):
            expected = str(request.session.get("csrf") or "")
            sent = request.headers.get("x-csrf-token") or ""
            if not expected or not secrets.compare_digest(sent, expected):
                response = JSONResponse(
                    status_code=403,
                    content={
                        "code": "csrf",
                        "message": "This request is missing a valid CSRF token.",
                    },
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class APIError(Exception):
    def __init__(
        self, status_code: int, code: str, message: str, **extra: object
    ) -> None:
        super().__init__(message)
        self.status = status_code
        self.code = code
        self.message = message
        self.extra = extra


class GitHubIn(BaseModel):
    url: str


class QuestionIn(BaseModel):
    question: str
    target_path: str | None = None
    target_start_line: int | None = None
    target_end_line: int | None = None
    # None keeps the server default (ANSWER_MODE).
    mode: Literal["classic", "agentic"] | None = None


class SourceOut(BaseModel):
    id: uuid.UUID
    source_kind: str
    origin: str
    requested_ref: str
    status: str
    stage: str | None = None
    file_count: int | None = None
    chunk_count: int | None = None
    commit_sha: str | None = None
    error_code: str | None = None
    error_message: str | None = None


def create_app(
    settings: Settings | None = None,
    *,
    session_factory: Callable[[], Session] | None = None,
    close_sessions: bool = True,
    oauth: GitHubOAuth | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    now: Callable[[], datetime] | None = None,
) -> FastAPI:
    settings = settings or Settings()
    oauth = oauth or GitHubOAuth(settings)
    clock = now or (lambda: datetime.now(UTC))
    factory = session_factory or _default_factory(settings)
    app = FastAPI()
    app.state.settings = settings
    app.state.factory = factory
    app.state.close_sessions = close_sessions
    app.state.oauth = oauth
    app.state.embedder = embedder
    app.state.llm = llm
    app.state.now = clock

    # Added first, so SessionMiddleware (added last) runs outside it and loads
    # the cookie before the CSRF check reads request.session.
    app.add_middleware(ContentSecurityPolicy)
    app.add_middleware(CSRFMiddleware)
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret.get_secret_value(),
        session_cookie="session",
        same_site="lax",
        https_only=settings.session_https_only,
        max_age=14 * 24 * 60 * 60,
    )

    @app.exception_handler(APIError)
    async def api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content={"code": exc.code, "message": exc.message, **exc.extra},
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/auth/login")
    def login(request: Request) -> RedirectResponse:
        state = secrets.token_urlsafe(24)
        request.session["oauth_state"] = state
        return RedirectResponse(oauth.authorize_url(state), status_code=302)

    @app.get("/auth/callback")
    def callback(request: Request, code: str = "", state: str = "") -> RedirectResponse:
        expected = str(request.session.pop("oauth_state", "") or "")
        if not code or not expected or not secrets.compare_digest(state, expected):
            raise APIError(
                400, "invalid_state", "The sign-in attempt expired. Try again."
            )
        try:
            email = oauth.email_for_code(code)
        except OAuthError as error:
            raise APIError(400, error.code, error.message) from error
        with _session(app) as db:
            user = _user_by_email(db, email)
            if user is None:
                user = create_user(db, email)
            user_id = str(user.id)
        csrf = secrets.token_urlsafe(24)
        request.session["user_id"] = user_id
        request.session["csrf"] = csrf
        response = RedirectResponse("/", status_code=302)
        response.set_cookie(
            "csrf_token",
            csrf,
            httponly=False,
            secure=settings.session_https_only,
            samesite="lax",
            max_age=14 * 24 * 60 * 60,
            path="/",
        )
        return response

    @app.post("/auth/logout")
    def logout(request: Request) -> dict[str, str]:
        request.session.clear()
        return {"status": "signed_out"}

    @app.post("/sources/github", status_code=201)
    def add_github(
        body: GitHubIn,
        user: User = Depends(_user),
        db: Session = Depends(_db),
    ) -> SourceOut:
        _room_for_source(app, db, user.id)
        try:
            ref = parse_github_url(body.url)
        except ScanError as error:
            raise APIError(400, error.code, error.message) from error
        source = create_source(
            db,
            user.id,
            source_kind="github",
            origin=f"{ref.owner}/{ref.repo}",
            requested_ref=ref.ref or "",
        )
        create_job(db, user.id, source.id, attempt=1)
        return _source_out(db, user.id, source)

    @app.post("/sources/upload", status_code=201)
    async def add_upload(
        upload: UploadFile = File(...),
        user: User = Depends(_user),
        db: Session = Depends(_db),
    ) -> SourceOut:
        _room_for_source(app, db, user.id)
        name = PurePosixPath((upload.filename or "").replace("\\", "/")).name
        extension = PurePosixPath(name).suffix.lower()
        if extension not in UPLOAD_EXTENSIONS:
            raise APIError(
                400,
                "unsupported_upload",
                "Upload must be one of: .md, .markdown, .rst, .txt, .zip.",
            )
        data = await upload.read()
        if len(data) > app.state.settings.upload_max_bytes:
            raise APIError(
                400,
                "upload_too_large",
                f"Upload is larger than {app.state.settings.upload_max_bytes} bytes.",
            )
        if not data:
            raise APIError(400, "unsupported_upload", "Upload is empty.")
        source = create_source(db, user.id, source_kind="documentation", origin=name)
        create_upload(db, user.id, source.id, name, data)
        create_job(db, user.id, source.id, attempt=1)
        return _source_out(db, user.id, source)

    @app.get("/sources")
    def list_user_sources(
        user: User = Depends(_user), db: Session = Depends(_db)
    ) -> list[SourceOut]:
        return [
            _source_out(db, user.id, source) for source in list_sources(db, user.id)
        ]

    @app.get("/sources/{source_id}")
    def read_source(
        source_id: uuid.UUID,
        user: User = Depends(_user),
        db: Session = Depends(_db),
    ) -> SourceOut:
        return _source_out(db, user.id, _owned(db, user.id, source_id))

    @app.post("/sources/{source_id}/retry")
    def retry_source(
        source_id: uuid.UUID,
        user: User = Depends(_user),
        db: Session = Depends(_db),
    ) -> SourceOut:
        source = _owned(db, user.id, source_id)
        outdated = source.status == "ready" and index_outdated(
            source, app.state.settings
        )
        if source.status != "failed" and not outdated:
            raise APIError(
                409,
                "not_failed",
                "Only a failed or outdated source can be indexed again.",
            )
        if _active_jobs(db, user.id):
            raise APIError(
                429,
                "indexing_busy",
                "Wait until the current source finishes indexing.",
            )
        jobs = list_jobs(db, user.id, source.id)
        source.status = "pending"
        source.error_code = None
        source.error_message = None
        create_job(
            db,
            user.id,
            source.id,
            attempt=(max(job.attempt for job in jobs) + 1) if jobs else 1,
        )
        return _source_out(db, user.id, source)

    @app.delete("/sources/{source_id}", status_code=204)
    def remove_source(
        source_id: uuid.UUID,
        user: User = Depends(_user),
        db: Session = Depends(_db),
    ) -> None:
        if not delete_source(db, user.id, source_id):
            raise APIError(404, "not_found", "Source not found.")

    @app.post("/sources/{source_id}/questions")
    def ask(
        source_id: uuid.UUID,
        body: QuestionIn,
        request: Request,
        user: User = Depends(_user),
        db: Session = Depends(_db),
    ) -> StreamingResponse:
        source = _owned(db, user.id, source_id)
        question = body.question.strip()
        if not question:
            raise APIError(400, "question_empty", "Enter a question.")
        if len(body.question) > app.state.settings.question_max_characters:
            raise APIError(
                400, "question_too_long", "Question is longer than 2,000 characters."
            )
        if (body.target_start_line or body.target_end_line) and not body.target_path:
            raise APIError(400, "invalid_target", "A line range needs a target path.")
        since = app.state.now() - timedelta(minutes=1)
        if (
            _recent_questions(db, user.id, since)
            >= app.state.settings.questions_per_minute
        ):
            raise APIError(
                429, "question_rate_limit", "Too many questions. Try again in a minute."
            )
        if source.status != "ready":
            raise APIError(
                409,
                "not_ready",
                f"This source is {source.status} and cannot be asked yet.",
                status=source.status,
            )
        outdated = index_outdated(source, app.state.settings)
        if outdated:
            raise APIError(409, "index_outdated", outdated)
        target = None
        if body.target_path:
            target = Target(
                path=body.target_path,
                start_line=body.target_start_line,
                end_line=body.target_end_line,
            )
        stream = answer_question(
            db,
            source,
            question,
            target,
            settings=(
                app.state.settings.model_copy(update={"answer_mode": body.mode})
                if body.mode
                else app.state.settings
            ),
            embedder=app.state.embedder,
            llm=app.state.llm,
        )

        async def generate() -> AsyncIterator[str]:
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await anyio.to_thread.run_sync(_next_event, stream)
                    except _StreamFinished:
                        break
                    yield _sse(event, source.id)
            finally:
                _close_stream(stream)
                await anyio.to_thread.run_sync(db.commit)

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.get("/sources/{source_id}/files")
    def inspect_file(
        source_id: uuid.UUID,
        path: str,
        start: int | None = None,
        end: int | None = None,
        user: User = Depends(_user),
        db: Session = Depends(_db),
    ) -> PlainTextResponse:
        source = _owned(db, user.id, source_id)
        stored = get_file_by_path(db, user.id, source.id, path)
        if stored is None:
            raise APIError(404, "not_found", "File not found.")
        numbered, first, last = numbered_excerpt(
            stored.text, start, end, app.state.settings.inspection_context_lines
        )
        permalink = None
        if source.source_kind == "github":
            permalink = github_permalink(
                source.origin, source.commit_sha, stored.path, first, last
            )
        headers = {"X-Permalink": permalink} if permalink else {}
        return PlainTextResponse(numbered, headers=headers)

    register_pages(app)
    return app


def _default_factory(settings: Settings) -> Callable[[], Session]:
    engine = create_engine(settings.database_url)
    maker = sessionmaker(bind=engine)

    def factory() -> Session:
        return maker()

    return factory


def _session(app: FastAPI):
    return _SessionScope(app)


class _SessionScope:
    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self.db: Session | None = None

    def __enter__(self) -> Session:
        self.db = self.app.state.factory()
        return self.db

    def __exit__(self, exc_type, exc, tb) -> None:
        assert self.db is not None
        if exc_type is None:
            self.db.commit()
        else:
            self.db.rollback()
        if self.app.state.close_sessions:
            self.db.close()


def _db(request: Request) -> Iterator[Session]:
    scope = _SessionScope(request.app)
    db = scope.__enter__()
    try:
        yield db
        scope.__exit__(None, None, None)
    except Exception as error:
        scope.__exit__(type(error), error, error.__traceback__)
        raise


def _user(request: Request, db: Session = Depends(_db)) -> User:
    raw = request.session.get("user_id")
    if not raw:
        raise APIError(401, "unauthenticated", "Sign in required.")
    try:
        user_id = uuid.UUID(str(raw))
    except ValueError as error:
        raise APIError(401, "unauthenticated", "Sign in required.") from error
    user = db.get(User, user_id)
    if user is None:
        raise APIError(401, "unauthenticated", "Sign in required.")
    return user


def _user_by_email(db: Session, email: str) -> User | None:
    from sqlalchemy import select

    return db.scalar(select(User).where(User.email == email))


def _owned(db: Session, owner_id: uuid.UUID, source_id: uuid.UUID) -> Repository:
    source = get_source(db, owner_id, source_id)
    if source is None:
        raise APIError(404, "not_found", "Source not found.")
    return source


def _room_for_source(app: FastAPI, db: Session, owner_id: uuid.UUID) -> None:
    if _active_jobs(db, owner_id):
        raise APIError(
            429, "indexing_busy", "Wait until the current source finishes indexing."
        )
    start = app.state.now().replace(hour=0, minute=0, second=0, microsecond=0)
    created_today = sum(
        1 for source in list_sources(db, owner_id) if source.created_at >= start
    )
    if created_today >= app.state.settings.sources_per_day:
        raise APIError(429, "source_quota", "You can add 10 sources per day.")


def _active_jobs(db: Session, owner_id: uuid.UUID) -> int:
    count = 0
    for source in list_sources(db, owner_id):
        for job in list_jobs(db, owner_id, source.id):
            if job.status in {"queued", "running"}:
                count += 1
    return count


def _recent_questions(db: Session, owner_id: uuid.UUID, since: datetime) -> int:
    count = 0
    for source in list_sources(db, owner_id):
        for query in list_queries(db, owner_id, source.id):
            if query.created_at >= since:
                count += 1
    return count


def _source_out(db: Session, owner_id: uuid.UUID, source: Repository) -> SourceOut:
    jobs = list_jobs(db, owner_id, source.id)
    stage = jobs[-1].stage if jobs else None
    return SourceOut(
        id=source.id,
        source_kind=source.source_kind,
        origin=source.origin,
        requested_ref=source.requested_ref,
        status=source.status,
        stage=stage,
        file_count=source.file_count,
        chunk_count=source.chunk_count,
        commit_sha=source.commit_sha,
        error_code=source.error_code,
        error_message=source.error_message,
    )


class _StreamFinished(Exception):
    pass


def _next_event(stream: Iterator[Event]) -> Event:
    try:
        return next(stream)
    except StopIteration as error:
        raise _StreamFinished from error


def _close_stream(stream: Iterator[Event]) -> None:
    closer = getattr(stream, "close", None)
    if closer is None:
        return
    try:
        closer()
    except GeneratorExit:
        return


def _sse(event: Event, source_id: uuid.UUID | None = None) -> str:
    if isinstance(event, TokenEvent):
        payload = {"text": event.text}
        name = "token"
    elif isinstance(event, ErrorEvent):
        payload = {
            "code": event.code,
            "message": event.message,
            "display_message": visible_answer("failed", None, event.code),
        }
        name = "error"
    else:
        assert isinstance(event, FinalEvent)
        payload = event.model_dump(mode="json")
        payload["answer"] = visible_answer(event.status, event.answer)
        payload["html"] = render_final(
            source_id or uuid.UUID(int=0),
            event.status,
            event.answer,
            event.sources,
        )
        name = "final"
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


def main() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
