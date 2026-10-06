"""Sign-in, sources, streamed questions, and plain-text inspection."""

# FastAPI reads Depends() and File() from argument defaults.
# ruff: noqa: B008

import json
import secrets
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath

import anyio
from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from starlette.middleware.sessions import SessionMiddleware

from app.api.html import render_answer
from app.api.oauth import GitHubOAuth, OAuthError
from app.db.access import (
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
from app.db.models import Repository, User
from app.providers.embeddings import Embedder
from app.providers.llm import LLM
from app.query.answer import ErrorEvent, Event, FinalEvent, TokenEvent, answer_question
from app.query.citations import github_permalink
from app.query.retrieval import Target
from app.scanner import ScanError, parse_github_url
from app.settings import Settings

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
    clock = now or (lambda: datetime.now(timezone.utc))
    factory = session_factory or _default_factory(settings)
    app = FastAPI()
    app.state.settings = settings
    app.state.factory = factory
    app.state.close_sessions = close_sessions
    app.state.oauth = oauth
    app.state.embedder = embedder
    app.state.llm = llm
    app.state.now = clock

    # Added first, so SessionMiddleware (added next) runs outside it and loads
    # the cookie before this check reads request.session.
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
        if source.status != "failed":
            raise APIError(409, "not_failed", "Only a failed source can be retried.")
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
            settings=app.state.settings,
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
                    yield _sse(event)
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
        lines = stored.text.splitlines()
        total = max(len(lines), 1)
        first = 1 if start is None else start
        last = total if end is None else end
        first = min(max(first, 1), total)
        last = min(max(last, first), total)
        context = app.state.settings.inspection_context_lines
        view_from = max(1, first - context)
        view_to = min(total, last + context)
        numbered = [
            f"{number}|{lines[number - 1]}" if number <= len(lines) else f"{number}|"
            for number in range(view_from, view_to + 1)
        ]
        permalink = None
        if source.source_kind == "github":
            permalink = github_permalink(
                source.origin, source.commit_sha, stored.path, first, last
            )
        headers = {"X-Permalink": permalink} if permalink else {}
        return PlainTextResponse("\n".join(numbered) + "\n", headers=headers)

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


def _sse(event: Event) -> str:
    if isinstance(event, TokenEvent):
        payload = {"text": event.text}
        name = "token"
    elif isinstance(event, ErrorEvent):
        payload = {"code": event.code, "message": event.message}
        name = "error"
    else:
        assert isinstance(event, FinalEvent)
        payload = event.model_dump(mode="json")
        payload["html"] = render_answer(event.answer)
        name = "final"
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"
