"""Browser pages. They call the same API the tests call."""

import re
import uuid
from html import escape
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode, urlparse

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import MutableHeaders

from app.api.excerpt import numbered_excerpt
from app.api.html import render_answer
from app.query.citations import github_permalink
from app.settings import Settings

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
    from app.api.app import _session, _source_out
    from app.db.access import get_file_by_path, get_source, list_sources
    from app.db.models import User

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
            source = get_source(db, signed_in.id, source_id)
            if source is None:
                return page(
                    request,
                    "missing.html",
                    status_code=404,
                    user=user,
                    message="Source not found.",
                    title="Not found",
                )
            shown = _source_out(db, signed_in.id, source)
        return page(
            request,
            "ask.html",
            user=user,
            source=shown,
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
            source = get_source(db, signed_in.id, source_id)
            if source is None:
                return page(
                    request,
                    "missing.html",
                    status_code=404,
                    user=user,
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
            source_id=source_id,
            path=file_path,
            text=text,
            permalink=permalink,
            explain_url=f"/sources/{source_id}/ask?{query}",
            title=file_path,
        )

    app.mount("/static", StaticFiles(directory=str(_ROOT / "static")), name="static")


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
