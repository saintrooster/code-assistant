"""The site: repositories on the left, a chat on the right.

Run with: streamlit run streamlit_app.py
"""

import html
import secrets
import uuid
from datetime import datetime, timedelta, timezone

import streamlit as st
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from starlette.requests import Request
from starlette.responses import RedirectResponse

from app.ask import (
    ErrorEvent,
    FinalEvent,
    TokenEvent,
    answer_question,
    link_source_markers,
    visible_answer,
)
from app.db import (
    CodeChunk,
    QueryContext,
    User,
    create_job,
    create_source,
    create_upload,
    create_user,
    delete_source,
    get_query,
    get_source,
    list_citations,
    list_jobs,
    list_queries,
    list_query_contexts,
    list_sources,
)
from app.prepare import ScanError, parse_github_url
from app.providers import LLM, Embedder
from app.settings import Settings
from app.trace import (
    TraceChunk,
    TraceCitation,
    TraceRequest,
    TraceView,
    build_trace,
    citation_rows,
    request_lines,
    search_rows,
)
from app.web import (
    UPLOAD_EXTENSIONS,
    GitHubOAuth,
    OAuthError,
    _active_jobs,
    _recent_questions,
    _user_by_email,
)

SESSION_MAX_AGE = 14 * 24 * 60 * 60
STATE_MAX_AGE = 10 * 60


def sign_user(settings: Settings, user_id: str) -> str:
    """A signed token the browser keeps in the page address after sign-in."""
    return _serializer(settings, "site-user").dumps(user_id)


def read_user(settings: Settings, token: str) -> str | None:
    try:
        value = _serializer(settings, "site-user").loads(token, max_age=SESSION_MAX_AGE)
    except (BadSignature, SignatureExpired):
        return None
    return value if isinstance(value, str) else None


def sign_state(settings: Settings) -> str:
    """OAuth state that can be checked after GitHub redirects back."""
    return _serializer(settings, "site-oauth").dumps(secrets.token_urlsafe(16))


def valid_state(settings: Settings, state: str) -> bool:
    try:
        _serializer(settings, "site-oauth").loads(state, max_age=STATE_MAX_AGE)
    except (BadSignature, SignatureExpired):
        return False
    return True


def redirect_uri(settings: Settings) -> str:
    """Return the GitHub OAuth redirect URI.

    GitHub accepts the sign-in only when this string matches the Redirect URI
    saved on the OAuth app, including the path.
    """
    return settings.app_base_url.rstrip("/") + "/auth/callback"


async def github_callback(request: Request) -> RedirectResponse:
    """Send GitHub's code and state to the site root.

    Streamlit loads its page assets with relative URLs, so the nested
    /auth/callback path cannot render the app itself. The query string is
    preserved and the sign-in finishes on /.
    """
    query = request.scope.get("query_string", b"")
    if isinstance(query, bytes):
        query = query.decode("latin-1")
    location = f"/?{query}" if query else "/"
    return RedirectResponse(location, status_code=302)


def _serializer(settings: Settings, salt: str) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(settings.session_secret.get_secret_value(), salt=salt)


def main() -> None:
    st.set_page_config(page_title="Sources", layout="wide")
    settings = Settings()
    _finish_sign_in(settings)
    user_id = read_user(settings, st.query_params.get("session", ""))
    trace_id = st.query_params.get("trace", "")
    _top_bar(settings, user_id, "Trace" if trace_id else "Sources")
    if user_id is None:
        st.info("Sign in with GitHub to add a repository and ask questions about it.")
        return
    try:
        owner = uuid.UUID(user_id)
    except ValueError:
        st.query_params.clear()
        st.rerun()
        return
    if trace_id:
        _trace_page(settings, owner, trace_id)
        return
    _workspace(settings, owner)


def can_delete(status: str) -> bool:
    """A source can be removed while it waits, indexes, is ready, or has failed."""
    return status in {"pending", "indexing", "ready", "failed"}


def format_index_progress(
    stage: str | None, files_kept: int | None, embedded: int, total: int
) -> str:
    """Text that changes while embedding, so the page does not look frozen."""
    parts: list[str] = []
    if stage:
        parts.append(stage)
    if files_kept:
        parts.append(f"{files_kept} files")
    if total:
        parts.append(f"{embedded} of {total} chunks embedded")
    return " · ".join(parts)


def _top_bar(
    settings: Settings, user_id: str | None, title_text: str = "Sources"
) -> None:
    if user_id:
        title, account, action = st.columns([5, 4, 2], vertical_alignment="center")
        with account:
            name = _account_name(settings, user_id)
            if name:
                st.markdown(
                    f"<div style='text-align:right'>{html.escape(name)}</div>",
                    unsafe_allow_html=True,
                )
    else:
        title, action = st.columns([8, 2], vertical_alignment="center")
    with title:
        st.header(title_text)
    with action:
        if user_id:
            if st.button("Sign out", key="sign-out"):
                st.query_params.clear()
                st.session_state.clear()
                st.rerun()
        else:
            oauth = GitHubOAuth(settings)
            state = sign_state(settings)
            st.link_button(
                "Sign in with GitHub",
                oauth.authorize_url(state, redirect_uri(settings)),
            )


def _account_name(settings: Settings, user_id: str) -> str | None:
    try:
        owner = uuid.UUID(user_id)
    except ValueError:
        return None
    with _session(settings) as db:
        user = db.get(User, owner)
    if user is None:
        return None
    return user.email


def _finish_sign_in(settings: Settings) -> None:
    code = st.query_params.get("code", "")
    state = st.query_params.get("state", "")
    if not code or not state:
        return
    if not valid_state(settings, state):
        st.query_params.clear()
        st.error("The sign-in attempt expired. Try again.")
        return
    try:
        email = GitHubOAuth(settings).email_for_code(code, redirect_uri(settings))
    except OAuthError as error:
        st.query_params.clear()
        st.error(error.message)
        return
    with _session(settings) as db:
        user = _user_by_email(db, email)
        if user is None:
            user = create_user(db, email)
        token = sign_user(settings, str(user.id))
    st.query_params.clear()
    st.query_params["session"] = token
    st.rerun()


def _workspace(settings: Settings, owner: uuid.UUID) -> None:
    with _session(settings) as db:
        sources = list_sources(db, owner)
        chosen = _selected(sources)
        shown = None
        turns = []
        if chosen is not None:
            shown = get_source(db, owner, chosen)
            if shown is not None:
                queries = [
                    query
                    for query in list_queries(db, owner, shown.id)
                    if query.origin == "user"
                    and query.status in ("answered", "insufficient", "failed")
                ]
                spans = _span_lines(db, [query.id for query in queries])
                turns = [
                    (
                        query.id,
                        query.question,
                        link_source_markers(
                            visible_answer(query.answer or query.error_code),
                            origin=shown.origin,
                            commit_sha=shown.commit_sha,
                            spans=spans.get(query.id, {}),
                        ),
                    )
                    for query in queries
                ]
                origin = shown.origin
                status = shown.status
                stage = _stage(db, owner, shown.id)
                error = shown.error_message or shown.error_code
            else:
                origin = status = stage = error = None
        else:
            origin = status = stage = error = None
    _sidebar(settings, owner, sources, chosen)
    if shown is None:
        st.write("Choose a repository on the left, or add one there.")
        return
    st.subheader(origin)
    st.caption(f"{status} {stage or ''}".strip())
    if error and status == "failed":
        st.error(error)
    if status in ("pending", "indexing"):
        _watch(settings, owner, shown.id, status)
        if can_delete(status) and st.button("Delete", key="delete-source"):
            _delete(settings, owner, shown.id)
    for query_id, question, answer in turns:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.markdown(answer)
            if st.button("Show trace", key=f"trace-{query_id}"):
                st.query_params["trace"] = str(query_id)
                st.rerun()
    if status == "ready":
        _actions(settings, owner, shown.id)
        question = st.chat_input("Ask about this repository")
        if question:
            _ask(settings, owner, shown.id, question)
    elif status == "failed":
        _actions(settings, owner, shown.id)


def _sidebar(
    settings: Settings, owner: uuid.UUID, sources: list, chosen: uuid.UUID | None
) -> None:
    with st.sidebar:
        url = st.text_input(
            "GitHub repository", placeholder="https://github.com/owner/repo"
        )
        if st.button("Add repository", width="stretch"):
            _add_github(settings, owner, url)
        upload = st.file_uploader(
            "Documents", type=["md", "markdown", "rst", "txt", "zip"]
        )
        if upload is not None and st.button("Upload documents", width="stretch"):
            _add_upload(settings, owner, upload.name, upload.getvalue())
        st.subheader("Repositories")
        for index, source in enumerate(sources, start=1):
            label = f"{index}. {source.origin}"
            if st.button(
                label,
                key=f"repo-{source.id}",
                type="primary" if source.id == chosen else "secondary",
                width="stretch",
            ):
                st.session_state["source_id"] = str(source.id)
                st.rerun()
            st.caption(source.status)


def _span_lines(
    db, query_ids: list[uuid.UUID]
) -> dict[uuid.UUID, dict[str, tuple[str, int, int]]]:
    """Span label to the file and lines that label was given."""
    if not query_ids:
        return {}
    contexts = list(
        db.scalars(
            select(QueryContext).where(
                QueryContext.query_id.in_(query_ids),
                QueryContext.label.is_not(None),
            )
        )
    )
    chunk_ids = {row.chunk_id for row in contexts}
    if not chunk_ids:
        return {}
    chunks = {
        chunk.id: chunk
        for chunk in db.scalars(select(CodeChunk).where(CodeChunk.id.in_(chunk_ids)))
    }
    spans: dict[uuid.UUID, dict[str, tuple[str, int, int]]] = {}
    for row in contexts:
        chunk = chunks.get(row.chunk_id)
        if chunk is None or not row.label:
            continue
        spans.setdefault(row.query_id, {})[row.label] = (
            chunk.path,
            chunk.start_line,
            chunk.end_line,
        )
    return spans


def _trace_page(settings: Settings, owner: uuid.UUID, raw: str) -> None:
    """One answer: request, both searches, the merge, sent chunks, answer, citations."""
    if st.button("Back to chat"):
        del st.query_params["trace"]
        st.rerun()
    try:
        query_id = uuid.UUID(raw)
    except ValueError:
        st.error("This answer was not found.")
        return
    with _session(settings) as db:
        query = get_query(db, owner, query_id)
        if query is None:
            st.error("This answer was not found.")
            return
        contexts = list_query_contexts(db, owner, query_id)
        stored = list_citations(db, owner, query_id)
        chunk_ids = {row.chunk_id for row in contexts}
        chunk_ids.update(row.chunk_id for row in stored if row.chunk_id is not None)
        chunks = _chunks(db, chunk_ids)
        source = get_source(db, owner, query.repository_id)
        view = _trace_view(query, contexts, chunks, stored)
        origin = source.origin if source is not None else None
        commit_sha = source.commit_sha if source is not None else None
    _show_trace(view, origin, commit_sha)


def _chunks(db, chunk_ids: set[uuid.UUID]) -> dict[uuid.UUID, CodeChunk]:
    if not chunk_ids:
        return {}
    return {
        chunk.id: chunk
        for chunk in db.scalars(select(CodeChunk).where(CodeChunk.id.in_(chunk_ids)))
    }


def _trace_view(query, contexts, chunks, stored) -> TraceView:
    labels = {row.chunk_id: row.label for row in contexts}
    candidates = [_trace_chunk(row, chunks.get(row.chunk_id)) for row in contexts]
    citations = [
        TraceCitation(
            ordinal=row.ordinal,
            kind=row.kind,
            label=labels.get(row.chunk_id) if row.chunk_id is not None else None,
            path=chunks[row.chunk_id].path if row.chunk_id in chunks else None,
            start_line=row.start_line,
            end_line=row.end_line,
        )
        for row in stored
    ]
    return build_trace(
        TraceRequest(
            question=query.question,
            target_path=query.target_path,
            target_start_line=query.target_start_line,
            target_end_line=query.target_end_line,
            retrieval_mode=query.retrieval_mode,
            status=query.status,
            insufficient_reason=query.insufficient_reason,
            answer=query.answer,
            error_code=query.error_code,
            llm_model=query.llm_model,
            embedding_model=query.embedding_model,
            input_tokens=query.input_tokens,
            output_tokens=query.output_tokens,
            latency_ms=query.latency_ms,
            first_token_ms=query.first_token_ms,
        ),
        candidates,
        citations,
    )


def _trace_chunk(row, chunk: CodeChunk | None) -> TraceChunk:
    return TraceChunk(
        path=chunk.path if chunk is not None else "(missing chunk)",
        start_line=chunk.start_line if chunk is not None else 0,
        end_line=chunk.end_line if chunk is not None else 0,
        symbol_name=chunk.symbol_name if chunk is not None else None,
        text=chunk.text if chunk is not None else "",
        semantic_rank=row.semantic_rank,
        semantic_distance=row.semantic_distance,
        lexical_rank=row.lexical_rank,
        lexical_score=row.lexical_score,
        fused_rank=row.fused_rank,
        sent_to_model=row.sent_to_model,
        label=row.label,
    )


def _show_trace(view: TraceView, origin: str | None, commit_sha: str | None) -> None:
    for line in request_lines(view.request):
        st.write(line)
    st.caption(
        "The exact prompt sent to the model is not stored. "
        "The chunks below are the ones that were included."
    )
    st.subheader("Stages")
    for stage in view.stages:
        st.write(stage)
    _trace_table("Vector search", view.vector)
    _trace_table("Text search", view.lexical)
    _trace_table("Merged list", view.merged)
    st.subheader("Chunks sent to the model")
    if not view.selected:
        st.caption("None.")
    for chunk in view.selected:
        title = chunk.label or "sent"
        st.markdown(f"**{title}** `{chunk.path}` {chunk.start_line}-{chunk.end_line}")
        st.code(chunk.text)
    st.subheader("Answer")
    spans = {
        chunk.label: (chunk.path, chunk.start_line, chunk.end_line)
        for chunk in view.selected
        if chunk.label
    }
    st.markdown(
        link_source_markers(
            visible_answer(view.request.answer or view.request.error_code),
            origin=origin,
            commit_sha=commit_sha,
            spans=spans,
        )
    )
    st.subheader("Citations")
    rows = citation_rows(view.citations)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("None.")


def _trace_table(title: str, chunks: tuple[TraceChunk, ...]) -> None:
    st.subheader(title)
    rows = search_rows(chunks)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("None.")


def _selected(sources: list) -> uuid.UUID | None:
    raw = st.session_state.get("source_id")
    if not raw:
        return None
    try:
        source_id = uuid.UUID(str(raw))
    except ValueError:
        return None
    if any(source.id == source_id for source in sources):
        return source_id
    return None


def _watch(
    settings: Settings, owner: uuid.UUID, source_id: uuid.UUID, seen: str
) -> None:
    @st.fragment(run_every=3)
    def poll() -> None:
        with _session(settings) as db:
            source = get_source(db, owner, source_id)
            if source is None or source.status != seen:
                st.rerun()
                return
            stage, files_kept, embedded, total = _index_counts(db, owner, source_id)
        line = format_index_progress(stage, files_kept, embedded, total)
        if line:
            st.caption(line)

    poll()


def _index_counts(
    db, owner: uuid.UUID, source_id: uuid.UUID
) -> tuple[str | None, int | None, int, int]:
    jobs = list_jobs(db, owner, source_id)
    job = jobs[-1] if jobs else None
    total = db.scalar(
        select(func.count())
        .select_from(CodeChunk)
        .where(CodeChunk.repository_id == source_id)
    )
    embedded = db.scalar(
        select(func.count())
        .select_from(CodeChunk)
        .where(
            CodeChunk.repository_id == source_id,
            CodeChunk.embedding.is_not(None),
        )
    )
    return (
        job.stage if job is not None else None,
        job.files_kept if job is not None else None,
        int(embedded or 0),
        int(total or 0),
    )


def _actions(settings: Settings, owner: uuid.UUID, source_id: uuid.UUID) -> None:
    remove, retry = st.columns(2)
    with remove:
        if st.button("Delete"):
            _delete(settings, owner, source_id)
    with retry:
        if st.button("Retry"):
            _retry(settings, owner, source_id)


def _ask(
    settings: Settings, owner: uuid.UUID, source_id: uuid.UUID, question: str
) -> None:
    question = question.strip()
    if not question:
        return
    if len(question) > settings.question_max_characters:
        st.error("Question is longer than 2,000 characters.")
        return
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        box = st.empty()
        parts: list[str] = []

        def tokens():
            with _session(settings) as db:
                since = datetime.now(timezone.utc) - timedelta(minutes=1)
                if _recent_questions(db, owner, since) >= settings.questions_per_minute:
                    yield "Too many questions. Try again in a minute."
                    return
                source = get_source(db, owner, source_id)
                if source is None or source.status != "ready":
                    yield "This repository is not ready yet."
                    return
                embedder = Embedder(settings)
                llm = LLM(settings)
                for event in answer_question(
                    db, source, question, settings=settings, embedder=embedder, llm=llm
                ):
                    if isinstance(event, TokenEvent):
                        parts.append(event.text)
                        yield event.text
                    elif isinstance(event, ErrorEvent):
                        yield event.message
                    elif isinstance(event, FinalEvent):
                        parts.clear()
                        parts.append(event.answer)

        box.write_stream(tokens)
        if parts:
            box.markdown(parts[-1] if len(parts) == 1 else "".join(parts))
    st.rerun()


def _add_github(settings: Settings, owner: uuid.UUID, url: str) -> None:
    try:
        ref = parse_github_url(url.strip())
    except ScanError as error:
        st.sidebar.error(error.message)
        return
    with _session(settings) as db:
        if _busy_or_full(settings, db, owner):
            return
        source = create_source(
            db,
            owner,
            source_kind="github",
            origin=f"{ref.owner}/{ref.repo}",
            requested_ref=ref.ref or "",
        )
        create_job(db, owner, source.id, attempt=1)
        st.session_state["source_id"] = str(source.id)
    st.rerun()


def _add_upload(settings: Settings, owner: uuid.UUID, name: str, data: bytes) -> None:
    extension = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if extension not in UPLOAD_EXTENSIONS:
        st.sidebar.error("Upload must be one of: .md, .markdown, .rst, .txt, .zip.")
        return
    if len(data) > settings.upload_max_bytes:
        st.sidebar.error("Upload is too large.")
        return
    if not data:
        st.sidebar.error("Upload is empty.")
        return
    with _session(settings) as db:
        if _busy_or_full(settings, db, owner):
            return
        source = create_source(db, owner, source_kind="documentation", origin=name)
        create_upload(db, owner, source.id, name, data)
        create_job(db, owner, source.id, attempt=1)
        st.session_state["source_id"] = str(source.id)
    st.rerun()


def _delete(settings: Settings, owner: uuid.UUID, source_id: uuid.UUID) -> None:
    with _session(settings) as db:
        delete_source(db, owner, source_id)
    st.session_state.pop("source_id", None)
    st.rerun()


def _retry(settings: Settings, owner: uuid.UUID, source_id: uuid.UUID) -> None:
    with _session(settings) as db:
        source = get_source(db, owner, source_id)
        if source is None or source.status != "failed":
            st.error("Only a failed source can be retried.")
            return
        if _active_jobs(db, owner):
            st.error("Wait until the current source finishes indexing.")
            return
        jobs = list_jobs(db, owner, source.id)
        source.status = "pending"
        source.error_code = None
        source.error_message = None
        create_job(
            db,
            owner,
            source.id,
            attempt=(max(job.attempt for job in jobs) + 1) if jobs else 1,
        )
    st.rerun()


def _busy_or_full(settings: Settings, db, owner: uuid.UUID) -> bool:
    if _active_jobs(db, owner):
        st.sidebar.error("Wait until the current source finishes indexing.")
        return True
    start = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    created_today = sum(
        1 for source in list_sources(db, owner) if source.created_at >= start
    )
    if created_today >= settings.sources_per_day:
        st.sidebar.error("You can add 10 sources per day.")
        return True
    return False


def _stage(db, owner: uuid.UUID, source_id: uuid.UUID) -> str | None:
    jobs = list_jobs(db, owner, source_id)
    return jobs[-1].stage if jobs else None


@st.cache_resource
def _factory(url: str):
    engine = create_engine(url)
    return sessionmaker(bind=engine, expire_on_commit=False)


class _Session:
    def __init__(self, settings: Settings) -> None:
        self.db = _factory(settings.database_url)()

    def __enter__(self):
        return self.db

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.db.commit()
        else:
            self.db.rollback()
        self.db.close()


def _session(settings: Settings) -> _Session:
    return _Session(settings)


if __name__ == "__main__":
    main()
