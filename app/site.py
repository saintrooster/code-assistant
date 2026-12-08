"""The site: repositories on the left, a chat on the right.

Run with: streamlit run streamlit_app.py
"""

import html
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

import httpx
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
    index_outdated,
    link_source_markers,
    visible_answer,
)
from app.db import (
    CodeChunk,
    EvalRun,
    Evaluation,
    Query,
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
    list_files,
    list_jobs,
    list_queries,
    list_query_contexts,
    list_sources,
)
from app.eval import (
    METRIC_BANDS,
    METRIC_LABELS,
    EvalFailure,
    benchmark_scope,
    eval_block_reason,
    format_metric,
    load_golden,
    metric_band,
    run_eval,
)
from app.prepare import ScanError, parse_github_url
from app.providers import LLM, Embedder
from app.repo_eval import source_tree_lines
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
AGENTIC_KEY = "agentic-mode"


def chosen_mode(settings: Settings, agentic: bool | None) -> Settings:
    """The settings for one question. The toggle wins; unset keeps the default."""
    if agentic is None:
        return settings
    mode = "agentic" if agentic else "classic"
    if settings.answer_mode == mode:
        return settings
    return settings.model_copy(update={"answer_mode": mode})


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


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"] { background: #0b0f16; color: #e7edf6; }
        .block-container {
            padding: 0.9rem 1.1rem 0.6rem !important;
            max-width: 100% !important;
        }
        header[data-testid="stHeader"] { background: transparent; }
        section[data-testid="stSidebar"] {
            background: #10141c;
            border-right: 1px solid #243044;
        }
        @media (min-width: 1100px) {
            section[data-testid="stSidebar"] {
                width: 248px !important;
                min-width: 248px !important;
            }
        }
        [data-testid="stSidebarHeader"] { height: 0; min-height: 0; padding: 0; }
        [data-testid="stSidebarUserContent"] {
            height: 100%;
        }
        [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {
            display: flex;
            flex-direction: column;
            min-height: calc(100vh - 2.2rem);
        }
        [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] > :has(.account-anchor) {
            margin-top: auto;
        }
        section[data-testid="stSidebar"] .stButton > button {
            justify-content: flex-start;
            text-align: left;
            background: transparent;
            border: 1px solid transparent;
            color: #b7c3d6;
            border-radius: 8px;
            min-height: 2.1rem;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: rgba(37, 99, 235, 0.22);
            border-color: rgba(96, 165, 250, 0.35);
            color: #f8fbff;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background: #1a2230;
            color: #f8fbff;
        }
        .brand-title { font-size: 1.05rem; font-weight: 650; color: #f8fbff; }
        .brand-sub, .account-name, .repo-meta { color: #8b97ab; font-size: 0.82rem; }
        .account-name { margin: 0.2rem 0 0.4rem; word-break: break-all; }
        .nav-label {
            margin: 0.8rem 0 0.25rem;
            color: #7f8da3;
            font-size: 0.75rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .repo-title-row { display: flex; gap: 0.7rem; align-items: center; }
        .repo-name { font-size: 1.35rem; font-weight: 680; color: #f8fbff; line-height: 1.2; }
        .repo-desc { color: #8b97ab; font-size: 0.86rem; margin-top: 0.15rem; }
        .gh-mark { width: 32px; height: 32px; flex: 0 0 32px; }
        .page-title { font-size: 1.45rem; font-weight: 680; color: #f8fbff; }
        .user-row { display: flex; justify-content: flex-end; margin: 0.4rem 0 0.4rem 18%; }
        .user-bubble {
            background: #1d4ed8;
            color: #ffffff;
            border-radius: 14px;
            padding: 0.65rem 0.9rem;
            line-height: 1.45;
            display: flex;
            align-items: center;
        }
        [class*="st-key-answer-"] {
            background: #151b26;
            border: 1px solid #2a3548;
            border-radius: 14px;
            padding: 0.35rem 0.35rem 0.15rem 0.75rem;
            color: #d5deea;
            margin-bottom: 0.45rem;
        }
        [class*="st-key-answer-"] p { color: #d5deea; }
        [class*="st-key-trace-"] button {
            background: transparent !important;
            border: 1px solid #2a3548 !important;
            color: #9aa6b8 !important;
            min-height: 1.35rem !important;
            height: 1.45rem !important;
            padding: 0 0.45rem !important;
            font-size: 0.72rem !important;
            border-radius: 6px !important;
        }
        [class*="st-key-again-"] button {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: #7f8da3 !important;
            width: 22px !important;
            min-width: 22px !important;
            height: 22px !important;
            min-height: 22px !important;
            padding: 0 !important;
            font-size: 0.95rem !important;
            line-height: 1 !important;
        }
        [class*="st-key-again-"] button:hover { color: #e7edf6 !important; }
        .st-key-chat-history {
            height: calc(100vh - 340px) !important;
            max-height: calc(100vh - 340px) !important;
            overflow-y: auto !important;
            margin-bottom: 0 !important;
        }
        [data-testid="stForm"] {
            margin-bottom: 0;
            padding-bottom: 0;
        }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
            gap: 0.45rem !important;
            align-items: center !important;
            width: 100%;
        }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child,
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
            flex: 0 0 56px !important;
            width: 56px !important;
            min-width: 56px !important;
            max-width: 56px !important;
        }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {
            flex: 1 1 auto !important;
            width: auto !important;
            min-width: 0 !important;
            max-width: none !important;
        }
        [data-testid="stForm"] [data-testid="stFileUploader"] {
            width: 52px !important;
            height: 52px !important;
            min-height: 52px !important;
            max-height: 52px !important;
            overflow: hidden !important;
            border-radius: 8px;
            background: #121822;
            border: 1px solid #2a3548;
            position: relative;
        }
        [data-testid="stForm"] [data-testid="stFileUploader"] * {
            opacity: 0 !important;
        }
        [data-testid="stForm"] [data-testid="stFileUploader"]::after {
            content: "+";
            position: absolute;
            inset: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #e7edf6;
            font-size: 1.5rem;
            pointer-events: none;
        }
        .attach-hint {
            color: #8b97ab;
            font-size: 0.68rem;
            line-height: 1.2;
            margin: 0.28rem 0 0;
            white-space: nowrap;
        }
        [data-testid="stForm"] [data-testid="stTextArea"] textarea {
            min-height: 84px !important;
        }
        [data-testid="stForm"] [data-testid="stFormSubmitButton"] button {
            width: 52px;
            min-width: 52px;
            height: 52px;
            min-height: 52px;
            padding: 0;
            border-radius: 8px;
            font-size: 0.72rem;
        }
        .tree-link { color: #9eb7ff; text-decoration: none; }
        .tree-link:hover { text-decoration: underline; }
        div[data-testid="stHorizontalBlock"]:has(.sources-anchor) {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: flex-start !important;
            width: 100%;
        }
        div[data-testid="stColumn"]:has(.history-anchor) {
            flex: 1 1 0% !important;
            width: auto !important;
            min-width: 0 !important;
            max-width: none !important;
        }
        div[data-testid="stColumn"]:has(.sources-anchor) {
            flex: 0 0 280px !important;
            width: 280px !important;
            min-width: 240px !important;
            max-width: 300px !important;
            background: #10141c;
            border: 1px solid #243044;
            border-radius: 12px;
            padding: 0.35rem 0.55rem 0.8rem;
            max-height: calc(100vh - 190px);
            overflow-y: auto;
        }
        div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea {
            background: #121822;
            border: 1px solid #2a3548;
            border-radius: 10px;
            color: #e7edf6;
        }
        .stButton > button[kind="primary"] {
            background: #1d4ed8;
            border-color: #1d4ed8;
            color: white;
        }
        .metric-card {
            background: #151b26;
            border: 1px solid #2a3548;
            border-radius: 12px;
            padding: 0.75rem 0.85rem;
            min-height: 5.2rem;
            margin-bottom: 0.55rem;
        }
        .metric-label { color: #8b97ab; font-size: 0.78rem; }
        .metric-value { font-size: 1.45rem; font-weight: 700; margin-top: 0.25rem; }
        .tree-row { color: #c5d0e0; font-size: 0.86rem; padding: 0.12rem 0; }
        .tree-row:hover { background: #1a2230; border-radius: 6px; }
        .eval-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
        .eval-table th {
            text-align: left;
            color: #8b97ab;
            font-weight: 600;
            background: #121822;
            padding: 0.45rem 0.5rem;
            border-bottom: 1px solid #2a3548;
        }
        .eval-table td {
            padding: 0.42rem 0.5rem;
            border-bottom: 1px solid #243044;
            vertical-align: top;
            color: #d5deea;
        }
        .status-correct { color: #34d399; }
        .status-partial { color: #fbbf24; }
        .status-incorrect { color: #f87171; }
        .status-unknown { color: #8b97ab; }
        .eval-scroll { overflow-x: auto; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="AI Code Assistant", layout="wide")
    _apply_theme()
    settings = Settings()
    _finish_sign_in(settings)
    user_id = read_user(settings, st.query_params.get("session", ""))
    trace_id = st.query_params.get("trace", "")
    if user_id is None:
        _signed_out(settings)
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


def reindex_label(status: str, *, outdated: bool) -> str | None:
    """The button that indexes a source again, or None when none is offered.

    A failed source is retried. A ready source indexed with another embedding
    model is reindexed, because its vectors cannot be searched.
    """
    if status == "failed":
        return "Retry indexing"
    if status == "ready" and outdated:
        return "Reindex"
    return None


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


def _signed_out(settings: Settings) -> None:
    st.markdown("<div class='brand-title'>Code Assistant</div>", unsafe_allow_html=True)
    st.caption("Chat with any repository")
    st.info("Sign in with GitHub to add a repository and ask questions about it.")
    oauth = GitHubOAuth(settings)
    state = sign_state(settings)
    st.link_button(
        "Sign in with GitHub",
        oauth.authorize_url(state, redirect_uri(settings)),
        type="primary",
    )


def upload_limit_label(nbytes: int) -> str:
    """Short form of the upload rule. 1 GB stays 1 GB, not 200 MB."""
    gigabyte = 1024 * 1024 * 1024
    megabyte = 1024 * 1024
    if nbytes >= gigabyte and nbytes % gigabyte == 0:
        return f"{nbytes // gigabyte} GB"
    if nbytes >= megabyte:
        return f"{nbytes // megabyte} MB"
    return f"{nbytes} B"


def compact_count(value: int) -> str:
    """Short form of a GitHub count. 12500 becomes 12.5k."""
    if value >= 1_000_000:
        text = f"{value / 1_000_000:.1f}M"
        return text.replace(".0M", "M")
    if value >= 1_000:
        text = f"{value / 1_000:.1f}k"
        return text.replace(".0k", "k")
    return str(value)


def github_page(origin: str) -> str | None:
    """Public page for an owner/repo origin. Uploads have no GitHub page."""
    owner, _, repo = origin.partition("/")
    if (
        not owner
        or not repo
        or "/" in repo
        or owner in {".", ".."}
        or repo in {".", ".."}
    ):
        return None
    return f"https://github.com/{owner}/{repo}"


def github_file_url(origin: str, commit_sha: str | None, path: str) -> str | None:
    """Blob URL for one indexed file. HEAD is used when the commit is not stored yet."""
    page = github_page(origin)
    if page is None or not path:
        return None
    ref = commit_sha or "HEAD"
    return f"{page}/blob/{ref}/{quote(path, safe='/')}"


def filter_paths(paths: list[str], query: str) -> list[str]:
    """Keep indexed paths whose text contains the search box."""
    needle = query.strip().casefold()
    if not needle:
        return paths
    return [path for path in paths if needle in path.casefold()]


def eval_status(
    expected_answerable: bool,
    retrieval_hit: bool | None,
    abstention_correct: bool | None,
    citation_support: float | None = None,
) -> str:
    """Word for one stored evaluation row. Partial is a support score between 0 and 1."""
    if expected_answerable:
        if citation_support is not None and 0 < float(citation_support) < 1:
            return "Partial"
        if retrieval_hit is True:
            return "Correct"
        if retrieval_hit is False:
            return "Incorrect"
        return "—"
    if abstention_correct is True:
        return "Correct"
    if abstention_correct is False:
        return "Incorrect"
    return "—"


def evaluation_table(rows: list[dict]) -> str:
    """HTML table of stored evaluation rows. Scores come from those rows."""
    body = []
    for row in rows:
        status = str(row["status"])
        kind = {
            "Correct": "correct",
            "Partial": "partial",
            "Incorrect": "incorrect",
        }.get(status, "unknown")
        score = row.get("score")
        shown = "—" if score is None else f"{float(score):.2f}"
        notes = str(row.get("notes") or "")
        latency = row.get("latency_ms")
        extra = html.escape(notes) if notes else "No judge notes."
        if latency is not None:
            extra += f"<div>{int(latency)} ms</div>"
        body.append(
            "<tr>"
            f"<td>{int(row['n'])}</td>"
            f"<td>{html.escape(str(row['question']))}</td>"
            f"<td>{html.escape(str(row['category']))}</td>"
            f"<td class='status-{kind}'>{html.escape(status)}</td>"
            f"<td>{shown}</td>"
            f"<td><details><summary>View</summary>{extra}</details></td>"
            "</tr>"
        )
    if not body:
        return "<p class='repo-meta'>No questions in this run.</p>"
    return (
        "<div class='eval-scroll'><table class='eval-table'><thead><tr>"
        "<th>#</th><th>Question</th><th>Category</th><th>Status</th>"
        "<th>Score</th><th>Details</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


_GITHUB_MARK = (
    "<svg class='gh-mark' viewBox='0 0 16 16' aria-hidden='true'>"
    "<path fill='#e7edf6' d='M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38"
    " 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52"
    "-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2"
    "-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82"
    ".64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08"
    " 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01"
    " 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z'></path></svg>"
)


def tree_html(lines: list[str], links: dict[str, str] | None = None) -> str:
    """Folder rows from the indented source list. Files can be GitHub links."""
    rows = []
    stack: list[str] = []
    for line in lines:
        indent = (len(line) - len(line.lstrip(" "))) // 2
        raw = line.strip()
        stack = stack[:indent]
        stack.append(raw.rstrip("/"))
        full = "/".join(stack)
        pad = 4 + indent * 14
        label = html.escape(raw)
        url = None if links is None or raw.endswith("/") else links.get(full)
        if url:
            label = (
                f"<a class='tree-link' href='{html.escape(url, quote=True)}' "
                f"target='_blank' rel='noopener noreferrer'>{html.escape(raw)}</a>"
            )
        rows.append(f"<div class='tree-row' style='padding-left:{pad}px'>{label}</div>")
    return "".join(rows)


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
        paths: list[str] = []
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
                            visible_answer(
                                query.status, query.answer, query.error_code
                            ),
                            origin=shown.origin,
                            commit_sha=shown.commit_sha,
                            spans=spans.get(query.id, {}),
                        )
                        + (
                            "\n\n:gray[_Agentic mode_]"
                            if query.answer_mode == "agentic"
                            else ""
                        ),
                    )
                    for query in queries
                ]
                paths = [row.path for row in list_files(db, owner, shown.id)]
                origin = shown.origin
                status = shown.status
                stage = _stage(db, owner, shown.id)
                error = shown.error_message or shown.error_code
            else:
                origin = status = stage = error = None
        else:
            origin = status = stage = error = None
    _sidebar(settings, owner, sources, chosen)
    view = st.session_state.get("view", "chat")
    if view == "repositories":
        _repositories_page(settings, owner, sources)
        return
    if view == "settings":
        st.markdown("<div class='page-title'>Settings</div>", unsafe_allow_html=True)
        st.caption("Nothing to change here yet.")
        return
    if shown is None:
        st.markdown("<div class='page-title'>Chat</div>", unsafe_allow_html=True)
        st.write("Choose a chat on the left, or start a new one.")
        return
    _repo_header(settings, owner, shown, origin, status, stage, error)
    if status in ("pending", "indexing"):
        _watch(settings, owner, shown.id, status)
    if view == "evaluation":
        _evaluation(settings, owner, shown.id)
        return
    _chat_page(
        settings,
        owner,
        shown.id,
        turns,
        paths,
        status,
        origin,
        shown.commit_sha,
    )


def _repo_header(
    settings: Settings,
    owner: uuid.UUID,
    shown,
    origin: str,
    status: str,
    stage: str | None,
    error: str | None,
) -> None:
    meta = _github_meta(origin) if shown.source_kind == "github" else None
    page = github_page(origin) if shown.source_kind == "github" else None
    info, actions = st.columns([3, 2], vertical_alignment="center")
    with info:
        mark = _GITHUB_MARK if shown.source_kind == "github" else ""
        description = ""
        if meta and meta.get("description"):
            description = (
                f"<div class='repo-desc'>{html.escape(str(meta['description']))}</div>"
            )
        st.markdown(
            "<div class='repo-title-row'>"
            f"{mark}<div><div class='repo-name'>{html.escape(origin)}</div>"
            f"{description}</div></div>",
            unsafe_allow_html=True,
        )
        bits = []
        if meta:
            if meta.get("stars") is not None:
                bits.append(f"★ {compact_count(int(meta['stars']))}")
            if meta.get("forks") is not None:
                bits.append(f"{compact_count(int(meta['forks']))} forks")
            if meta.get("language"):
                bits.append(str(meta["language"]))
            if meta.get("private") is True:
                bits.append("Private")
            elif meta.get("private") is False:
                bits.append("Public")
        if shown.source_kind == "github" and shown.commit_sha:
            bits.append(f"commit {shown.commit_sha[:12]}")
        bits.append(status)
        if stage:
            bits.append(stage)
        st.markdown(
            f"<div class='repo-meta'>{html.escape(' · '.join(bits))}</div>",
            unsafe_allow_html=True,
        )
    with actions:
        st.markdown("<span class='repo-actions'></span>", unsafe_allow_html=True)
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            if page:
                st.link_button("View on GitHub", page)
            if can_delete(status) and st.button("Delete", key="delete-source"):
                _delete(settings, owner, shown.id)
            outdated = index_outdated(shown, settings)
            label = reindex_label(status, outdated=bool(outdated))
            if label and st.button(label, key="retry-source"):
                _retry(settings, owner, shown.id)
    if error and status == "failed":
        st.error(error)
    elif status == "ready" and outdated:
        st.warning(outdated)


def _github_meta(origin: str) -> dict | None:
    """Stars, forks, and language from GitHub. Missing data stays blank."""
    if github_page(origin) is None:
        return None
    cache = st.session_state.setdefault("github_meta", {})
    if origin in cache:
        return cache[origin]
    owner, repo = origin.split("/", 1)
    try:
        response = httpx.get(
            f"https://api.github.com/repos/{owner}/{repo}",
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "pr1-site",
            },
            timeout=4.0,
        )
    except httpx.HTTPError:
        cache[origin] = None
        return None
    if response.status_code != 200:
        cache[origin] = None
        return None
    payload = response.json()
    card = {
        "description": payload.get("description") or "",
        "stars": payload.get("stargazers_count"),
        "forks": payload.get("forks_count"),
        "language": payload.get("language") or "",
        "private": payload.get("private"),
    }
    cache[origin] = card
    return card


def _chat_page(
    settings,
    owner,
    source_id,
    turns,
    paths,
    status: str,
    origin: str,
    commit_sha: str | None,
) -> None:
    chat, sources_panel = st.columns([3, 1], gap="medium")
    with chat:
        with st.container(key="chat-history"):
            st.markdown("<span class='history-anchor'></span>", unsafe_allow_html=True)
            if not turns:
                st.caption("Ask a question about this repository.")
            for query_id, question, answer in turns:
                _user_message(question)
                _assistant_message(
                    settings, owner, source_id, question, answer, query_id, status
                )
        if status == "ready":
            _composer(settings, owner, source_id)
    with sources_panel:
        st.markdown("<span class='sources-anchor'></span>", unsafe_allow_html=True)
        st.markdown("**Sources**")
        query = st.text_input(
            "Search files",
            placeholder="Search files...",
            label_visibility="collapsed",
            key="source-filter",
        )
        shown = filter_paths(paths, query)
        links = {
            path: url
            for path in shown
            if (url := github_file_url(origin, commit_sha, path))
        }
        lines = source_tree_lines(shown)
        if lines:
            st.markdown(tree_html(lines, links), unsafe_allow_html=True)
        else:
            st.caption("No indexed files yet.")


def _user_message(question: str) -> None:
    text = html.escape(question).replace("\n", "<br>")
    st.markdown(
        f"<div class='user-row'><div class='user-bubble'>{text}</div></div>",
        unsafe_allow_html=True,
    )


def _assistant_message(
    settings, owner, source_id, question: str, answer: str, query_id, status: str
) -> None:
    with st.container(key=f"answer-{query_id}"):
        body, edge = st.columns([0.95, 0.05], vertical_alignment="top")
        with body:
            st.markdown(answer)
            if st.button("Show trace", key=f"trace-{query_id}"):
                st.query_params["trace"] = str(query_id)
                st.rerun()
        with edge:
            if status == "ready" and st.button(
                "↻", key=f"again-{query_id}", help="Again"
            ):
                _ask(settings, owner, source_id, question)


def _composer(settings: Settings, owner: uuid.UUID, source_id: uuid.UUID) -> None:
    st.markdown("<span class='composer-anchor'></span>", unsafe_allow_html=True)
    st.toggle(
        "Agentic mode",
        key=AGENTIC_KEY,
        value=settings.answer_mode == "agentic",
        help=(
            "Off: one hybrid search, then the answer. "
            "On: a LangGraph agent calls permitted read-only tools "
            "(search, symbol lookup, line ranges), keeps only relevant snippets "
            "and then answers. Slower and uses more tokens."
        ),
    )
    with st.form("chat-composer", clear_on_submit=True, border=False):
        attach, field, send_col = st.columns(
            [0.08, 0.84, 0.08], vertical_alignment="center", gap="small"
        )
        with attach:
            upload = st.file_uploader(
                "Attach a file",
                type=["md", "markdown", "rst", "txt", "zip"],
                label_visibility="collapsed",
                key="chat-attach",
            )
        with field:
            question = st.text_area(
                "Message",
                placeholder="Ask a question about this repository",
                label_visibility="collapsed",
                height=84,
            )
        with send_col:
            send = st.form_submit_button("Send", type="primary")
        st.markdown(
            "<div class='attach-hint'>Upload a file up to "
            f"{html.escape(upload_limit_label(settings.upload_max_bytes))}.</div>",
            unsafe_allow_html=True,
        )
    if not send:
        return
    asked = bool(question and question.strip())
    if upload is not None:
        stored = _add_upload(
            settings,
            owner,
            upload.name,
            upload.getvalue(),
            select=not asked,
            rerun=False,
        )
        if not stored:
            return
    if asked:
        _ask(settings, owner, source_id, question)
    elif upload is not None:
        st.rerun()


def _repositories_page(settings: Settings, owner: uuid.UUID, sources: list) -> None:
    st.markdown("<div class='page-title'>Repositories</div>", unsafe_allow_html=True)
    st.caption("Add a GitHub repository or a documentation file.")
    url = st.text_input(
        "GitHub repository", placeholder="https://github.com/owner/repo"
    )
    if st.button("Add repository", type="primary"):
        _add_github(settings, owner, url)
    upload = st.file_uploader(
        "Documents", type=["md", "markdown", "rst", "txt", "zip"], key="repo-upload"
    )
    if upload is not None and st.button("Upload documents"):
        _add_upload(settings, owner, upload.name, upload.getvalue())
    if not sources:
        st.caption("No repositories yet.")
        return
    for source in sources:
        label = f"{source.origin} · {source.status}"
        if st.button(label, key=f"repo-page-{source.id}"):
            st.session_state["source_id"] = str(source.id)
            st.session_state["view"] = "chat"
            st.rerun()


def _evaluation(settings: Settings, owner: uuid.UUID, source_id: uuid.UUID) -> None:
    """The same evaluation, drawn as cards and a table for the selected repository."""
    title, action = st.columns([3, 1], vertical_alignment="center")
    with title:
        st.markdown("<div class='page-title'>Evaluation</div>", unsafe_allow_html=True)
        st.caption("Release gate on 80 labelled Sherlock questions.")
    golden = load_golden().only("sherlock")
    scope = benchmark_scope(owner, source_id, golden)
    with _session(settings) as db:
        source = get_source(db, owner, source_id)
        reason = eval_block_reason(db, source, golden.sources[0])
        passed, summary, rows = _latest_eval_rows(db, scope, golden)
    if reason == "dataset_mismatch":
        st.info("There is no labelled question set for this repository version.")
        return
    with action:
        run = reason is None and st.button(
            "Run evaluation", type="primary", key=f"eval-run-{source_id}"
        )
    if reason == "not_embedded":
        st.info("Embeddings are not stored yet. Evaluation starts after indexing.")
        return
    if reason is not None:
        st.info("Evaluation starts once this repository is indexed.")
        return
    if run:
        factory = _factory(settings.database_url)
        try:
            result = run_eval(
                factory,
                settings,
                Embedder(settings),
                LLM(settings),
                repository_id=source_id,
                owner_id=owner,
                golden=golden,
            )
        except EvalFailure as error:
            st.error(error.code)
            return
        with _session(settings) as db:
            passed, summary, rows = _latest_eval_rows(
                db, scope, golden, result["run_id"]
            )
    _metric_row(passed, summary)
    categories = sorted({str(row["category"]) for row in rows if row["category"]})
    picked = st.selectbox("Category", ["All categories", *categories])
    visible = (
        rows
        if picked == "All categories"
        else [row for row in rows if row["category"] == picked]
    )
    st.markdown(evaluation_table(visible), unsafe_allow_html=True)


def _metric_row(passed: bool | None, summary: dict | None) -> None:
    if not summary:
        st.caption("No evaluation yet. Press Run evaluation to ask the labelled set.")
        return
    if passed is True:
        st.markdown("**Release gate passed**")
    elif passed is False:
        st.markdown("**Release gate failed**")
    overall = summary.get("overall") or {}
    names = [name for name in METRIC_BANDS if overall.get(name) is not None]
    for start in range(0, len(names), 4):
        group = names[start : start + 4]
        columns = st.columns(4)
        for column, name in zip(columns, group):
            value = float(overall[name])
            band = metric_band(name, value)
            color = {
                "green": "#34d399",
                "yellow": "#fbbf24",
                "red": "#f87171",
            }.get(band, "#9aa6b8")
            label = html.escape(METRIC_LABELS.get(name, name))
            shown = html.escape(format_metric(name, value))
            column.markdown(
                "<div class='metric-card'>"
                f"<div class='metric-label'>{label}</div>"
                f"<div class='metric-value' style='color:{color}'>{shown}</div>"
                "</div>",
                unsafe_allow_html=True,
            )
    failures = summary.get("gate_failures") or []
    if failures:
        st.caption("Failed checks: " + ", ".join(str(item) for item in failures))


def _latest_eval_rows(
    db, scope, golden, run_id=None
) -> tuple[bool | None, dict | None, list[dict]]:
    statement = select(EvalRun).where(
        EvalRun.config.contains({"benchmark": scope}),
        EvalRun.eval_set_version == golden.version,
        EvalRun.finished_at.is_not(None),
        EvalRun.summary.is_not(None),
    )
    if run_id is not None:
        statement = statement.where(EvalRun.id == run_id)
    run = db.scalar(
        statement.order_by(EvalRun.finished_at.desc(), EvalRun.id.desc()).limit(1)
    )
    if run is None or not run.summary:
        return None, None, []
    stored = list(db.scalars(select(Evaluation).where(Evaluation.run_id == run.id)))
    query_ids = [row.query_id for row in stored]
    questions = {}
    if query_ids:
        for query in db.scalars(select(Query).where(Query.id.in_(query_ids))):
            questions[query.id] = query.question
    categories = {case.id: case.category for case in golden.cases}
    rows = []
    for index, row in enumerate(sorted(stored, key=lambda item: item.case_id), start=1):
        rows.append(
            {
                "n": index,
                "question": questions.get(row.query_id, row.case_id),
                "category": categories.get(row.case_id, ""),
                "status": eval_status(
                    row.expected_answerable,
                    row.retrieval_hit,
                    row.abstention_correct,
                    row.citation_support,
                ),
                "score": row.citation_support,
                "notes": row.judge_notes or "",
                "latency_ms": row.latency_ms,
            }
        )
    return run.passed, dict(run.summary), rows


def _sidebar(
    settings: Settings, owner: uuid.UUID, sources: list, chosen: uuid.UUID | None
) -> None:
    view = st.session_state.get("view", "chat")
    items = (
        ("chat", "Chat"),
        ("repositories", "Repositories"),
        ("evaluation", "Evaluation"),
        ("settings", "Settings"),
    )
    with st.sidebar:
        st.markdown(
            "<div class='brand-title'>Code Assistant</div>"
            "<div class='brand-sub'>Chat with any repository</div>",
            unsafe_allow_html=True,
        )
        for key, label in items:
            if st.button(
                label,
                key=f"nav-{key}",
                type="primary" if view == key else "secondary",
                width="stretch",
            ):
                st.session_state["view"] = key
                st.rerun()
        st.markdown("<div class='nav-label'>Recent chats</div>", unsafe_allow_html=True)
        if not sources:
            st.caption("No chats yet.")
        for source in sources:
            if st.button(
                source.origin,
                key=f"repo-{source.id}",
                type="primary" if source.id == chosen else "secondary",
                width="stretch",
            ):
                st.session_state["source_id"] = str(source.id)
                st.session_state["view"] = "chat"
                st.rerun()
        if st.button("＋ New chat", key="new-chat", width="stretch"):
            st.session_state["view"] = "repositories"
            st.rerun()
        st.markdown("<span class='account-anchor'></span>", unsafe_allow_html=True)
        name = _account_name(settings, str(owner))
        if name:
            st.markdown(
                f"<div class='account-name'>{html.escape(name)}</div>",
                unsafe_allow_html=True,
            )
        if st.button("Sign out", key="sign-out", width="stretch"):
            st.query_params.clear()
            st.session_state.clear()
            st.rerun()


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
        steps = (
            list(query.agent_steps or []) if query.answer_mode == "agentic" else None
        )
    _show_trace(view, origin, commit_sha, steps)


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


def _show_trace(
    view: TraceView,
    origin: str | None,
    commit_sha: str | None,
    steps: list[dict] | None = None,
) -> None:
    for line in request_lines(view.request):
        st.write(line)
    if steps is not None:
        st.write("Mode: agentic")
        st.subheader("Agent steps")
        st.caption(
            "Tool calls, policy decisions and guardrails, in order. "
            "A denied call did not run."
        )
        if steps:
            st.dataframe(agent_step_rows(steps), hide_index=True)
        else:
            st.caption("None.")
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
            visible_answer(
                view.request.status, view.request.answer, view.request.error_code
            ),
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


def agent_step_rows(steps: list[dict]) -> list[dict[str, str]]:
    """One readable row per step of the agent graph."""
    rows = []
    for number, entry in enumerate(steps, start=1):
        node = str(entry.get("node", ""))
        details = {
            key: value for key, value in entry.items() if key not in ("node", "result")
        }
        rows.append(
            {
                "#": str(number),
                "step": node,
                "result": str(entry.get("result", entry.get("decision", ""))),
                "details": ", ".join(f"{k}={v}" for k, v in details.items()),
            }
        )
    return rows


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


def _ask(
    settings: Settings, owner: uuid.UUID, source_id: uuid.UUID, question: str
) -> None:
    question = question.strip()
    if not question:
        return
    if len(question) > settings.question_max_characters:
        st.error("Question is longer than 2,000 characters.")
        return
    _user_message(question)
    column, _ = st.columns([0.86, 0.14])
    with column:
        st.markdown("<span class='assistant-anchor'></span>", unsafe_allow_html=True)
        box = st.empty()
        with _session(settings) as db:
            since = datetime.now(UTC) - timedelta(minutes=1)
            if _recent_questions(db, owner, since) >= settings.questions_per_minute:
                box.error("Too many questions. Try again in a minute.")
                return
            source = get_source(db, owner, source_id)
            if source is None or source.status != "ready":
                box.error("This repository is not ready yet.")
                return
            stream = answer_question(
                db,
                source,
                question,
                settings=chosen_mode(settings, st.session_state.get(AGENTIC_KEY)),
                embedder=Embedder(settings),
                llm=LLM(settings),
            )
            draft = ""
            for event in stream:
                if isinstance(event, TokenEvent):
                    draft += event.text
                    prefix = draft.lstrip()
                    hidden = "INSUFFICIENT_EVIDENCE".startswith(
                        prefix
                    ) or prefix.startswith("INSUFFICIENT_EVIDENCE")
                    try:
                        box.text(
                            "Generating answer…" + ("" if hidden else "\n" + draft)
                        )
                    except BaseException:
                        # Streamlit can interrupt rendering on a rerun or disconnect.
                        # Closing the generator records client_closed before rollback.
                        stream.close()
                        db.commit()
                        raise
                elif isinstance(event, ErrorEvent):
                    box.error(visible_answer("failed", None, event.code))
                elif isinstance(event, FinalEvent):
                    spans = _span_lines(db, [event.query_id]).get(event.query_id, {})
                    box.markdown(
                        link_source_markers(
                            visible_answer(event.status, event.answer),
                            origin=source.origin,
                            commit_sha=source.commit_sha,
                            spans=spans,
                        )
                    )
    st.rerun()


def _add_github(settings: Settings, owner: uuid.UUID, url: str) -> None:
    try:
        ref = parse_github_url(url.strip())
    except ScanError as error:
        st.error(error.message)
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
        st.session_state["view"] = "chat"
    st.rerun()


def _add_upload(
    settings: Settings,
    owner: uuid.UUID,
    name: str,
    data: bytes,
    *,
    select: bool = True,
    rerun: bool = True,
) -> bool:
    extension = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if extension not in UPLOAD_EXTENSIONS:
        st.error("Upload must be one of: .md, .markdown, .rst, .txt, .zip.")
        return False
    if len(data) > settings.upload_max_bytes:
        st.error("Upload is too large.")
        return False
    if not data:
        st.error("Upload is empty.")
        return False
    with _session(settings) as db:
        if _busy_or_full(settings, db, owner):
            return False
        source = create_source(db, owner, source_kind="documentation", origin=name)
        create_upload(db, owner, source.id, name, data)
        create_job(db, owner, source.id, attempt=1)
        if select:
            st.session_state["source_id"] = str(source.id)
            st.session_state["view"] = "chat"
    if rerun:
        st.rerun()
    return True


def _delete(settings: Settings, owner: uuid.UUID, source_id: uuid.UUID) -> None:
    with _session(settings) as db:
        delete_source(db, owner, source_id)
    st.session_state.pop("source_id", None)
    st.rerun()


def _retry(settings: Settings, owner: uuid.UUID, source_id: uuid.UUID) -> None:
    with _session(settings) as db:
        source = get_source(db, owner, source_id)
        outdated = source is not None and bool(index_outdated(source, settings))
        if source is None or reindex_label(source.status, outdated=outdated) is None:
            st.error("Only a failed or outdated source can be indexed again.")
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
        st.error("Wait until the current source finishes indexing.")
        return True
    start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    created_today = sum(
        1 for source in list_sources(db, owner) if source.created_at >= start
    )
    if created_today >= settings.sources_per_day:
        st.error("You can add 10 sources per day.")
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
