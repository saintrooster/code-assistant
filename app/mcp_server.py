"""MCP server: the indexed repositories as tools for a coding agent.

Claude Code, Cursor or any MCP client can search the same index the site
uses, with the same hybrid retrieval, and get answers that cite line ranges.

    python -m app.mcp_server                      # stdio, for a local client
    claude mcp add codebase -- python -m app.mcp_server

Tools:

- ``list_repositories``: what is indexed, at which commit;
- ``search_code``: hybrid vector + full-text search, the spans the answer
  model would see;
- ``find_symbol``: definitions with exactly this name;
- ``read_lines``: indexed text of one file and line range;
- ``ask``: the full answer path, a cited answer checked claim by claim.

Every tool is read-only except ``ask``, which stores its query with
``origin = 'mcp'`` so it can be traced but never joins the site's chat
history. Repositories are those of ``MCP_USER_ID``; paths must be indexed
files of that repository, and line ranges obey ``AGENT_READ_MAX_LINES``,
exactly like the agent's own tools (app/agent_tools.py).
"""

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ValidationError
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent_tools import FindSymbolArgs, ReadLinesArgs, SearchCodeArgs, ToolCall
from app.agent_tools import ToolPolicy as _Policy
from app.ask import (
    ErrorEvent,
    FinalEvent,
    RetrievalResult,
    RetrievedSpan,
    answer_question,
    github_permalink,
    index_outdated,
    retrieve,
)
from app.db import CodeChunk, File, Repository, User
from app.providers import LLM, Embedder, EmbeddingError, LLMError
from app.settings import Settings

INSTRUCTIONS = """\
Search and question indexed source repositories. Start with
list_repositories. Use search_code for open questions, find_symbol when you
know a function or class name, and read_lines to see more of a file. Every
result carries a path and line range; cite them. ask returns a complete
answer whose claims were checked against the cited lines; it costs model
calls, so prefer the search tools when you can read code yourself."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


class RepositoryInfo(BaseModel):
    id: uuid.UUID
    name: str
    kind: str
    commit: str | None
    files: int | None
    chunks: int | None


class Snippet(BaseModel):
    path: str
    start_line: int
    end_line: int
    symbol: str | None = None
    section: str | None = None
    permalink: str | None = None
    text: str
    truncated: bool = False


class SearchResult(BaseModel):
    repository: str
    snippets: list[Snippet]


class Source(BaseModel):
    ordinal: int
    path: str | None
    start_line: int | None
    end_line: int | None
    permalink: str | None


class Answer(BaseModel):
    repository: str
    status: Literal["answered", "insufficient"]
    answer: str
    sources: list[Source]
    query_id: uuid.UUID


SessionFactory = Callable[[], Session]


def build_server(
    settings: Settings | None = None,
    session_factory: SessionFactory | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
) -> MCPServer:
    """The server with its tools bound to one database and one user."""
    settings = settings or Settings()
    if session_factory is None:
        session_factory = sessionmaker(bind=create_engine(settings.database_url))
    embedder = embedder or Embedder(settings)
    llm = llm or LLM(settings)

    @contextmanager
    def unit() -> Iterator[Session]:
        session = session_factory()
        try:
            yield session
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    server = MCPServer(name="codebase", instructions=INSTRUCTIONS)

    @server.tool(annotations=READ_ONLY)
    def list_repositories() -> list[RepositoryInfo]:
        """Indexed repositories that are ready to search, newest first."""
        with unit() as session:
            return [
                RepositoryInfo(
                    id=row.id,
                    name=row.origin,
                    kind=row.source_kind,
                    commit=row.commit_sha,
                    files=row.file_count,
                    chunks=row.chunk_count,
                )
                for row in _ready(session, _owner(session, settings))
            ]

    @server.tool(annotations=READ_ONLY)
    def search_code(
        query: str, repository: str | None = None, limit: int = 12
    ) -> SearchResult:
        """Hybrid semantic and full-text search over code and documentation.

        Returns the spans the answer model would be shown for this query, best
        first. `repository` is a name like "owner/repo" or an id from
        list_repositories; it may be left out when only one is indexed.
        """
        args = _valid(SearchCodeArgs, query=query)
        limit = max(1, min(limit, settings.retrieval_max_spans))
        with unit() as session:
            source = _resolve(session, settings, repository)
            outdated = index_outdated(source, settings)
            if outdated:
                raise ToolError(outdated)
            savepoint = session.begin_nested()
            try:
                found = retrieve(
                    session, source, args.query, settings=settings, embedder=embedder
                )
            except EmbeddingError as error:
                raise ToolError(f"embedding failed: {error.code}") from error
            finally:
                # retrieve() stores a query and its trace; a search is not a question.
                savepoint.rollback()
            snippets = [
                _snippet(
                    source,
                    span.path,
                    span.start_line,
                    span.end_line,
                    span.symbol_name,
                    span.section_title,
                    span.text,
                    settings,
                )
                for span in _by_relevance(found)[:limit]
            ]
            return SearchResult(repository=source.origin, snippets=snippets)

    @server.tool(annotations=READ_ONLY)
    def find_symbol(name: str, repository: str | None = None) -> SearchResult:
        """Definitions of a function, class or method with exactly this name."""
        args = _valid(FindSymbolArgs, name=name)
        with unit() as session:
            source = _resolve(session, settings, repository)
            rows = session.scalars(
                select(CodeChunk)
                .where(
                    CodeChunk.repository_id == source.id,
                    CodeChunk.symbol_name == args.name,
                )
                .order_by(CodeChunk.path, CodeChunk.start_line)
                .limit(settings.retrieval_max_spans)
            )
            return SearchResult(
                repository=source.origin,
                snippets=[_chunk_snippet(source, row, settings) for row in rows],
            )

    @server.tool(annotations=READ_ONLY)
    def read_lines(
        path: str, start_line: int, end_line: int, repository: str | None = None
    ) -> SearchResult:
        """Indexed text of one file that covers these lines.

        `path` is relative to the repository root, as returned by the other
        tools. A range may span at most AGENT_READ_MAX_LINES lines.
        """
        with unit() as session:
            source = _resolve(session, settings, repository)
            paths = frozenset(
                session.scalars(
                    select(File.path).where(File.repository_id == source.id)
                )
            )
            policy = _Policy(
                allowed=("read_lines",),
                max_calls=1,
                read_max_lines=settings.agent_read_max_lines,
                paths=paths,
            )
            call = ToolCall(
                tool="read_lines",
                args={"path": path, "start_line": start_line, "end_line": end_line},
            )
            checked, denied = policy.check(call, [])
            if denied is not None:
                raise ToolError(f"read_lines denied: {denied}")
            assert isinstance(checked, ReadLinesArgs)
            rows = session.scalars(
                select(CodeChunk)
                .where(
                    CodeChunk.repository_id == source.id,
                    CodeChunk.path == checked.path,
                    CodeChunk.start_line <= checked.end_line,
                    CodeChunk.end_line >= checked.start_line,
                )
                .order_by(CodeChunk.start_line, CodeChunk.ordinal)
                .limit(settings.retrieval_max_spans)
            )
            return SearchResult(
                repository=source.origin,
                snippets=[_chunk_snippet(source, row, settings) for row in rows],
            )

    @server.tool()
    def ask(question: str, repository: str | None = None) -> Answer:
        """Answer a question about the repository with cited line ranges.

        Runs the full answer path: hybrid search, the answer model, and a check
        of every cited claim against its lines. Says so when the indexed code
        does not contain the answer. Costs one or two model calls.
        """
        question = question.strip()
        if not question or len(question) > settings.question_max_characters:
            raise ToolError(
                f"question must be 1-{settings.question_max_characters} characters"
            )
        with unit() as session:
            source = _resolve(session, settings, repository)
            final: FinalEvent | None = None
            try:
                for event in answer_question(
                    session,
                    source,
                    question,
                    settings=settings,
                    embedder=embedder,
                    llm=llm,
                    origin="mcp",
                ):
                    if isinstance(event, ErrorEvent):
                        raise ToolError(f"{event.code}: {event.message}")
                    if isinstance(event, FinalEvent):
                        final = event
            except (EmbeddingError, LLMError) as error:
                raise ToolError(f"provider error: {error.code}") from error
            if final is None:
                raise ToolError("the answer path ended without an answer")
            return Answer(
                repository=source.origin,
                status=final.status,
                answer=final.answer,
                sources=[
                    Source(
                        ordinal=item.ordinal,
                        path=item.path,
                        start_line=item.start_line,
                        end_line=item.end_line,
                        permalink=item.permalink,
                    )
                    for item in final.sources
                ],
                query_id=final.query_id,
            )

    return server


def _valid(model: type[BaseModel], **values) -> BaseModel:
    try:
        return model.model_validate(values)
    except ValidationError as error:
        problem = error.errors()[0]
        raise ToolError(f"invalid {problem['loc'][0]}: {problem['msg']}") from error


def _by_relevance(found: RetrievalResult) -> list[RetrievedSpan]:
    """The sent spans by fused rank. The prompt order puts README context first;
    an agent reading search results wants the best match first."""
    rank = {row.chunk_id: row.fused_rank for row in found.traces}
    ordered = sorted(
        enumerate(found.spans),
        key=lambda item: (rank.get(item[1].chunk_id, len(rank) + 1), item[0]),
    )
    return [span for _, span in ordered]


def _owner(session: Session, settings: Settings) -> uuid.UUID:
    if settings.mcp_user_id is not None:
        return settings.mcp_user_id
    users = list(session.scalars(select(User.id).limit(2)))
    if len(users) != 1:
        raise ToolError("set MCP_USER_ID: the database has more than one user")
    return users[0]


def _ready(session: Session, owner: uuid.UUID) -> list[Repository]:
    return list(
        session.scalars(
            select(Repository)
            .where(Repository.owner_id == owner, Repository.status == "ready")
            .order_by(
                func.coalesce(Repository.ready_at, Repository.created_at).desc(),
                Repository.id,
            )
        )
    )


def _resolve(session: Session, settings: Settings, name: str | None) -> Repository:
    """A ready repository of this user, by id or name. Same name: the newest."""
    ready = _ready(session, _owner(session, settings))
    if not ready:
        raise ToolError("no repository is indexed yet")
    if name is None or not name.strip():
        if len({row.origin for row in ready}) > 1:
            names = ", ".join(sorted({row.origin for row in ready}))
            raise ToolError(f"several repositories are indexed, name one: {names}")
        return ready[0]
    wanted = name.strip().removeprefix("https://github.com/").rstrip("/")
    for row in ready:
        if str(row.id) == wanted or row.origin.lower() == wanted.lower():
            return row
    raise ToolError(f"no ready repository named {name!r}; call list_repositories")


def _chunk_snippet(source: Repository, row: CodeChunk, settings: Settings) -> Snippet:
    return _snippet(
        source,
        row.path,
        row.start_line,
        row.end_line,
        row.symbol_name,
        row.section_title,
        row.text,
        settings,
    )


def _snippet(
    source: Repository,
    path: str,
    start_line: int,
    end_line: int,
    symbol: str | None,
    section: str | None,
    text: str,
    settings: Settings,
) -> Snippet:
    limit = settings.mcp_max_snippet_chars
    permalink = None
    if source.source_kind == "github":
        permalink = github_permalink(
            source.origin, source.commit_sha, path, start_line, end_line
        )
    return Snippet(
        path=path,
        start_line=start_line,
        end_line=end_line,
        symbol=symbol,
        section=section,
        permalink=permalink,
        text=text[:limit],
        truncated=len(text) > limit,
    )


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
