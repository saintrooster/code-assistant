"""The MCP server, called through the SDK's own client against PostgreSQL."""

import asyncio

from mcp import Client
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import Query, User
from app.mcp_server import build_server
from app.providers import FakeEmbedder, FakeLLM
from app.settings import Settings
from tests.test_retrieval import QUESTION_VECTOR, _chunk, _source


def _repo(db, *, email: str = "owner@example.com", origin: str = "acme/app"):
    source = _source(db, email=email)
    source.source_kind = "github"
    source.origin = origin
    source.commit_sha = "abc123"
    source.repo_map = "pkg/app.py — alpha"
    _chunk(
        db,
        source,
        "pkg/app.py",
        "def alpha():\n    return 1\n",
        symbol_name="alpha",
        symbol_kind="function",
        start_line=1,
        end_line=2,
        embedding=list(QUESTION_VECTOR),
    )
    db.flush()
    return source


def _server(db, llm=None, **overrides):
    values = {
        "github_token": None,
        "embedding_api_key": None,
        "verify_claims": False,
        **overrides,
    }
    return build_server(
        Settings(_env_file=None, **values),
        # Commits inside a tool become savepoints of the test's transaction.
        session_factory=lambda: Session(
            bind=db.connection(), join_transaction_mode="create_savepoint"
        ),
        embedder=FakeEmbedder(),
        llm=llm or FakeLLM("unused"),
    )


def _call(server, tool: str, **arguments):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def _owner(source):
    return {"mcp_user_id": source.owner_id}


def test_tools_are_listed_and_search_tools_are_read_only(db) -> None:
    async def run():
        async with Client(_server(db)) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in asyncio.run(run())}
    assert set(tools) == {
        "list_repositories",
        "search_code",
        "find_symbol",
        "read_lines",
        "ask",
    }
    for name in ("list_repositories", "search_code", "find_symbol", "read_lines"):
        assert tools[name].annotations.read_only_hint is True
    assert (
        tools["ask"].annotations is None or not tools["ask"].annotations.read_only_hint
    )


def test_list_repositories(db) -> None:
    source = _repo(db)
    result = _call(_server(db, **_owner(source)), "list_repositories")
    assert not result.is_error
    rows = result.structured_content["result"]
    assert [(row["name"], row["commit"]) for row in rows] == [("acme/app", "abc123")]


def test_search_code_returns_cited_snippets_and_stores_nothing(db) -> None:
    source = _repo(db)
    result = _call(
        _server(db, **_owner(source)), "search_code", query="What does alpha return?"
    )
    assert not result.is_error
    found = result.structured_content
    assert found["repository"] == "acme/app"
    first = found["snippets"][0]
    assert (first["path"], first["start_line"], first["end_line"]) == (
        "pkg/app.py",
        1,
        2,
    )
    assert first["permalink"].endswith("/blob/abc123/pkg/app.py#L1-L2")
    assert db.scalars(select(Query).where(Query.repository_id == source.id)).all() == []


def test_find_symbol_and_read_lines(db) -> None:
    source = _repo(db)
    server = _server(db, **_owner(source))
    found = _call(server, "find_symbol", name="alpha").structured_content
    assert [item["symbol"] for item in found["snippets"]] == ["alpha"]
    read = _call(
        server, "read_lines", path="pkg/app.py", start_line=2, end_line=2
    ).structured_content
    assert read["snippets"][0]["text"].startswith("def alpha")


def test_read_lines_obeys_the_agent_tool_policy(db) -> None:
    source = _repo(db)
    server = _server(db, agent_read_max_lines=10, **_owner(source))
    for path, start, end, reason in (
        ("../etc/passwd", 1, 2, "path_outside_repository"),
        ("C:/secrets.txt", 1, 2, "path_outside_repository"),
        ("pkg/other.py", 1, 2, "path_not_indexed"),
        ("pkg/app.py", 1, 50, "range_too_large"),
    ):
        result = _call(server, "read_lines", path=path, start_line=start, end_line=end)
        assert result.is_error
        assert reason in result.content[0].text


def test_ask_answers_with_sources_and_keeps_out_of_chat_history(db) -> None:
    source = _repo(db)
    server = _server(db, FakeLLM("alpha returns 1 [S1]."), **_owner(source))
    result = _call(server, "ask", question="What does alpha return?")
    assert not result.is_error
    answer = result.structured_content
    assert answer["status"] == "answered"
    assert answer["sources"][0]["path"] == "pkg/app.py"
    stored = db.scalars(select(Query).where(Query.repository_id == source.id)).one()
    assert stored.origin == "mcp"
    assert stored.status == "answered"


def test_repository_must_be_named_when_several_are_indexed(db) -> None:
    first = _repo(db)
    second = _repo(db, email="second@example.com", origin="acme/other")
    second.owner_id = first.owner_id
    db.flush()
    server = _server(db, **_owner(first))
    unnamed = _call(server, "find_symbol", name="alpha")
    assert unnamed.is_error
    assert "acme/app, acme/other" in unnamed.content[0].text
    named = _call(server, "find_symbol", name="alpha", repository="acme/other")
    assert named.structured_content["repository"] == "acme/other"
    by_url = _call(
        server, "find_symbol", name="alpha", repository="https://github.com/acme/app"
    )
    assert by_url.structured_content["repository"] == "acme/app"


def test_the_user_must_be_set_when_the_database_has_several(db) -> None:
    _repo(db)
    db.add(User(email="someone-else@example.com"))
    db.flush()
    result = _call(_server(db), "list_repositories")
    assert result.is_error
    assert "MCP_USER_ID" in result.content[0].text


def test_a_repository_indexed_with_another_model_asks_for_reindexing(db) -> None:
    source = _repo(db)
    source.embedding_model = "an-older-embedding-model"
    db.flush()
    server = _server(db, FakeLLM("alpha returns 1 [S1]."), **_owner(source))
    for tool, arguments in (
        ("search_code", {"query": "What does alpha return?"}),
        ("ask", {"question": "What does alpha return?"}),
    ):
        result = _call(server, tool, **arguments)
        assert result.is_error, tool
        assert "Reindex" in result.content[0].text, tool
