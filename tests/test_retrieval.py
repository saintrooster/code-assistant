"""Retrieval: identifiers, scope, hybrid search, packing, the gate, and the trace."""

import uuid

from app.ask import (
    Target,
    extract_identifiers,
    retrieve,
)
from app.db import (
    CodeChunk,
    File,
    Query,
    QueryContext,
    Repository,
    User,
)
from app.prepare import split_identifiers
from app.providers import FakeEmbedder
from app.settings import Settings, count_tokens

QUESTION_VECTOR = [0.1, 0.2, 0.3, 0.0]
FAR = [1.0, 0.0, 0.0, 0.0]


def test_backticked_text() -> None:
    assert extract_identifiers("Where is `create_agent` used?") == ["create_agent"]


def test_camel_case() -> None:
    assert extract_identifiers("How does StateGraph start?") == ["StateGraph"]


def test_snake_case() -> None:
    assert extract_identifiers("Where is create_agent called?") == ["create_agent"]


def test_dotted_name() -> None:
    assert extract_identifiers("What does os.path.join return?") == ["os.path.join"]


def test_file_token() -> None:
    assert extract_identifiers("Explain docs/guide.md please") == ["docs/guide.md"]


def _settings(**overrides) -> Settings:
    return Settings(
        _env_file=None, github_token=None, embedding_api_key=None, **overrides
    )


def _source(db, email: str = "owner@example.com") -> Repository:
    user = User(email=email)
    db.add(user)
    db.flush()
    source = Repository(
        owner_id=user.id,
        source_kind="documentation",
        origin="notes",
        status="ready",
        embedding_model="fake-embedder",
        embedding_dims=4,
    )
    db.add(source)
    db.flush()
    return source


def _chunk(
    db,
    source: Repository,
    path: str,
    text: str,
    *,
    ordinal: int = 1,
    symbol_name: str | None = None,
    symbol_kind: str | None = None,
    section_title: str | None = None,
    start_line: int = 1,
    end_line: int | None = None,
    token_count: int | None = None,
    embedding: list[float] | None = FAR,
    file_kind: str = "code",
    language: str = "python",
) -> CodeChunk:
    stored = db.query(File).filter_by(repository_id=source.id, path=path).one_or_none()
    if stored is None:
        stored = File(
            repository_id=source.id,
            path=path,
            file_kind=file_kind,
            language=language,
            text=text,
            byte_size=len(text.encode()),
            line_count=text.count("\n") + 1,
            redaction_count=0,
        )
        db.add(stored)
        db.flush()
    chunk = CodeChunk(
        repository_id=source.id,
        file_id=stored.id,
        ordinal=ordinal,
        chunk_kind=file_kind,
        symbol_name=symbol_name,
        symbol_kind=symbol_kind,
        section_title=section_title,
        start_line=start_line,
        end_line=end_line or start_line,
        text=text,
        token_count=count_tokens(text) if token_count is None else token_count,
        identifiers=split_identifiers(f"{symbol_name or ''} {text}"),
        path=path,
        embedding=embedding,
    )
    db.add(chunk)
    db.flush()
    return chunk


def _ask(db, source, question, target=None, **settings):
    return retrieve(
        db,
        source,
        question,
        target,
        settings=_settings(**settings),
        embedder=FakeEmbedder(),
    )


def test_mid_call_hit_includes_loop_for_the_requested_collection(db):
    source = _source(db)
    start = "for item in pending_orders:\n    process(\n        item,\n    )"
    header = _chunk(db, source, "queue.py", start, end_line=4)
    tail = _chunk(
        db,
        source,
        "queue.py",
        "        item,\n    )\nflush()",
        ordinal=2,
        start_line=3,
        end_line=5,
        embedding=QUESTION_VECTOR,
    )
    db.get(File, tail.file_id).text = start + "\nflush()"

    def first_span(question):
        # Only the vector hit should rank, so the loop context alone decides.
        # Matching any word would let "orders" find the header by full text.
        return _ask(
            db,
            source,
            question,
            retrieval_top_k=1,
            retrieval_max_spans=1,
            retrieval_fts_match="all",
        ).spans[0]

    assert first_span("Where are orders processed?").chunk_id == header.id
    assert first_span("Where does the flush happen?").chunk_id == tail.id
    db.get(File, tail.file_id).text = "broken("
    assert first_span("Where are orders processed?").chunk_id == tail.id


def test_full_text_finds_a_call_site(db) -> None:
    source = _source(db)
    definition = _chunk(
        db,
        source,
        "agent.py",
        "def create_agent():\n    return Agent()\n",
        symbol_name="create_agent",
        symbol_kind="function",
        embedding=[0.1, 0.2, 0.3, 5.0],
    )
    call = _chunk(
        db,
        source,
        "main.py",
        "def setup():\n    create_agent()\n",
        symbol_name="setup",
        symbol_kind="function",
        embedding=FAR,
    )
    result = _ask(db, source, "Where is create_agent called?")
    sent = {span.chunk_id for span in result.spans}
    assert call.id in sent
    assert definition.id in sent
    call_trace = next(row for row in result.traces if row.chunk_id == call.id)
    assert call_trace.lexical_rank is not None
    assert result.retrieval_mode == "scoped"


def test_semantic_search_finds_a_paraphrase(db) -> None:
    source = _source(db)
    section = _chunk(
        db,
        source,
        "docs/access.md",
        "Sign-in uses a password.\n",
        section_title="Access",
        file_kind="documentation",
        language="markdown",
        embedding=QUESTION_VECTOR,
    )
    _chunk(db, source, "other.py", "def unrelated():\n    return 0\n", embedding=FAR)
    result = _ask(db, source, "How do people authenticate?")
    assert result.spans[0].chunk_id == section.id
    assert result.spans[0].label == "S1"
    trace = result.traces[0]
    assert trace.semantic_rank == 1
    assert trace.lexical_rank is None
    assert result.retrieval_mode == "general"


def test_explicit_target_limits_the_file(db) -> None:
    source = _source(db)
    wanted = _chunk(db, source, "src/app.py", "def alpha():\n    return 1\n")
    _chunk(db, source, "src/other.py", "def beta():\n    return 2\n")
    result = _ask(db, source, "Explain src/other.py", Target(path="src/app.py"))
    assert result.retrieval_mode == "scoped"
    assert [span.chunk_id for span in result.spans] == [wanted.id]


def test_path_in_the_question_scopes_to_that_file(db) -> None:
    source = _source(db)
    wanted = _chunk(db, source, "src/app.py", "def alpha():\n    return 1\n")
    _chunk(db, source, "src/other.py", "def beta():\n    return 2\n")
    result = _ask(db, source, "Explain src/app.py please")
    assert result.retrieval_mode == "scoped"
    assert result.spans[0].path == wanted.path


def test_unique_file_name_scopes(db) -> None:
    source = _source(db)
    wanted = _chunk(db, source, "pkg/widget.py", "def alpha():\n    return 1\n")
    _chunk(db, source, "pkg/other.py", "def beta():\n    return 2\n")
    result = _ask(db, source, "What does widget.py do?")
    assert result.retrieval_mode == "scoped"
    assert result.spans[0].chunk_id == wanted.id


def test_line_range_keeps_overlapping_chunks(db) -> None:
    source = _source(db)
    _chunk(db, source, "src/app.py", "first\n", start_line=1, end_line=10, ordinal=1)
    middle = _chunk(
        db, source, "src/app.py", "middle\n", start_line=11, end_line=20, ordinal=2
    )
    _chunk(db, source, "src/app.py", "last\n", start_line=21, end_line=30, ordinal=3)
    result = _ask(
        db,
        source,
        "Explain this range",
        Target(path="src/app.py", start_line=15, end_line=16),
    )
    assert [span.chunk_id for span in result.spans] == [middle.id]


def test_unique_symbol_includes_call_sites(db) -> None:
    source = _source(db)
    _chunk(
        db,
        source,
        "lib.py",
        "def StateGraph():\n    return 1\n",
        symbol_name="StateGraph",
        symbol_kind="class",
    )
    call = _chunk(db, source, "main.py", "graph = StateGraph()\n")
    result = _ask(db, source, "Where is StateGraph constructed?")
    assert result.retrieval_mode == "scoped"
    assert call.id in {span.chunk_id for span in result.spans}


def test_ambiguous_symbol_stays_general(db) -> None:
    source = _source(db)
    _chunk(
        db,
        source,
        "a.py",
        "def create_agent():\n    return 1\n",
        symbol_name="create_agent",
        symbol_kind="function",
    )
    _chunk(
        db,
        source,
        "b.py",
        "def create_agent():\n    return 2\n",
        symbol_name="create_agent",
        symbol_kind="function",
    )
    result = _ask(db, source, "Where is create_agent defined?")
    assert result.retrieval_mode == "general"
    assert {span.path for span in result.spans} == {"a.py", "b.py"}


def test_ambiguous_file_name_stays_general(db) -> None:
    source = _source(db)
    _chunk(db, source, "a/widget.py", "def alpha():\n    return 1\n")
    _chunk(db, source, "b/widget.py", "def beta():\n    return 2\n")
    result = _ask(db, source, "What does widget.py do?")
    assert result.retrieval_mode == "general"


def test_over_budget_file_sends_outline_then_ranked_chunks(db) -> None:
    source = _source(db)
    symbols = []
    for ordinal in (1, 2):
        symbols.append(
            _chunk(
                db,
                source,
                "big.py",
                f"def part_{ordinal}():\n    return {ordinal}\n",
                ordinal=ordinal,
                symbol_name=f"part_{ordinal}",
                symbol_kind="function",
                start_line=ordinal,
                token_count=10,
                embedding=[0.1, 0.2, 0.3, float(ordinal + 20)],
            )
        )
    rest = []
    for ordinal in range(3, 14):
        rest.append(
            _chunk(
                db,
                source,
                "big.py",
                f"note {ordinal}\n",
                ordinal=ordinal,
                start_line=ordinal,
                token_count=10,
                embedding=[0.1, 0.2, 0.3, float(ordinal)],
            )
        )
    result = _ask(db, source, "Explain this file", Target(path="big.py"))
    assert [span.chunk_id for span in result.spans[:2]] == [item.id for item in symbols]
    assert len(result.spans) == 12
    assert rest[-1].id not in {span.chunk_id for span in result.spans}
    assert result.spans[2].chunk_id == rest[0].id


def test_packing_stops_at_span_and_token_limits(db) -> None:
    source = _source(db)
    many = [
        _chunk(
            db,
            source,
            f"f{index}.py",
            "qqqq\n",
            token_count=100,
            embedding=[0.1, 0.2, 0.3, float(index)],
        )
        for index in range(15)
    ]
    by_spans = _ask(db, source, "How does this work?")
    assert [span.label for span in by_spans.spans] == [f"S{n}" for n in range(1, 13)]
    assert [span.chunk_id for span in by_spans.spans] == [
        chunk.id for chunk in many[:12]
    ]

    other = _source(db, email="other@example.com")
    heavy = [
        _chunk(
            db,
            other,
            f"g{index}.py",
            "qqqq\n",
            token_count=1000,
            embedding=[0.1, 0.2, 0.3, float(index)],
        )
        for index in range(10)
    ]
    by_tokens = _ask(db, other, "How does this work?")
    assert len(by_tokens.spans) == 8
    assert [span.chunk_id for span in by_tokens.spans] == [
        chunk.id for chunk in heavy[:8]
    ]
    assert sum(span.token_count for span in by_tokens.spans) == 8000


def test_gate_fires_only_when_both_conditions_hold(db) -> None:
    source = _source(db)
    _chunk(
        db,
        source,
        "notes.md",
        "Sign-in uses a password.\n",
        embedding=FAR,
        file_kind="documentation",
        language="markdown",
    )
    _chunk(
        db,
        source,
        "agent.py",
        "def create_agent():\n    return 1\n",
        symbol_name="create_agent",
        symbol_kind="function",
        embedding=FAR,
    )

    off = _ask(
        db, source, "How do people authenticate?", evidence_distance_threshold=None
    )
    assert off.gate_fired is False
    assert off.spans

    far_and_named = _ask(
        db,
        source,
        "How does create_agent work?",
        evidence_distance_threshold=0.2,
    )
    assert far_and_named.gate_fired is False

    near = _chunk(
        db,
        source,
        "close.md",
        "zzzz unrelated\n",
        embedding=QUESTION_VECTOR,
        file_kind="documentation",
        language="markdown",
    )
    close = _ask(
        db, source, "How do people authenticate?", evidence_distance_threshold=0.2
    )
    assert close.gate_fired is False
    assert close.spans[0].chunk_id == near.id

    blocked = _source(db, email="blocked@example.com")
    _chunk(
        db,
        blocked,
        "notes.md",
        "Sign-in uses a password.\n",
        embedding=FAR,
        file_kind="documentation",
        language="markdown",
    )
    fired = _ask(
        db, blocked, "How do people authenticate?", evidence_distance_threshold=0.2
    )
    assert fired.gate_fired is True
    assert fired.spans == []
    assert fired.traces
    assert all(row.sent_to_model is False and row.label is None for row in fired.traces)


def test_trace_records_every_candidate(db) -> None:
    source = _source(db)
    both = _chunk(
        db, source, "both.py", "alpha_widget is here\n", embedding=QUESTION_VECTOR
    )
    semantic_only = _chunk(
        db, source, "sem.py", "nothing relevant\n", embedding=[0.1, 0.2, 0.3, 1.0]
    )
    lexical_only = _chunk(
        db, source, "lex.py", "alpha_widget appears in the body\n", embedding=None
    )
    other = _source(db, email="stranger@example.com")
    foreign = _chunk(
        db, other, "foreign.py", "alpha_widget\n", embedding=QUESTION_VECTOR
    )

    result = _ask(db, source, "Where is alpha_widget?")
    by_id = {row.chunk_id: row for row in result.traces}
    assert set(by_id) == {both.id, semantic_only.id, lexical_only.id}
    assert foreign.id not in by_id
    assert by_id[both.id].semantic_rank == 1
    assert by_id[both.id].lexical_rank is not None
    assert by_id[semantic_only.id].semantic_rank is not None
    assert by_id[semantic_only.id].lexical_rank is None
    assert by_id[lexical_only.id].semantic_rank is None
    assert by_id[lexical_only.id].lexical_rank is not None
    assert sorted(row.fused_rank for row in result.traces) == [1, 2, 3]

    stored = list(db.query(QueryContext).filter_by(query_id=result.query_id))
    assert len(stored) == len(result.traces)
    query = db.get(Query, result.query_id)
    assert query.retrieval_mode == result.retrieval_mode
    for row in result.traces:
        match = next(item for item in stored if item.chunk_id == row.chunk_id)
        assert match.semantic_rank == row.semantic_rank
        assert match.lexical_rank == row.lexical_rank
        assert match.fused_rank == row.fused_rank
        assert match.sent_to_model == row.sent_to_model
        assert match.label == row.label
        assert (match.label is None) == (not match.sent_to_model)


def test_no_chunk_from_another_source(db) -> None:
    asked = _source(db, email="asked@example.com")
    other = _source(db, email="other-source@example.com")
    mine = _chunk(db, asked, "mine.py", "alpha_widget\n", embedding=FAR)
    theirs = _chunk(db, other, "theirs.py", "alpha_widget\n", embedding=QUESTION_VECTOR)
    result = _ask(db, asked, "Where is alpha_widget?")
    ids = {span.chunk_id for span in result.spans} | {
        row.chunk_id for row in result.traces
    }
    assert mine.id in ids
    assert theirs.id not in ids
    assert isinstance(theirs.id, uuid.UUID)


def test_root_readme_is_sent_when_search_misses_it(db) -> None:
    source = _source(db)
    readme = _chunk(
        db,
        source,
        "README.md",
        "# Spec Kit\n\nA toolkit for specifications.\n",
        file_kind="documentation",
        language="markdown",
        embedding=FAR,
    )
    other = _chunk(
        db,
        source,
        "docs/other.md",
        "Community extensions.\n",
        file_kind="documentation",
        language="markdown",
        embedding=QUESTION_VECTOR,
    )
    result = _ask(db, source, "what is this repository?")
    sent = [span.chunk_id for span in result.spans]
    assert sent[0] == other.id
    assert readme.id in sent


def test_docs_readme_is_sent_when_the_root_readme_is_absent(db) -> None:
    source = _source(db)
    intro = _chunk(
        db,
        source,
        "docs/README.md",
        "Hunt down social media accounts by username.\n",
        start_line=1,
        end_line=4,
        file_kind="documentation",
        language="markdown",
        embedding=FAR,
        ordinal=1,
    )
    usage = _chunk(
        db,
        source,
        "docs/README.md",
        "To search for one user: sherlock user123\n",
        start_line=46,
        end_line=50,
        file_kind="documentation",
        language="markdown",
        embedding=FAR,
        ordinal=2,
    )
    catalog = _chunk(
        db,
        source,
        "sherlock_project/resources/data.json",
        '{"osu!": {"url": "https://osu.ppy.sh/users/{}"}}\n',
        file_kind="code",
        language="json",
        embedding=QUESTION_VECTOR,
    )
    result = _ask(db, source, "explain how to use this")
    sent = [span.chunk_id for span in result.spans]
    assert sent[0] == catalog.id
    assert intro.id in sent
    assert usage.id in sent


def test_ranked_readme_keeps_its_place(db) -> None:
    source = _source(db)
    readme = _chunk(
        db,
        source,
        "docs/README.md",
        "pipx install sherlock-project\n",
        file_kind="documentation",
        language="markdown",
        embedding=QUESTION_VECTOR,
    )
    for index in range(14):
        _chunk(
            db,
            source,
            f"noise/site_{index}.md",
            f"removed site {index}\n",
            file_kind="documentation",
            language="markdown",
            embedding=[0.1, 0.2, 0.3, float(index + 1)],
        )
    result = _ask(db, source, "How do you install this?")
    sent = [span.chunk_id for span in result.spans]
    assert sent[0] == readme.id
    assert len(sent) == 12


def test_one_file_cannot_fill_every_span(db) -> None:
    source = _source(db)
    crowded = [
        _chunk(
            db,
            source,
            "docs/removed-sites.md",
            f"site {ordinal} username url\n",
            ordinal=ordinal,
            start_line=ordinal,
            end_line=ordinal,
            embedding=[0.1, 0.2, 0.3, 0.05],
            file_kind="documentation",
            language="markdown",
        )
        for ordinal in range(1, 9)
    ]
    others = [
        _chunk(
            db,
            source,
            f"pkg/part_{index}.py",
            f"def part_{index}():\n    return {index}\n",
            symbol_name=f"part_{index}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.8],
        )
        for index in range(12)
    ]
    result = _ask(db, source, "How does the timeout work?")
    sent = [span.chunk_id for span in result.spans]
    crowded_ids = {item.id for item in crowded}
    assert result.retrieval_mode == "general"
    assert len(sent) == 12
    assert sum(chunk_id in crowded_ids for chunk_id in sent) == 2
    assert sent[0] == crowded[0].id
    assert sent[1] == crowded[1].id
    assert others[0].id in sent
    assert crowded[2].id not in sent


def test_code_file_can_send_four_chunks(db) -> None:
    source = _source(db)
    code = [
        _chunk(
            db,
            source,
            "sherlock_project/sherlock.py",
            f"def part_{ordinal}():\n    return {ordinal}\n",
            ordinal=ordinal,
            start_line=ordinal,
            end_line=ordinal,
            symbol_name=f"part_{ordinal}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.05],
        )
        for ordinal in range(1, 9)
    ]
    for index in range(10):
        _chunk(
            db,
            source,
            f"pkg/other_{index}.py",
            f"def other_{index}():\n    return {index}\n",
            symbol_name=f"other_{index}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.8],
        )
    result = _ask(db, source, "How does the timeout work?")
    sent = [span.chunk_id for span in result.spans]
    code_ids = {item.id for item in code}
    assert result.retrieval_mode == "general"
    assert len(sent) == 12
    assert sum(chunk_id in code_ids for chunk_id in sent) == 4
    assert code[3].id in sent
    assert code[4].id not in sent


def test_tests_and_data_json_stay_at_two_chunks(db) -> None:
    source = _source(db)
    tests = [
        _chunk(
            db,
            source,
            "tests/test_ux.py",
            f"def check_{ordinal}():\n    return {ordinal}\n",
            ordinal=ordinal,
            start_line=ordinal,
            end_line=ordinal,
            symbol_name=f"check_{ordinal}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.05],
        )
        for ordinal in range(1, 7)
    ]
    catalog = [
        _chunk(
            db,
            source,
            "sherlock_project/resources/data.json",
            f'{{"site_{ordinal}": {{"url": "https://example.test/{ordinal}"}}}}\n',
            ordinal=ordinal,
            start_line=ordinal,
            end_line=ordinal,
            embedding=[0.1, 0.2, 0.3, 0.05],
            file_kind="code",
            language="json",
        )
        for ordinal in range(1, 7)
    ]
    fillers = [
        _chunk(
            db,
            source,
            f"pkg/part_{index}.py",
            f"def part_{index}():\n    return {index}\n",
            symbol_name=f"part_{index}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.8],
        )
        for index in range(10)
    ]
    result = _ask(db, source, "How does the timeout work?")
    sent = [span.chunk_id for span in result.spans]
    assert len(sent) == 12
    assert sum(chunk_id in {item.id for item in tests} for chunk_id in sent) == 2
    assert sum(chunk_id in {item.id for item in catalog} for chunk_id in sent) == 2
    assert fillers[0].id in sent
    assert tests[2].id not in sent
    assert catalog[2].id not in sent


def test_catalog_cannot_hide_a_later_code_chunk(db) -> None:
    source = _source(db, email="catalog@example.com")
    catalog = [
        _chunk(
            db,
            source,
            "sherlock_project/resources/data.json",
            f'{{"site_{ordinal}": "url"}}\n',
            ordinal=ordinal,
            start_line=ordinal,
            end_line=ordinal,
            embedding=[0.1, 0.2, 0.3, 0.05],
            file_kind="code",
            language="json",
        )
        for ordinal in range(1, 41)
    ]
    code = _chunk(
        db,
        source,
        "sherlock_project/sites.py",
        "def load_sites():\n    return {}\n",
        symbol_name="load_sites",
        symbol_kind="function",
        embedding=[0.1, 0.2, 0.3, 2.0],
    )
    result = _ask(db, source, "How does the timeout work?")
    sent = [span.chunk_id for span in result.spans]
    assert sent[2] == code.id
    assert sent[0] == catalog[0].id
    assert sent[1] == catalog[1].id
    assert catalog[2].id in sent


def test_the_tests_directory_shares_two_spans(db) -> None:
    source = _source(db)
    tests = []
    for name in ("test_ux.py", "test_probes.py", "conftest.py"):
        for ordinal in range(1, 4):
            tests.append(
                _chunk(
                    db,
                    source,
                    f"tests/{name}",
                    f"def {name[:-3]}_{ordinal}():\n    return {ordinal}\n",
                    ordinal=ordinal,
                    start_line=ordinal,
                    end_line=ordinal,
                    symbol_name=f"{name[:-3]}_{ordinal}",
                    symbol_kind="function",
                    embedding=[0.1, 0.2, 0.3, 0.05],
                )
            )
    code = [
        _chunk(
            db,
            source,
            f"pkg/part_{index}.py",
            f"def part_{index}():\n    return {index}\n",
            symbol_name=f"part_{index}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.8],
        )
        for index in range(10)
    ]
    result = _ask(db, source, "How does the timeout work?")
    sent = [span.chunk_id for span in result.spans]
    test_ids = {item.id for item in tests}
    assert result.retrieval_mode == "general"
    assert len(sent) == 12
    assert sum(chunk_id in test_ids for chunk_id in sent) == 2
    assert code[0].id in sent


def test_a_named_catalog_does_not_take_every_span(db) -> None:
    source = _source(db, email="named-catalog@example.com")
    catalog = [
        _chunk(
            db,
            source,
            "sherlock_project/resources/data.json",
            f'{{"site_{ordinal}": "url"}}\n',
            ordinal=ordinal,
            start_line=ordinal,
            end_line=ordinal,
            embedding=[0.1, 0.2, 0.3, 0.05],
            file_kind="code",
            language="json",
        )
        for ordinal in range(1, 16)
    ]
    code = [
        _chunk(
            db,
            source,
            f"sherlock_project/part_{index}.py",
            f"def part_{index}():\n    return {index}\n",
            symbol_name=f"part_{index}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.8],
        )
        for index in range(10)
    ]
    result = _ask(db, source, "How do you force the local data.json to be used?")
    sent = [span.chunk_id for span in result.spans]
    catalog_ids = {item.id for item in catalog}
    assert result.retrieval_mode == "scoped"
    assert len(sent) == 12
    assert sum(chunk_id in catalog_ids for chunk_id in sent) == 2
    assert sent[0] == catalog[0].id
    assert code[0].id in sent
    assert catalog[2].id not in sent


def test_extra_chunks_of_one_file_fill_free_spans(db) -> None:
    source = _source(db, email="single@example.com")
    chunks = [
        _chunk(
            db,
            source,
            "only.py",
            f"line {ordinal}\n",
            ordinal=ordinal,
            start_line=ordinal,
            end_line=ordinal,
            embedding=[0.1, 0.2, 0.3, 0.05],
        )
        for ordinal in range(1, 16)
    ]
    result = _ask(db, source, "How does the timeout work?")
    assert result.retrieval_mode == "general"
    assert [span.chunk_id for span in result.spans] == [item.id for item in chunks[:12]]


def test_readme_does_not_displace_a_search_hit(db) -> None:
    source = _source(db)
    readme = _chunk(
        db,
        source,
        "README.md",
        "# Spec Kit\n\nA toolkit for specifications.\n",
        file_kind="documentation",
        language="markdown",
        embedding=FAR,
    )
    first = _chunk(db, source, "a.py", "alpha_widget\n", embedding=QUESTION_VECTOR)
    second = _chunk(db, source, "b.py", "alpha_widget\n", embedding=QUESTION_VECTOR)
    result = _ask(db, source, "Where is alpha_widget?", retrieval_max_spans=2)
    sent = {span.chunk_id for span in result.spans}
    assert sent == {first.id, second.id}
    assert readme.id not in sent


def _many_docs_and_code(db, source):
    docs = [
        _chunk(
            db,
            source,
            f"docs/page_{index}.md",
            f"timeout notes {index}\n",
            embedding=[0.1, 0.2, 0.3, 0.05],
            file_kind="documentation",
            language="markdown",
        )
        for index in range(8)
    ]
    code = [
        _chunk(
            db,
            source,
            f"pkg/part_{index}.py",
            f"def part_{index}():\n    return {index}\n",
            symbol_name=f"part_{index}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.8],
        )
        for index in range(12)
    ]
    return docs, code


def test_documentation_and_tests_share_four_spans(db) -> None:
    source = _source(db)
    docs, code = _many_docs_and_code(db, source)
    result = _ask(db, source, "How does the timeout work?")
    sent = [span.chunk_id for span in result.spans]
    doc_ids = {item.id for item in docs}
    assert len(sent) == 12
    assert sum(chunk_id in doc_ids for chunk_id in sent) == 4
    assert sent[:4] == [item.id for item in docs[:4]]
    assert sum(item.id in sent for item in code) == 8


def test_documentation_fills_spans_that_code_leaves_free(db) -> None:
    source = _source(db)
    docs, code = _many_docs_and_code(db, source)
    for item in code[4:]:
        db.delete(item)
    db.flush()
    result = _ask(db, source, "How does the timeout work?")
    sent = [span.chunk_id for span in result.spans]
    assert len(sent) == 12
    assert all(item.id in sent for item in docs)


def test_side_span_limit_is_a_setting(db) -> None:
    source = _source(db)
    docs, _ = _many_docs_and_code(db, source)
    result = _ask(db, source, "How does the timeout work?", retrieval_max_side_spans=6)
    sent = {span.chunk_id for span in result.spans}
    assert sum(item.id in sent for item in docs) == 6


def test_a_description_close_to_the_question_brings_its_code(db) -> None:
    source = _source(db)
    for index in range(10):
        _chunk(
            db,
            source,
            f"pkg/other_{index}.py",
            f"def other_{index}():\n    return {index}\n",
            symbol_name=f"other_{index}",
            symbol_kind="function",
            embedding=[0.1, 0.2, 0.3, 0.8],
        )
    target = _chunk(
        db,
        source,
        "pkg/target.py",
        "def resolve():\n    return 1\n",
        symbol_name="resolve",
        symbol_kind="function",
        embedding=FAR,
    )
    before = _ask(db, source, "How does the timeout work?", retrieval_max_spans=3)
    assert target.id not in {span.chunk_id for span in before.spans}

    target.description = "Decides how long a request waits before giving up."
    target.description_embedding = QUESTION_VECTOR
    db.flush()
    after = _ask(db, source, "How does the timeout work?", retrieval_max_spans=3)
    assert after.spans[0].chunk_id == target.id


def test_a_top_hit_in_one_search_outranks_middling_hits_in_both() -> None:
    """A chunk third in vector search and absent from full-text search ranks
    above one that is 40th in vector search and 8th in full-text search."""
    from app.ask import _Hit, _merge

    def chunk(name: str) -> CodeChunk:
        return CodeChunk(id=uuid.uuid4(), path=f"{name}.py", ordinal=0)

    precise = _Hit(chunk=chunk("precise"), semantic_rank=3)
    middling = chunk("middling")
    ordered = _merge(
        [precise, _Hit(chunk=middling, semantic_rank=40)],
        [_Hit(chunk=middling, lexical_rank=8)],
        [],
        Settings().retrieval_rrf_k,
    )
    assert [hit.chunk.path for hit in ordered] == ["precise.py", "middling.py"]
