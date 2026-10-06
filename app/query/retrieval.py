"""Choose chunks for one question and one ready source, and record every candidate.

The language model is not called. The only embedding computed here is the question's.
"""

import re
import uuid
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session

from app.chunking import count_tokens
from app.db.models import CodeChunk, File, Query, QueryContext, Repository
from app.providers.embeddings import Embedder
from app.settings import Settings

# Exact identifier hits are added on top of ts_rank so a name in the body
# outranks a chunk that only shares ordinary question words.
EXACT_IDENTIFIER_BOOST = 1.0
SYMBOL_KINDS = ("function", "class", "method")

_BACKTICK = re.compile(r"`([^`\n]+)`")
_FILE = re.compile(
    r"(?<![\w./])((?:[\w.-]+/)*[\w.-]+\."
    r"(?:py|md|markdown|rst|txt|js|jsx|ts|tsx|go|rs|java|rb|php|c|h|cpp|hpp|cs|json|ya?ml|toml))"
    r"(?![\w])",
    re.IGNORECASE,
)
_DOTTED = re.compile(
    r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)(?![\w.])"
)
_SNAKE = re.compile(r"(?<![\w.])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)(?![\w.])")
_CAMEL = re.compile(r"(?<![\w.])([A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*)(?![\w.])")


class Target(BaseModel):
    """A file, or a line range inside it, chosen by the UI."""

    path: str
    start_line: int | None = None
    end_line: int | None = None


class RetrievedSpan(BaseModel):
    chunk_id: uuid.UUID
    label: str
    path: str
    start_line: int
    end_line: int
    text: str
    token_count: int
    symbol_name: str | None = None
    section_title: str | None = None


class TraceRow(BaseModel):
    chunk_id: uuid.UUID
    semantic_rank: int | None = None
    semantic_distance: float | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    fused_rank: int
    sent_to_model: bool
    label: str | None = None


class RetrievalResult(BaseModel):
    query_id: uuid.UUID
    retrieval_mode: Literal["general", "scoped"]
    gate_fired: bool
    spans: list[RetrievedSpan]
    traces: list[TraceRow]


@dataclass
class _Hit:
    chunk: CodeChunk
    semantic_rank: int | None = None
    semantic_distance: float | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    fused_rank: int = 0
    score: float = 0.0


@dataclass
class _Scope:
    mode: Literal["general", "scoped"]
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    symbol: str | None = None
    hits: list[_Hit] = field(default_factory=list)


def extract_identifiers(question: str) -> list[str]:
    """Backticked text, file names, dotted names, snake_case, and CamelCase.

    The match keeps the text as written. Ordinary words are not identifiers.
    """
    spans: list[tuple[int, int, str]] = []
    for match in _BACKTICK.finditer(question):
        text = match.group(1).strip()
        if text:
            spans.append((match.start(), match.end(), text))
    for pattern in (_FILE, _DOTTED, _SNAKE, _CAMEL):
        for match in pattern.finditer(question):
            start, end = match.start(1), match.end(1)
            if all(
                end <= taken_at or start >= taken_to for taken_at, taken_to, _ in spans
            ):
                spans.append((start, end, match.group(1)))
    spans.sort(key=lambda item: item[0])
    found: list[str] = []
    for _, _, text in spans:
        if text not in found:
            found.append(text)
    return found


def retrieve(
    session: Session,
    source: Repository,
    question: str,
    target: Target | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    query: Query | None = None,
) -> RetrievalResult:
    """Search one source and store the query plus one trace row per candidate."""
    settings = settings or Settings()
    embedder = embedder or Embedder(settings)
    chunks = list(
        session.scalars(
            select(CodeChunk)
            .where(CodeChunk.repository_id == source.id)
            .order_by(
                CodeChunk.path, CodeChunk.start_line, CodeChunk.ordinal, CodeChunk.id
            )
        )
    )
    files = list(session.scalars(select(File).where(File.repository_id == source.id)))
    identifiers = extract_identifiers(question)
    scope = _resolve_scope(question, target, files, chunks, identifiers)
    if query is None:
        query = Query(
            repository_id=source.id,
            origin="user",
            question=question,
            target_path=target.path if target is not None else None,
            target_start_line=target.start_line if target is not None else None,
            target_end_line=target.end_line if target is not None else None,
            retrieval_mode=scope.mode,
            status="running",
        )
        session.add(query)
    else:
        query.question = question
        query.target_path = target.path if target is not None else None
        query.target_start_line = target.start_line if target is not None else None
        query.target_end_line = target.end_line if target is not None else None
        query.retrieval_mode = scope.mode
        query.status = "running"
    session.flush()

    embedded = embedder.embed([question])
    query.embedding_model = embedded.model
    vector = embedded.vectors[0]
    semantic = _semantic(
        session,
        source.id,
        vector,
        settings.retrieval_top_k,
        scope.path,
        scope.start_line,
        scope.end_line,
    )
    lexical = _lexical(
        session,
        source.id,
        question,
        identifiers,
        settings.retrieval_top_k,
        scope.path,
        scope.start_line,
        scope.end_line,
    )
    call_sites: list[_Hit] = []
    if scope.symbol is not None:
        call_sites = [
            hit
            for hit in _lexical(
                session,
                source.id,
                scope.symbol,
                [scope.symbol],
                settings.retrieval_top_k,
                None,
                None,
                None,
            )
            if hit.chunk.path != scope.path
        ]
    hits = _merge(semantic, lexical, call_sites, settings.retrieval_rrf_k)
    send_order = _send_order(
        scope, chunks, hits, settings.retrieval_max_spans, settings.retrieval_max_tokens
    )
    for extra in send_order:
        if all(hit.chunk.id != extra.id for hit in hits):
            hits.append(_Hit(chunk=extra, fused_rank=len(hits) + 1))
    packed = _pack(
        send_order, settings.retrieval_max_spans, settings.retrieval_max_tokens
    )
    gate = _gate(session, source.id, semantic, identifiers, settings)
    sent_ids = [] if gate else [chunk.id for chunk in packed]
    labels = {chunk_id: f"S{index}" for index, chunk_id in enumerate(sent_ids, start=1)}

    traces: list[TraceRow] = []
    for hit in hits:
        label = labels.get(hit.chunk.id)
        row = TraceRow(
            chunk_id=hit.chunk.id,
            semantic_rank=hit.semantic_rank,
            semantic_distance=hit.semantic_distance,
            lexical_rank=hit.lexical_rank,
            lexical_score=hit.lexical_score,
            fused_rank=hit.fused_rank,
            sent_to_model=label is not None,
            label=label,
        )
        traces.append(row)
        session.add(
            QueryContext(
                query_id=query.id,
                chunk_id=hit.chunk.id,
                semantic_rank=row.semantic_rank,
                semantic_distance=row.semantic_distance,
                lexical_rank=row.lexical_rank,
                lexical_score=row.lexical_score,
                fused_rank=row.fused_rank,
                sent_to_model=row.sent_to_model,
                label=row.label,
            )
        )
    session.flush()
    by_id = {chunk.id: chunk for chunk in chunks}
    spans = [
        RetrievedSpan(
            chunk_id=chunk_id,
            label=labels[chunk_id],
            path=by_id[chunk_id].path,
            start_line=by_id[chunk_id].start_line,
            end_line=by_id[chunk_id].end_line,
            text=by_id[chunk_id].text,
            token_count=by_id[chunk_id].token_count
            or count_tokens(by_id[chunk_id].text),
            symbol_name=by_id[chunk_id].symbol_name,
            section_title=by_id[chunk_id].section_title,
        )
        for chunk_id in sent_ids
        if chunk_id in by_id
    ]
    return RetrievalResult(
        query_id=query.id,
        retrieval_mode=scope.mode,
        gate_fired=gate,
        spans=spans,
        traces=traces,
    )


def _resolve_scope(
    question: str,
    target: Target | None,
    files: list[File],
    chunks: list[CodeChunk],
    identifiers: list[str],
) -> _Scope:
    if target is not None and target.path:
        return _Scope("scoped", target.path, target.start_line, target.end_line)
    paths = _files_named_in(question, files)
    if len(paths) == 1:
        return _Scope("scoped", paths[0].path)
    if len(paths) > 1:
        return _Scope("general")
    symbol = _unique_symbol(identifiers, chunks)
    if symbol is not None:
        return _Scope("scoped", symbol.path, symbol=symbol.symbol_name)
    return _Scope("general")


def _files_named_in(question: str, files: list[File]) -> list[File]:
    """Unique path mentioned in the question, else a unique file name.

    More than one match is returned as-is so the caller can fall back to general.
    """
    by_path = [item for item in files if _contains_term(question, item.path)]
    if by_path:
        return by_path
    return [
        item for item in files if _contains_term(question, item.path.rsplit("/", 1)[-1])
    ]


def _contains_term(question: str, term: str) -> bool:
    if not term:
        return False
    return re.search(rf"(?<![\w./]){re.escape(term)}(?![\w])", question) is not None


def _unique_symbol(identifiers: list[str], chunks: list[CodeChunk]) -> CodeChunk | None:
    found: list[CodeChunk] = []
    for name in identifiers:
        definitions = [
            chunk
            for chunk in chunks
            if chunk.symbol_name == name and chunk.symbol_kind in SYMBOL_KINDS
        ]
        places = {chunk.path for chunk in definitions}
        if len(definitions) > 1 or len(places) > 1:
            return None
        if len(definitions) == 1:
            found.append(definitions[0])
    if len(found) == 1:
        return found[0]
    return None


def _semantic(
    session: Session,
    source_id: uuid.UUID,
    vector: list[float],
    limit: int,
    path: str | None,
    start_line: int | None,
    end_line: int | None,
) -> list[_Hit]:
    distance = CodeChunk.embedding.cosine_distance(vector)
    statement = (
        select(CodeChunk, distance.label("distance"))
        .where(CodeChunk.repository_id == source_id, CodeChunk.embedding.is_not(None))
        .order_by(distance, CodeChunk.path, CodeChunk.ordinal, CodeChunk.id)
        .limit(limit)
    )
    statement = _limit_place(statement, path, start_line, end_line)
    rows = session.execute(statement).all()
    return [
        _Hit(chunk=chunk, semantic_rank=rank, semantic_distance=float(value))
        for rank, (chunk, value) in enumerate(rows, start=1)
    ]


def _lexical(
    session: Session,
    source_id: uuid.UUID,
    question: str,
    identifiers: list[str],
    limit: int,
    path: str | None,
    start_line: int | None,
    end_line: int | None,
) -> list[_Hit]:
    clauses = []
    rank = None
    if question.strip():
        query = func.plainto_tsquery("simple", question)
        clauses.append(CodeChunk.search_tsv.op("@@")(query))
        rank = func.ts_rank(CodeChunk.search_tsv, query)
    boost = 0
    for identifier in identifiers:
        ident_query = func.plainto_tsquery("simple", identifier)
        clauses.append(CodeChunk.search_tsv.op("@@")(ident_query))
        boost = boost + case(
            (CodeChunk.search_tsv.op("@@")(ident_query), EXACT_IDENTIFIER_BOOST),
            else_=0,
        )
    if not clauses:
        return []
    score = (rank if rank is not None else 0) + boost
    statement = (
        select(CodeChunk, score.label("score"))
        .where(CodeChunk.repository_id == source_id, or_(*clauses))
        .order_by(score.desc(), CodeChunk.path, CodeChunk.ordinal, CodeChunk.id)
        .limit(limit)
    )
    statement = _limit_place(statement, path, start_line, end_line)
    rows = session.execute(statement).all()
    return [
        _Hit(chunk=chunk, lexical_rank=rank_no, lexical_score=float(value))
        for rank_no, (chunk, value) in enumerate(rows, start=1)
    ]


def _limit_place(
    statement, path: str | None, start_line: int | None, end_line: int | None
):
    if path is not None:
        statement = statement.where(CodeChunk.path == path)
    if start_line is not None:
        statement = statement.where(CodeChunk.end_line >= start_line)
    if end_line is not None:
        statement = statement.where(CodeChunk.start_line <= end_line)
    return statement


def _merge(
    semantic: list[_Hit],
    lexical: list[_Hit],
    call_sites: list[_Hit],
    rrf_k: int,
) -> list[_Hit]:
    by_id: dict[uuid.UUID, _Hit] = {}
    for hit in semantic:
        by_id[hit.chunk.id] = hit
    for hit in lexical + call_sites:
        current = by_id.get(hit.chunk.id)
        if current is None:
            by_id[hit.chunk.id] = hit
            continue
        if hit.lexical_rank is not None and (
            current.lexical_rank is None or hit.lexical_rank < current.lexical_rank
        ):
            current.lexical_rank = hit.lexical_rank
            current.lexical_score = hit.lexical_score
    for hit in by_id.values():
        score = 0.0
        if hit.semantic_rank is not None:
            score += 1.0 / (rrf_k + hit.semantic_rank)
        if hit.lexical_rank is not None:
            score += 1.0 / (rrf_k + hit.lexical_rank)
        hit.score = score
    ordered = sorted(
        by_id.values(),
        key=lambda hit: (
            -hit.score,
            hit.chunk.path,
            hit.chunk.ordinal,
            str(hit.chunk.id),
        ),
    )
    for rank, hit in enumerate(ordered, start=1):
        hit.fused_rank = rank
    return ordered


def _send_order(
    scope: _Scope,
    chunks: list[CodeChunk],
    hits: list[_Hit],
    max_spans: int,
    max_tokens: int,
) -> list[CodeChunk]:
    if scope.mode == "general" or scope.path is None:
        return [hit.chunk for hit in hits]
    chosen = [
        chunk
        for chunk in chunks
        if chunk.path == scope.path
        and _overlaps(chunk, scope.start_line, scope.end_line)
    ]
    chosen.sort(key=lambda chunk: (chunk.start_line, chunk.ordinal, str(chunk.id)))
    tokens = sum(chunk.token_count for chunk in chosen)
    if len(chosen) <= max_spans and tokens <= max_tokens:
        ordered = list(chosen)
    else:
        outline = [
            chunk
            for chunk in chosen
            if chunk.symbol_name and chunk.symbol_kind in SYMBOL_KINDS
        ]
        seen = {chunk.id for chunk in outline}
        ranked = [
            hit.chunk
            for hit in hits
            if hit.chunk.id not in seen and hit.chunk.path == scope.path
        ]
        ordered = outline + ranked
    seen = {chunk.id for chunk in ordered}
    ordered.extend(
        hit.chunk
        for hit in hits
        if hit.chunk.path != scope.path and hit.chunk.id not in seen
    )
    return ordered


def _overlaps(chunk: CodeChunk, start_line: int | None, end_line: int | None) -> bool:
    starts_too_late = start_line is not None and chunk.end_line < start_line
    ends_too_early = end_line is not None and chunk.start_line > end_line
    return not starts_too_late and not ends_too_early


def _pack(chunks: list[CodeChunk], max_spans: int, max_tokens: int) -> list[CodeChunk]:
    packed: list[CodeChunk] = []
    tokens = 0
    for chunk in chunks:
        if len(packed) >= max_spans:
            break
        if tokens + chunk.token_count > max_tokens:
            break
        packed.append(chunk)
        tokens += chunk.token_count
    return packed


def _gate(
    session: Session,
    source_id: uuid.UUID,
    semantic: list[_Hit],
    identifiers: list[str],
    settings: Settings,
) -> bool:
    threshold = settings.evidence_distance_threshold
    if threshold is None:
        return False
    if not semantic:
        distance_is_worse = True
    else:
        distance_is_worse = (
            min(hit.semantic_distance or 0 for hit in semantic) > threshold
        )
    return distance_is_worse and not _identifier_matched(
        session, source_id, identifiers
    )


def _identifier_matched(
    session: Session, source_id: uuid.UUID, identifiers: list[str]
) -> bool:
    if not identifiers:
        return False
    clauses = [CodeChunk.symbol_name.in_(identifiers)]
    for identifier in identifiers:
        clauses.append(
            CodeChunk.search_tsv.op("@@")(func.plainto_tsquery("simple", identifier))
        )
    found = session.scalar(
        select(func.count())
        .select_from(CodeChunk)
        .where(CodeChunk.repository_id == source_id, or_(*clauses))
    )
    return bool(found)
