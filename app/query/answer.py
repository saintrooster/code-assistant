"""Ask one question, stream the answer, and store only verified citations.

This module does not speak HTTP. It yields token, final, and error events.
"""

import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Citation, Query, Repository
from app.providers.embeddings import Embedder, EmbeddingError
from app.providers.llm import LLM, LLMError, Usage
from app.query.citations import (
    INSUFFICIENT_MESSAGE,
    SentSpan,
    StoredCitation,
    github_permalink,
    validate,
)
from app.query.prompt import build_prompt
from app.query.retrieval import Target, retrieve
from app.settings import Settings


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    text: str


class SourceLocation(BaseModel):
    ordinal: int
    kind: Literal["span", "map"]
    path: str | None = None
    symbol_name: str | None = None
    section_title: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    permalink: str | None = None


class FinalEvent(BaseModel):
    type: Literal["final"] = "final"
    query_id: uuid.UUID
    status: Literal["answered", "insufficient"]
    answer: str
    insufficient_reason: Literal["gate", "model", "no_valid_citation"] | None = None
    sources: list[SourceLocation] = Field(default_factory=list)


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    query_id: uuid.UUID | None
    code: str
    message: str


Event = TokenEvent | FinalEvent | ErrorEvent


def answer_question(
    session: Session,
    source: Repository,
    question: str,
    target: Target | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    origin: str = "user",
) -> Iterator[Event]:
    """Create a running query, retrieve, then stream a validated answer."""
    settings = settings or Settings()
    embedder = embedder or Embedder(settings)
    llm = llm or LLM(settings)
    if source.status != "ready":
        yield ErrorEvent(query_id=None, code="not_ready", message=source.status)
        return

    started = time.perf_counter()
    query = Query(
        repository_id=source.id,
        origin=origin,
        question=question,
        target_path=target.path if target is not None else None,
        target_start_line=target.start_line if target is not None else None,
        target_end_line=target.end_line if target is not None else None,
        status="running",
    )
    session.add(query)
    session.flush()
    try:
        yield from _events(
            session, source, question, target, settings, embedder, llm, query, started
        )
    except GeneratorExit:
        if query.status == "running":
            _fail(session, query, "client_closed", started)
        raise


def _events(
    session: Session,
    source: Repository,
    question: str,
    target: Target | None,
    settings: Settings,
    embedder: Embedder,
    llm: LLM,
    query: Query,
    started: float,
) -> Iterator[Event]:
    try:
        found = retrieve(
            session,
            source,
            question,
            target,
            settings=settings,
            embedder=embedder,
            query=query,
        )
    except EmbeddingError as error:
        _fail(session, query, error.code, started)
        yield ErrorEvent(query_id=query.id, code=error.code, message=error.message)
        return

    if found.gate_fired:
        _finish(
            session,
            query,
            settings=settings,
            status="insufficient",
            reason="gate",
            answer=INSUFFICIENT_MESSAGE,
            started=started,
            first_token_ms=None,
            usage=None,
            prompt_version=None,
            citations=[],
            source=source,
        )
        yield FinalEvent(
            query_id=query.id,
            status="insufficient",
            answer=INSUFFICIENT_MESSAGE,
            insufficient_reason="gate",
        )
        return

    prompt = build_prompt(question, source.repo_map, found.spans)
    sent = {
        span.label: SentSpan(
            chunk_id=span.chunk_id,
            start_line=span.start_line,
            end_line=span.end_line,
            path=span.path,
            symbol_name=span.symbol_name,
            section_title=span.section_title,
        )
        for span in found.spans
    }
    parts: list[str] = []
    first_at: float | None = None
    try:
        stream = llm.stream(prompt.text, settings.llm_max_output_tokens)
        while True:
            try:
                token = next(stream)
            except StopIteration as stopped:
                usage = stopped.value
                break
            if first_at is None:
                first_at = time.perf_counter()
            parts.append(token)
            yield TokenEvent(text=token)
    except LLMError as error:
        _fail(session, query, error.code, started)
        yield ErrorEvent(query_id=query.id, code=error.code, message=error.message)
        return

    validated = validate("".join(parts), sent)
    locations = _finish(
        session,
        query,
        settings=settings,
        status=validated.status,
        reason=validated.insufficient_reason,
        answer=validated.answer,
        started=started,
        first_token_ms=_millis(started, first_at),
        usage=usage,
        prompt_version=prompt.version,
        citations=validated.citations,
        source=source,
    )
    yield FinalEvent(
        query_id=query.id,
        status=validated.status,
        answer=validated.answer,
        insufficient_reason=validated.insufficient_reason,
        sources=locations,
    )


def _finish(
    session: Session,
    query: Query,
    *,
    settings: Settings,
    status: str,
    reason: str | None,
    answer: str,
    started: float,
    first_token_ms: int | None,
    usage: Usage | None,
    prompt_version: str | None,
    citations: list[StoredCitation],
    source: Repository,
) -> list[SourceLocation]:
    query.status = status
    query.insufficient_reason = reason
    query.answer = answer
    query.prompt_version = prompt_version
    query.completed_at = datetime.now(timezone.utc)
    query.latency_ms = int((time.perf_counter() - started) * 1000)
    query.first_token_ms = first_token_ms
    if usage is not None:
        query.llm_model = usage.model
        query.input_tokens = usage.input_tokens
        query.output_tokens = usage.output_tokens
        query.cost_usd = _cost(usage, settings)
    locations: list[SourceLocation] = []
    if status == "answered":
        for item in citations:
            session.add(
                Citation(
                    query_id=query.id,
                    ordinal=item.ordinal,
                    chunk_id=item.chunk_id,
                    kind=item.kind,
                    start_line=item.start_line,
                    end_line=item.end_line,
                    answer_offset=item.answer_offset,
                )
            )
            locations.append(_location(item, source))
    session.flush()
    return locations


def _fail(session: Session, query: Query, code: str, started: float) -> None:
    query.status = "failed"
    query.error_code = code
    query.answer = None
    query.completed_at = datetime.now(timezone.utc)
    query.latency_ms = int((time.perf_counter() - started) * 1000)
    session.flush()
    # Citations are not written. Drop any that a partial path may have added.
    for row in session.scalars(select(Citation).where(Citation.query_id == query.id)):
        session.delete(row)
    session.flush()


def _location(item: StoredCitation, source: Repository) -> SourceLocation:
    permalink = None
    if (
        item.kind == "span"
        and source.source_kind == "github"
        and item.path
        and item.start_line is not None
        and item.end_line is not None
    ):
        permalink = github_permalink(
            source.origin, source.commit_sha, item.path, item.start_line, item.end_line
        )
    return SourceLocation(
        ordinal=item.ordinal,
        kind=item.kind,
        path=item.path,
        symbol_name=item.symbol_name,
        section_title=item.section_title,
        start_line=item.start_line,
        end_line=item.end_line,
        permalink=permalink,
    )


def _millis(started: float, moment: float | None) -> int | None:
    if moment is None:
        return None
    return int((moment - started) * 1000)


def _cost(usage: Usage, settings: Settings) -> Decimal:
    entered = Decimal(usage.input_tokens) * Decimal(
        str(settings.llm_usd_per_million_input_tokens)
    )
    left = Decimal(usage.output_tokens) * Decimal(
        str(settings.llm_usd_per_million_output_tokens)
    )
    return (entered + left) / Decimal(1_000_000)
