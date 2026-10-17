"""One stored answer, split into the lists the query pipeline already saved.

The site shows this for a single answer. It does not search again and it does
not start another program.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TraceRequest:
    question: str
    target_path: str | None
    target_start_line: int | None
    target_end_line: int | None
    retrieval_mode: str | None
    status: str
    insufficient_reason: str | None
    answer: str | None
    error_code: str | None
    llm_model: str | None
    embedding_model: str | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int | None
    first_token_ms: int | None


@dataclass(frozen=True)
class TraceChunk:
    path: str
    start_line: int
    end_line: int
    symbol_name: str | None
    text: str
    semantic_rank: int | None
    semantic_distance: float | None
    lexical_rank: int | None
    lexical_score: float | None
    fused_rank: int
    sent_to_model: bool
    label: str | None


@dataclass(frozen=True)
class TraceCitation:
    ordinal: int
    kind: str
    label: str | None
    path: str | None
    start_line: int | None
    end_line: int | None


@dataclass(frozen=True)
class TraceView:
    request: TraceRequest
    stages: tuple[str, ...]
    vector: tuple[TraceChunk, ...]
    lexical: tuple[TraceChunk, ...]
    merged: tuple[TraceChunk, ...]
    selected: tuple[TraceChunk, ...]
    citations: tuple[TraceCitation, ...]


def build_trace(
    request: TraceRequest,
    candidates: list[TraceChunk],
    citations: list[TraceCitation],
) -> TraceView:
    """Sort one query's saved candidates into the lists the page shows."""
    vector = tuple(
        sorted(
            (chunk for chunk in candidates if chunk.semantic_rank is not None),
            key=lambda chunk: (chunk.semantic_rank or 0, chunk.path, chunk.start_line),
        )
    )
    lexical = tuple(
        sorted(
            (chunk for chunk in candidates if chunk.lexical_rank is not None),
            key=lambda chunk: (chunk.lexical_rank or 0, chunk.path, chunk.start_line),
        )
    )
    merged = tuple(
        sorted(
            candidates,
            key=lambda chunk: (chunk.fused_rank, chunk.path, chunk.start_line),
        )
    )
    selected = tuple(
        sorted((chunk for chunk in merged if chunk.sent_to_model), key=_label_key)
    )
    kept = tuple(sorted(citations, key=lambda citation: citation.ordinal))
    return TraceView(
        request=request,
        stages=_stages(
            request,
            vector=len(vector),
            lexical=len(lexical),
            merged=len(merged),
            selected=len(selected),
            citations=len(kept),
        ),
        vector=vector,
        lexical=lexical,
        merged=merged,
        selected=selected,
        citations=kept,
    )


def request_lines(request: TraceRequest) -> tuple[str, ...]:
    """The question and the facts stored next to it."""
    lines = [request.question]
    if request.target_path:
        target = request.target_path
        if request.target_start_line and request.target_end_line:
            target += f":{request.target_start_line}-{request.target_end_line}"
        lines.append(f"Target: {target}")
    facts = [
        part
        for part in (
            request.status,
            request.insufficient_reason,
            request.retrieval_mode,
        )
        if part
    ]
    if facts:
        lines.append(" · ".join(facts))
    usage: list[str] = []
    if request.llm_model:
        usage.append(request.llm_model)
    if request.embedding_model:
        usage.append(request.embedding_model)
    if request.latency_ms is not None:
        usage.append(f"{request.latency_ms} ms")
    if request.first_token_ms is not None:
        usage.append(f"first token {request.first_token_ms} ms")
    if request.input_tokens is not None:
        usage.append(f"{request.input_tokens} in")
    if request.output_tokens is not None:
        usage.append(f"{request.output_tokens} out")
    if usage:
        lines.append(" · ".join(usage))
    return tuple(lines)


def search_rows(chunks: tuple[TraceChunk, ...]) -> list[dict[str, object]]:
    """One table row per candidate. The text is a short preview."""
    return [
        {
            "path": chunk.path,
            "lines": f"{chunk.start_line}-{chunk.end_line}",
            "symbol": chunk.symbol_name or "",
            "vector rank": chunk.semantic_rank
            if chunk.semantic_rank is not None
            else "",
            "distance": _number(chunk.semantic_distance),
            "text rank": chunk.lexical_rank if chunk.lexical_rank is not None else "",
            "score": _number(chunk.lexical_score),
            "fused rank": chunk.fused_rank,
            "sent": "yes" if chunk.sent_to_model else "",
            "label": chunk.label or "",
            "preview": chunk_preview(chunk.text),
        }
        for chunk in chunks
    ]


def citation_rows(citations: tuple[TraceCitation, ...]) -> list[dict[str, object]]:
    return [
        {
            "order": citation.ordinal,
            "kind": citation.kind,
            "label": citation.label or "",
            "path": citation.path or "",
            "lines": _citation_lines(citation),
        }
        for citation in citations
    ]


def chunk_preview(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"


def _stages(
    request: TraceRequest,
    *,
    vector: int,
    lexical: int,
    merged: int,
    selected: int,
    citations: int,
) -> tuple[str, ...]:
    lines = ["Question accepted"]
    if request.retrieval_mode == "scoped" and request.target_path:
        lines.append(f"Scoped retrieval in {request.target_path}")
    elif request.retrieval_mode == "scoped":
        lines.append("Scoped retrieval")
    elif request.retrieval_mode == "general":
        lines.append("General retrieval")
    elif request.retrieval_mode:
        lines.append(f"Retrieval mode: {request.retrieval_mode}")
    lines.append(f"Vector hits: {vector}. Text hits: {lexical}. Merged: {merged}.")
    if request.insufficient_reason == "gate":
        lines.append("Evidence gate stopped the question. The model was not called.")
    elif request.status == "failed":
        lines.append(f"The question failed: {request.error_code or 'failed'}")
    elif request.insufficient_reason == "model":
        lines.append("The model reported insufficient support.")
    elif request.insufficient_reason == "no_valid_citation":
        lines.append(
            "No valid citation remained, so the answer was marked insufficient."
        )
    elif request.status == "answered":
        lines.append("The model wrote an answer.")
    elif request.status == "running":
        lines.append("The question is still running.")
    lines.append(f"Chunks sent to the model: {selected}. Citations kept: {citations}.")
    return tuple(lines)


def _label_key(chunk: TraceChunk) -> tuple[int, int, str]:
    label = chunk.label or ""
    number = (
        int(label[1:])
        if len(label) > 1 and label[0] == "S" and label[1:].isdigit()
        else 10_000
    )
    return (number, chunk.fused_rank, label)


def _number(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


def _citation_lines(citation: TraceCitation) -> str:
    if citation.start_line is None or citation.end_line is None:
        return ""
    return f"{citation.start_line}-{citation.end_line}"
