"""The stored trace of one answer, split into the lists the page shows."""

from app.trace import (
    TraceChunk,
    TraceCitation,
    TraceRequest,
    build_trace,
    request_lines,
    search_rows,
)


def _chunk(
    path: str,
    *,
    fused: int,
    semantic: int | None = None,
    lexical: int | None = None,
    sent: bool = False,
    label: str | None = None,
    text: str = "body",
) -> TraceChunk:
    return TraceChunk(
        path=path,
        start_line=1,
        end_line=4,
        symbol_name=None,
        text=text,
        semantic_rank=semantic,
        semantic_distance=0.2 if semantic is not None else None,
        lexical_rank=lexical,
        lexical_score=1.5 if lexical is not None else None,
        fused_rank=fused,
        sent_to_model=sent,
        label=label,
    )


def _request(**overrides) -> TraceRequest:
    fields = {
        "question": "Where is timeout set?",
        "target_path": None,
        "target_start_line": None,
        "target_end_line": None,
        "retrieval_mode": "general",
        "status": "answered",
        "insufficient_reason": None,
        "answer": "It is set in sherlock.py [S1].",
        "error_code": None,
        "llm_model": "gpt-6-luna",
        "embedding_model": "text-embedding-3-small",
        "input_tokens": 100,
        "output_tokens": 20,
        "latency_ms": 800,
        "first_token_ms": 200,
    }
    fields.update(overrides)
    return TraceRequest(**fields)


def test_search_lists_keep_their_own_order_and_the_merge_is_once() -> None:
    both = _chunk("sherlock.py", fused=2, semantic=1, lexical=3, sent=True, label="S2")
    vector_only = _chunk("sites.py", fused=1, semantic=2, sent=True, label="S10")
    text_only = _chunk("README.md", fused=3, lexical=1)
    view = build_trace(_request(), [text_only, both, vector_only], [])

    assert [chunk.path for chunk in view.vector] == ["sherlock.py", "sites.py"]
    assert [chunk.path for chunk in view.lexical] == ["README.md", "sherlock.py"]
    assert [chunk.path for chunk in view.merged] == [
        "sites.py",
        "sherlock.py",
        "README.md",
    ]
    assert [chunk.label for chunk in view.selected] == ["S2", "S10"]
    assert "General retrieval" in view.stages
    assert "The model wrote an answer." in view.stages
    assert "Vector hits: 2. Text hits: 2. Merged: 3." in view.stages
    assert "Chunks sent to the model: 2. Citations kept: 0." in view.stages


def test_a_gate_stop_does_not_claim_the_model_answered() -> None:
    view = build_trace(
        _request(
            status="insufficient",
            insufficient_reason="gate",
            answer="The indexed material does not provide sufficient support for an answer.",
            llm_model=None,
            input_tokens=None,
            output_tokens=None,
            first_token_ms=None,
        ),
        [_chunk("data.json", fused=1, semantic=1)],
        [],
    )
    assert (
        "Evidence gate stopped the question. The model was not called." in view.stages
    )
    assert "The model wrote an answer." not in view.stages
    assert view.selected == ()


def test_citations_follow_their_order_in_the_answer() -> None:
    later = TraceCitation(2, "span", "S2", "b.py", 8, 9)
    earlier = TraceCitation(1, "span", "S1", "a.py", 3, 4)
    view = build_trace(_request(), [], [later, earlier])
    assert [citation.ordinal for citation in view.citations] == [1, 2]
    assert "No valid citation remained" not in " ".join(view.stages)


def test_request_lines_include_the_target_and_usage() -> None:
    lines = request_lines(
        _request(target_path="sherlock.py", target_start_line=12, target_end_line=40)
    )
    assert lines[0] == "Where is timeout set?"
    assert lines[1] == "Target: sherlock.py:12-40"
    assert "answered · general" in lines[2]
    assert "gpt-6-luna" in lines[3]
    assert "800 ms" in lines[3]
    row = search_rows(
        (_chunk("sherlock.py", fused=1, semantic=1, text="alpha  beta"),)
    )[0]
    assert row["vector rank"] == 1
    assert row["text rank"] == ""
    assert row["preview"] == "alpha beta"
