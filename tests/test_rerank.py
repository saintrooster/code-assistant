"""Cross-encoder reranking and the retrieval comparison metrics."""

from types import SimpleNamespace

import pytest

import app.ask
from app.ask import or_terms
from app.eval import Location
from app.rerank import (
    RERANK_MAX_CHARS,
    RerankerError,
    memoized,
    model_name,
    rerank,
    rerank_text,
)
from app.retrieval_bench import case_scores, first_ranks, summarize
from tests.test_retrieval import QUESTION_VECTOR, _ask, _chunk, _source


def _by_length(query: str, documents: list[str]) -> list[float]:
    del query
    return [float(len(text)) for text in documents]


def test_rerank_reorders_only_the_head() -> None:
    items = ["a", "ccc", "bb", "dddd"]
    assert rerank("q", items, str, _by_length, top_n=3) == ["ccc", "bb", "a", "dddd"]


def test_rerank_keeps_incoming_order_on_ties() -> None:
    items = ["x1", "x2", "x3"]
    assert rerank("q", items, str, lambda q, d: [0.0] * len(d), 3) == items


def test_rerank_skips_the_model_for_one_candidate() -> None:
    def never(query, documents):
        raise AssertionError("not called")

    assert rerank("q", ["only", "tail"], str, never, top_n=1) == ["only", "tail"]


def test_rerank_rejects_a_short_score_list() -> None:
    with pytest.raises(RerankerError):
        rerank("q", ["a", "b"], str, lambda q, d: [1.0], top_n=2)


def test_rerank_text_puts_path_and_symbol_first_and_truncates() -> None:
    chunk = SimpleNamespace(
        path="pkg/mod.py",
        symbol_name="run",
        section_title=None,
        text="x" * (RERANK_MAX_CHARS + 50),
    )
    text = rerank_text(chunk)
    assert text.startswith("pkg/mod.py run\n")
    assert len(text) == len("pkg/mod.py run\n") + RERANK_MAX_CHARS


def test_memoized_scores_only_unseen_pairs() -> None:
    calls = []

    def score(query, documents):
        calls.append(list(documents))
        return [float(len(text)) for text in documents]

    cached = memoized(score, max_pairs=3)
    assert cached("q", ["a", "bb"]) == [1.0, 2.0]
    assert cached("q", ["bb", "ccc", "a"]) == [2.0, 3.0, 1.0]
    assert calls == [["a", "bb"], ["ccc"]]
    cached("q", ["dddd"])  # the least recently used pair, "bb", is dropped
    cached("q", ["a", "bb"])
    assert calls[-1] == ["bb"]


def test_model_aliases() -> None:
    assert model_name("minilm") == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert model_name("org/custom") == "org/custom"


def _span(path, start, end):
    return SimpleNamespace(path=path, start_line=start, end_line=end)


def test_first_ranks_finds_the_first_overlap_per_location() -> None:
    chunks = [_span("a.py", 1, 10), _span("b.py", 1, 50), _span("a.py", 40, 60)]
    locations = [
        Location(path="a.py", start_line=45, end_line=46),
        Location(path="b.py", start_line=20, end_line=30),
        Location(path="c.py", start_line=1, end_line=2),
    ]
    assert first_ranks(chunks, locations) == [3, 2, None]


def test_case_scores_recall_is_any_location_and_coverage_is_all() -> None:
    scores = case_scores([3, None], ks=(1, 3))
    assert scores["first_hit"] == 3
    assert scores["rr"] == pytest.approx(1 / 3)
    assert scores["recall@1"] == 0.0
    assert scores["recall@3"] == 1.0
    assert scores["coverage@3"] == 0.5


def test_summarize_averages_questions() -> None:
    rows = [
        {**case_scores([1], ks=(1,)), "ms": 10.0},
        {**case_scores([None], ks=(1,)), "ms": 30.0},
    ]
    summary = summarize(rows, ks=(1,))
    assert summary["recall@1"] == 0.5
    assert summary["mrr"] == 0.5
    assert summary["ms_p50"] == 20.0


def test_or_terms_drop_question_words() -> None:
    assert or_terms("Where is the --site parameter defined?") == [
        "site",
        "parameter",
        "defined",
    ]


def test_full_text_any_matches_a_chunk_without_every_word(db) -> None:
    source = _source(db)
    chunk = _chunk(db, source, "queue.py", "def drain(orders): flush(orders)")
    question = "Where does the queue flush pending orders?"

    def text_hits(match):
        result = _ask(db, source, question, retrieval_fts_match=match)
        return [row.chunk_id for row in result.traces if row.lexical_rank]

    assert text_hits("all") == []
    assert text_hits("any") == [chunk.id]


def test_or_terms_keep_non_latin_words() -> None:
    assert or_terms("Где обрабатываются заказы?") == ["где", "обрабатываются", "заказы"]


def test_retrieve_applies_the_configured_reranker(db, monkeypatch) -> None:
    source = _source(db)
    near = _chunk(db, source, "near.py", "def near(): pass", embedding=QUESTION_VECTOR)
    best = _chunk(db, source, "best.py", "def best(): return the winner")
    seen = []

    def scorer(query, documents):
        seen.append(query)
        return [1.0 if "winner" in text else 0.0 for text in documents]

    monkeypatch.setattr(app.ask, "cross_encoder", lambda name: scorer)

    plain = _ask(db, source, "Which function wins?")
    assert plain.spans[0].chunk_id == near.id

    reranked = _ask(db, source, "Which function wins?", retrieval_reranker="fake")
    assert reranked.spans[0].chunk_id == best.id
    assert seen == ["Which function wins?"]
    first = min(reranked.traces, key=lambda row: row.fused_rank)
    assert first.chunk_id == best.id
