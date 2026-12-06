"""Cross-encoder reranking and the retrieval comparison metrics."""

from types import SimpleNamespace

import pytest

import app.ask
import app.rerank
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


# Local ONNX cross-encoder ----------------------------------------------------


class _Encoding:
    def __init__(self, length: int) -> None:
        self.ids = [1] * length
        self.attention_mask = [1] * length
        self.type_ids = [0] * length


class _FakeTokenizer:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def encode_batch(self, pairs):
        self.pairs.extend(pairs)
        return [_Encoding(3) for _ in pairs]


class _FakeSession:
    def __init__(self, inputs=("input_ids", "attention_mask"), logits=None) -> None:
        self._inputs = [SimpleNamespace(name=name) for name in inputs]
        self._logits = logits
        self.calls = 0
        self.last_feed: dict = {}

    def get_inputs(self):
        return self._inputs

    def run(self, outputs, feed):
        import numpy as np

        self.calls += 1
        self.last_feed = feed
        size = len(feed["input_ids"])
        if self._logits is not None:
            return [np.array(self._logits[:size], dtype=np.float32)]
        return [np.zeros((size, 1), dtype=np.float32)]


def test_local_encoder_feeds_only_declared_inputs_and_flattens_logits() -> None:
    from app.rerank import LocalCrossEncoder

    tokenizer = _FakeTokenizer()
    session = _FakeSession(logits=[[1.5], [-0.5]])
    scorer = LocalCrossEncoder(tokenizer, session)
    assert scorer("q", ["a", "b"]) == [1.5, -0.5]
    assert set(session.last_feed) == {"input_ids", "attention_mask"}
    assert session.last_feed["input_ids"].dtype.name == "int64"
    assert tokenizer.pairs == [("q", "a"), ("q", "b")]


def test_local_encoder_batches_by_batch_size() -> None:
    from app.rerank import LocalCrossEncoder

    session = _FakeSession()
    scorer = LocalCrossEncoder(_FakeTokenizer(), session, batch_size=2)
    assert len(scorer("q", ["a", "b", "c"])) == 3
    assert session.calls == 2


def test_load_local_requires_model_and_tokenizer(tmp_path) -> None:
    from app.rerank import load_local_cross_encoder

    (tmp_path / "model.onnx").write_bytes(b"")
    with pytest.raises(RerankerError, match="tokenizer.json"):
        load_local_cross_encoder(tmp_path)
    (tmp_path / "model.onnx").unlink()
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(RerankerError, match="model.onnx"):
        load_local_cross_encoder(tmp_path)


def test_local_tokenizer_truncates_pairs_to_512_tokens(tmp_path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from app.rerank import open_tokenizer

    tiny = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "x": 2}, unk_token="[UNK]"))
    tiny.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer.json"
    tiny.save(str(path))
    tokenizer = open_tokenizer(path)
    assert tokenizer.truncation["max_length"] == 512
    [encoding] = tokenizer.encode_batch([("x " * 10, "x " * 2000)])
    assert len(encoding.ids) == 512


def test_cross_encoder_uses_local_loader_for_a_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        app.rerank, "load_local_cross_encoder", lambda path: lambda q, d: [0.0] * len(d)
    )
    assert app.rerank.cross_encoder(str(tmp_path))("q", ["x"]) == [0.0]


def test_relative_model_dir_resolves_from_the_repo_root(tmp_path, monkeypatch) -> None:
    root = tmp_path / "root"
    (root / "models" / "tuned").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(app.rerank, "REPO_ROOT", root)
    loaded = []
    monkeypatch.setattr(
        app.rerank,
        "load_local_cross_encoder",
        lambda path: loaded.append(path) or (lambda q, d: [0.0] * len(d)),
    )
    app.rerank.cross_encoder("models/tuned")("q", ["x"])
    assert loaded == [root / "models" / "tuned"]
