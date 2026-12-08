"""Optional second-stage ranking with a local cross-encoder.

Hybrid search (pgvector + full-text, fused with RRF) scores the question and a
chunk independently. A cross-encoder reads them together and returns one
relevance score per pair, which is slower but sees word order and context.
Only the first ``top_n`` fused candidates are rescored; the rest keep their
fused order behind them, so a reranker can promote a chunk but never drop one
from the candidate list.

The model runs on the CPU through ONNX Runtime (``fastembed``), downloads
once into the local cache, and needs no API key. A directory path instead of a
model name loads a local ONNX export (``model.onnx`` and ``tokenizer.json``),
such as a reranker fine-tuned with ``training/train_reranker.py``.
"""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, TypeVar

T = TypeVar("T")

# Cross-encoders read at most 512 tokens per pair. The path and symbol come
# first, so a long chunk loses its tail, not the name that identifies it.
RERANK_MAX_CHARS = 2_000
# Token limit of a local cross-encoder; the same limit the model is trained with.
LOCAL_MAX_TOKENS = 512
REPO_ROOT = Path(__file__).resolve().parents[1]

RERANKER_ALIASES = {
    "minilm": "Xenova/ms-marco-MiniLM-L-6-v2",
    "minilm-l12": "Xenova/ms-marco-MiniLM-L-12-v2",
    "bge": "BAAI/bge-reranker-base",
    "bge-m3": "BAAI/bge-reranker-v2-m3-int8",
    "jina-turbo": "jinaai/jina-reranker-v1-turbo-en",
    "jina-v2": "jinaai/jina-reranker-v2-base-multilingual",
}


class Scorer(Protocol):
    def __call__(self, query: str, documents: list[str]) -> list[float]: ...


class RerankerError(Exception):
    """The reranker model could not be loaded."""


def model_name(name: str) -> str:
    """A short alias or a full fastembed model name."""
    return RERANKER_ALIASES.get(name, name)


def rerank_text(chunk) -> str:
    """What the cross-encoder reads for one chunk."""
    title = chunk.symbol_name or chunk.section_title or ""
    head = f"{chunk.path} {title}".strip()
    return f"{head}\n{chunk.text[:RERANK_MAX_CHARS]}"


def rerank(
    question: str,
    items: Sequence[T],
    text_of: Callable[[T], str],
    score: Scorer,
    top_n: int,
) -> list[T]:
    """Reorder the first ``top_n`` items by cross-encoder score.

    Ties keep the incoming order, so equal scores never shuffle the list.
    """
    head = list(items[:top_n])
    tail = list(items[top_n:])
    if len(head) < 2:
        return head + tail
    scores = score(question, [text_of(item) for item in head])
    if len(scores) != len(head):
        raise RerankerError("the reranker returned a different number of scores")
    order = sorted(range(len(head)), key=lambda index: (-scores[index], index))
    return [head[index] for index in order] + tail


class LocalCrossEncoder:
    """Scores (query, document) pairs with an exported ONNX cross-encoder."""

    def __init__(self, tokenizer: Any, session: Any, batch_size: int = 16) -> None:
        self._tokenizer = tokenizer
        self._session = session
        self._batch_size = batch_size
        self._inputs = {item.name for item in session.get_inputs()}

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        import numpy as np

        scores: list[float] = []
        for start in range(0, len(documents), self._batch_size):
            batch = documents[start : start + self._batch_size]
            encodings = self._tokenizer.encode_batch([(query, doc) for doc in batch])
            columns = {
                "input_ids": [e.ids for e in encodings],
                "attention_mask": [e.attention_mask for e in encodings],
                "token_type_ids": [e.type_ids for e in encodings],
            }
            feed = {
                name: np.array(rows, dtype=np.int64)
                for name, rows in columns.items()
                if name in self._inputs
            }
            logits = self._session.run(None, feed)[0]
            scores.extend(float(row[0]) for row in logits)
        return scores


def open_tokenizer(path: Path) -> Any:
    """A fast tokenizer that truncates and pads pairs as in training."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=LOCAL_MAX_TOKENS)
    tokenizer.enable_padding()
    return tokenizer


def load_local_cross_encoder(path: Path) -> LocalCrossEncoder:
    """Load ``model.onnx`` and ``tokenizer.json`` from one directory."""
    for required in ("model.onnx", "tokenizer.json"):
        if not (path / required).is_file():
            raise RerankerError(f"{path} has no {required}")
    try:
        import onnxruntime

        session = onnxruntime.InferenceSession(
            str(path / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        tokenizer = open_tokenizer(path / "tokenizer.json")
    except Exception as error:
        raise RerankerError(f"cannot load reranker {path}: {error}") from error
    return LocalCrossEncoder(tokenizer, session)


def local_model_dir(name: str) -> Path | None:
    """A model directory, relative to the working directory or the repository."""
    path = Path(name)
    candidates = [path] if path.is_absolute() else [path, REPO_ROOT / path]
    return next((candidate for candidate in candidates if candidate.is_dir()), None)


@lru_cache(maxsize=4)
def cross_encoder(name: str) -> Scorer:
    """Load a fastembed cross-encoder, or a local ONNX directory, once per process."""
    local = local_model_dir(name)
    if local is not None:
        return memoized(load_local_cross_encoder(local))
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as error:  # pragma: no cover - depends on the install
        raise RerankerError(
            "reranking needs the fastembed package: pip install fastembed"
        ) from error
    try:
        model = TextCrossEncoder(model_name=model_name(name))
    except Exception as error:
        raise RerankerError(f"cannot load reranker {name!r}: {error}") from error

    return memoized(
        lambda query, documents: [
            float(value) for value in model.rerank(query, documents, batch_size=16)
        ]
    )


SCORE_CACHE_PAIRS = 50_000


def memoized(score: Scorer, max_pairs: int = SCORE_CACHE_PAIRS) -> Scorer:
    """Remember recent (question, chunk text) scores, oldest dropped first.

    A follow-up or repeated question rescoring the same chunks then costs
    nothing; only unseen pairs go to the model, in one batch.
    """
    cache: OrderedDict[tuple[str, str], float] = OrderedDict()

    def cached(query: str, documents: list[str]) -> list[float]:
        missing = list(
            dict.fromkeys(text for text in documents if (query, text) not in cache)
        )
        if missing:
            fresh = score(query, missing)
            if len(fresh) != len(missing):
                raise RerankerError(
                    "the reranker returned a different number of scores"
                )
            cache.update(zip(((query, text) for text in missing), fresh, strict=True))
        values = []
        for text in documents:
            cache.move_to_end((query, text))
            values.append(cache[(query, text)])
        while len(cache) > max_pairs:
            cache.popitem(last=False)
        return values

    return cached
