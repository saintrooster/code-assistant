"""Optional second-stage ranking with a local cross-encoder.

Hybrid search (pgvector + full-text, fused with RRF) scores the question and a
chunk independently. A cross-encoder reads them together and returns one
relevance score per pair, which is slower but sees word order and context.
Only the first ``top_n`` fused candidates are rescored; the rest keep their
fused order behind them, so a reranker can promote a chunk but never drop one
from the candidate list.

The model runs on the CPU through ONNX Runtime (``fastembed``), downloads
once into the local cache, and needs no API key.
"""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Protocol, TypeVar

T = TypeVar("T")

# Cross-encoders read at most 512 tokens per pair. The path and symbol come
# first, so a long chunk loses its tail, not the name that identifies it.
RERANK_MAX_CHARS = 2_000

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


@lru_cache(maxsize=4)
def cross_encoder(name: str) -> Scorer:
    """Load a fastembed cross-encoder once per process."""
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
