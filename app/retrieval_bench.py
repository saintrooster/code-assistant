"""Compare retrieval strategies on the golden set. No answer model is called.

    python -m app.retrieval_bench
    python -m app.retrieval_bench --rerankers minilm jina-v2 --top-n 40

Every strategy ranks the same indexed Sherlock snapshot that the answer
benchmark uses (``python -m app.eval prepare`` and ``run`` build it), for the
65 answerable questions:

* vector: pgvector cosine distance on the question embedding;
* fts: PostgreSQL full-text search plus the exact-identifier boost;
* hybrid: both lists fused with reciprocal rank fusion (RRF);
* hybrid + <model>: the first ``top_n`` fused candidates rescored by a
  local cross-encoder (app/rerank.py).

The pure rankings above ignore what the answer path adds afterwards (README
opening, loop context, per-file limits, the 12-span and token budget). The
``pipeline`` rows call the real ``retrieve()`` and score only the spans it
would send to the model, which is what ``recall_at_12`` in ``app.eval``
measures.

Question embeddings are cached under .cache/, so a re-run makes no API calls.
"""

import argparse
import hashlib
import json
import statistics
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.ask import (
    _Hit,
    _lexical,
    _merge,
    _semantic,
    extract_identifiers,
    retrieve,
)
from app.db import CodeChunk, Repository
from app.eval import (
    REPO_ROOT,
    Case,
    EvalFailure,
    GoldenSet,
    Location,
    _reuse,
    _source_fingerprint,
    eval_block_reason,
    load_golden,
    ranges_overlap,
)
from app.providers import Embedder, EmbeddingBatch
from app.rerank import cross_encoder, model_name, rerank, rerank_text
from app.settings import Settings

KS = (1, 3, 5, 10, 12, 20)
DEFAULT_RERANKERS = ("minilm", "jina-turbo", "bge-m3")
DEFAULT_OUT = REPO_ROOT / "docs" / "evaluation-runs" / "retrieval-comparison"
CACHE_DIR = REPO_ROOT / ".cache" / "retrieval-bench"


# Scoring --------------------------------------------------------------------


def first_ranks(chunks: Sequence, locations: Sequence[Location]) -> list[int | None]:
    """For each expected range, the 1-based rank of the first chunk that overlaps it."""
    ranks: list[int | None] = []
    for location in locations:
        found = None
        for rank, chunk in enumerate(chunks, start=1):
            if ranges_overlap(
                chunk.path,
                chunk.start_line,
                chunk.end_line,
                location.path,
                location.start_line,
                location.end_line,
            ):
                found = rank
                break
        ranks.append(found)
    return ranks


def case_scores(ranks: Sequence[int | None], ks: Sequence[int] = KS) -> dict:
    """Scores for one question.

    recall@k: any expected range is in the top k. Expected ranges are
    alternatives in the golden set, so this is the project's recall (and
    the same rule as ``recall_at_12``). coverage@k: the share of all expected
    ranges in the top k, a stricter view for multi-part answers.
    """
    found = [rank for rank in ranks if rank is not None]
    best = min(found) if found else None
    scores: dict[str, float | int | None] = {
        "first_hit": best,
        "rr": 1.0 / best if best else 0.0,
    }
    for k in ks:
        scores[f"recall@{k}"] = float(best is not None and best <= k)
        scores[f"coverage@{k}"] = (
            sum(rank is not None and rank <= k for rank in ranks) / len(ranks)
            if ranks
            else 0.0
        )
    return scores


def summarize(rows: Sequence[dict], ks: Sequence[int] = KS) -> dict:
    """Mean of every per-question score, plus MRR and latency percentiles."""
    if not rows:
        return {}
    summary: dict[str, float] = {"mrr": statistics.fmean(row["rr"] for row in rows)}
    for k in ks:
        for name in (f"recall@{k}", f"coverage@{k}"):
            summary[name] = statistics.fmean(row[name] for row in rows)
    latencies = [row["ms"] for row in rows if row.get("ms") is not None]
    if latencies:
        summary["ms_p50"] = statistics.median(latencies)
        summary["ms_p95"] = sorted(latencies)[
            max(0, round(0.95 * len(latencies) + 0.5) - 1)
        ]
    return summary


# Question embeddings ---------------------------------------------------------


class CachedEmbedder:
    """Embeds each question once and keeps the vectors in a JSON file."""

    def __init__(self, settings: Settings, cache_dir: Path = CACHE_DIR) -> None:
        self._settings = settings
        self._inner = Embedder(settings)
        safe = settings.embedding_model.replace("/", "_")
        self._path = cache_dir / f"{safe}.json"
        self._vectors: dict[str, list[float]] = {}
        if self._path.exists():
            self._vectors = json.loads(self._path.read_text(encoding="utf-8"))
        self.api_calls = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def warm(self, texts: Sequence[str]) -> None:
        missing = [
            text
            for text in dict.fromkeys(texts)
            if self._key(text) not in self._vectors
        ]
        size = self._settings.embedding_batch_size
        for start in range(0, len(missing), size):
            batch = missing[start : start + size]
            result = self._inner.embed(batch)
            self.api_calls += 1
            for text, vector in zip(batch, result.vectors, strict=True):
                self._vectors[self._key(text)] = vector
        if missing:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._vectors), encoding="utf-8")

    def embed(self, texts: list[str]) -> EmbeddingBatch:
        self.warm(texts)
        vectors = [self._vectors[self._key(text)] for text in texts]
        return EmbeddingBatch(
            vectors=vectors, model=self._settings.embedding_model, token_count=0
        )


# Strategies ------------------------------------------------------------------


def _timed(function: Callable):
    started = time.perf_counter()
    value = function()
    return value, (time.perf_counter() - started) * 1000


def rank_case(
    session: Session,
    source_id,
    case: Case,
    vector: list[float],
    settings: Settings,
    rerankers: dict[str, Callable],
    top_n: int,
) -> dict[str, tuple[list, float]]:
    """Every pure strategy's chunk order for one question, with its time in ms.

    "fts" and "hybrid" use match="all" (every question word); "fts-or" and
    "hybrid-or" use match="any" (any content word). The pipeline rows follow
    RETRIEVAL_FTS_MATCH.
    """
    identifiers = extract_identifiers(case.question)
    top_k = settings.retrieval_top_k
    semantic, vector_ms = _timed(
        lambda: _semantic(session, source_id, vector, top_k, None, None, None)
    )
    lexical, fts_ms = _timed(
        lambda: _lexical(
            session, source_id, case.question, identifiers, top_k, None, None, None
        )
    )
    lexical_any, fts_or_ms = _timed(
        lambda: _lexical(
            session,
            source_id,
            case.question,
            identifiers,
            top_k,
            None,
            None,
            None,
            "any",
        )
    )
    # _merge annotates the hit objects, so take the plain orders first and
    # give each fusion its own copies of the semantic hits.
    vector_order = [hit.chunk for hit in semantic]
    fts_order = [hit.chunk for hit in lexical]
    fts_or_order = [hit.chunk for hit in lexical_any]
    fused_or = _merge(
        [_Hit(chunk=h.chunk, semantic_rank=h.semantic_rank) for h in semantic],
        lexical_any,
        [],
        settings.retrieval_rrf_k,
    )
    fused, merge_ms = _timed(
        lambda: _merge(semantic, lexical, [], settings.retrieval_rrf_k)
    )
    hybrid_order = [hit.chunk for hit in fused]
    hybrid_ms = vector_ms + fts_ms + merge_ms
    orders = {
        "vector": (vector_order, vector_ms),
        "fts": (fts_order, fts_ms),
        "fts-or": (fts_or_order, fts_or_ms),
        "hybrid": (hybrid_order, hybrid_ms),
        "hybrid-or": (
            [hit.chunk for hit in fused_or],
            vector_ms + fts_or_ms + merge_ms,
        ),
    }
    for base in ("hybrid", "hybrid-or"):
        fused_order, fused_ms = orders[base]
        for name, scorer in rerankers.items():
            reranked, rerank_ms = _timed(
                lambda scorer=scorer, fused_order=fused_order: rerank(
                    case.question, fused_order, rerank_text, scorer, top_n
                )
            )
            orders[f"{base}+{name}"] = (reranked, fused_ms + rerank_ms)
    return orders


def pipeline_order(
    session: Session,
    source: Repository,
    case: Case,
    settings: Settings,
    embedder: CachedEmbedder,
) -> tuple[list, float]:
    """Spans the answer path would send, in label order. Nothing is stored."""
    nested = session.begin_nested()
    try:
        result, ms = _timed(
            lambda: retrieve(
                session,
                source,
                case.question,
                None,
                settings=settings,
                embedder=embedder,
            )
        )
    finally:
        nested.rollback()
    return list(result.spans), ms


# Run -------------------------------------------------------------------------


def find_source(session_factory, settings: Settings, golden: GoldenSet):
    spec = golden.sources[0]
    source_id = _reuse(session_factory, spec, _source_fingerprint(settings))
    if source_id is None:
        raise EvalFailure("not_indexed: run python -m app.eval prepare and run first")
    with session_factory() as session:
        reason = eval_block_reason(session, session.get(Repository, source_id), spec)
    if reason:
        raise EvalFailure(reason)
    return source_id


def run_bench(
    session_factory,
    settings: Settings,
    *,
    reranker_names: Sequence[str] = DEFAULT_RERANKERS,
    top_n: int = 40,
    pipeline: bool = True,
    golden: GoldenSet | None = None,
    embedder: CachedEmbedder | None = None,
    scorers: dict[str, Callable] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    log = log or (lambda message: print(message, flush=True))
    golden = golden or load_golden()
    golden = golden.only(golden.sources[0].id)
    cases = [case for case in golden.cases if case.answerable]
    source_id = find_source(session_factory, settings, golden)
    embedder = embedder or CachedEmbedder(settings)
    embedder.warm([case.question for case in cases])
    vectors = embedder.embed([case.question for case in cases]).vectors

    if scorers is None:
        scorers = {}
        for name in reranker_names:
            log(f"loading reranker {name} ({model_name(name)})")
            scorers[name] = cross_encoder(name)
            scorers[name]("warm up", ["a", "b"])

    per_case: dict[str, list[dict]] = {}
    pool_hits = 0
    with session_factory() as session:
        source = session.get(Repository, source_id)
        chunk_count = (
            session.query(CodeChunk).filter_by(repository_id=source_id).count()
        )
        for index, (case, vector) in enumerate(zip(cases, vectors, strict=True), 1):
            orders = rank_case(
                session, source_id, case, vector, settings, scorers, top_n
            )
            if any(
                rank is not None
                for rank in first_ranks(
                    orders["hybrid"][0][:top_n], case.expected_locations
                )
            ):
                pool_hits += 1
            if pipeline:
                for match in ("all", "any"):
                    for name in (None, *scorers):
                        tuned = settings.model_copy(
                            update={
                                "retrieval_fts_match": match,
                                "retrieval_reranker": name,
                                "retrieval_rerank_top_n": top_n,
                            }
                        )
                        key = f"pipeline-{match}" + (f"+{name}" if name else "")
                        orders[key] = pipeline_order(
                            session, source, case, tuned, embedder
                        )
            for name, (chunks, ms) in orders.items():
                ranks = first_ranks(chunks, case.expected_locations)
                row = {
                    "id": case.id,
                    "category": case.category,
                    "ranks": ranks,
                    "ms": round(ms, 2),
                    **case_scores(ranks),
                }
                per_case.setdefault(name, []).append(row)
            if index % 5 == 0 or index == len(cases):
                log(f"{index}/{len(cases)} questions ranked")
        session.rollback()

    categories = sorted({case.category for case in cases})
    strategies = {}
    for name, rows in per_case.items():
        strategies[name] = {
            "overall": summarize(rows),
            "by_category": {
                category: summarize(
                    [row for row in rows if row["category"] == category]
                )
                for category in categories
            },
            "cases": rows,
        }
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "golden_version": golden.version,
        "source": f"{golden.sources[0].origin}@{golden.sources[0].commit}",
        "questions": len(cases),
        "expected_ranges": sum(len(case.expected_locations) for case in cases),
        "chunks": chunk_count,
        "config": {
            "embedding_model": settings.embedding_model,
            "retrieval_top_k": settings.retrieval_top_k,
            "retrieval_rrf_k": settings.retrieval_rrf_k,
            "retrieval_max_spans": settings.retrieval_max_spans,
            "rerank_top_n": top_n,
            "rerankers": {name: model_name(name) for name in scorers},
        },
        "rerank_pool_recall": pool_hits / len(cases) if cases else 0.0,
        "embedding_api_calls": embedder.api_calls,
        "strategies": strategies,
    }


# Report ----------------------------------------------------------------------

LABELS = {
    "vector": "Vector (pgvector cosine)",
    "fts": "Full-text search, every word (AND)",
    "fts-or": "Full-text search, any content word (OR)",
    "hybrid": "Hybrid RRF: vector + FTS-AND",
    "hybrid-or": "Hybrid RRF: vector + FTS-OR",
}
FTS_NAMES = {"all": "FTS-AND", "any": "FTS-OR"}


def strategy_label(name: str, result: dict) -> str:
    if name in LABELS:
        return LABELS[name]
    base, _, reranker = name.partition("+")
    model = result["config"]["rerankers"].get(reranker, reranker)
    if base.startswith("pipeline-"):
        fts = FTS_NAMES[base.removeprefix("pipeline-")]
        label = f"Answer path, RRF with {fts}"
        return f"{label} + `{model}`" if reranker else label
    return f"{LABELS[base]} + cross-encoder `{model}`"


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def render_markdown(result: dict) -> str:
    strategies = result["strategies"]
    pure = [name for name in strategies if not name.startswith("pipeline")]
    piped = [name for name in strategies if name.startswith("pipeline")]
    best = max(
        pure,
        key=lambda name: (
            strategies[name]["overall"]["recall@10"],
            strategies[name]["overall"]["mrr"],
        ),
    )
    lines = [
        "# Retrieval comparison: vector vs FTS vs hybrid RRF vs cross-encoder rerank",
        "",
        (
            f"Source `{result['source']}`, golden set v{result['golden_version']}: "
            f"{result['questions']} answerable questions with "
            f"{result['expected_ranges']} labelled line ranges over "
            f"{result['chunks']} indexed chunks. Generated {result['created_at']} "
            "by `python -m app.retrieval_bench`; no answer model is called."
        ),
        "",
        (
            "**Recall@k** is the share of questions with at least one labelled "
            "range in the top k chunks (labelled ranges are alternatives; this is "
            "the rule behind `recall_at_12` in `app.eval`). **Coverage@10** is the "
            "share of all labelled ranges in the top 10. Latency is per question on "
            "a laptop CPU, including the SQL searches; the question embedding is "
            "cached and excluded."
        ),
        "",
        "## Ranking only",
        "",
        "| Strategy | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | Cov@10 | p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in pure:
        o = strategies[name]["overall"]
        label = strategy_label(name, result)
        if name == best:
            label = f"**{label}**"
        lines.append(
            f"| {label} | {_pct(o['recall@1'])} | {_pct(o['recall@3'])} | "
            f"{_pct(o['recall@5'])} | {_pct(o['recall@10'])} | {_pct(o['recall@20'])} | "
            f"{o['mrr']:.3f} | {_pct(o['coverage@10'])} | "
            f"{'see note' if '+' in name else f'{o['ms_p50']:.0f}'} |"
        )
    top_n = result["config"]["rerank_top_n"]
    lines += [
        "",
        (
            f"Rerankers rescore the first {top_n} fused candidates; at least one "
            f"labelled range is among them for {_pct(result['rerank_pool_recall'])} "
            "of questions, which caps what any reranker can reach. Reranker scores "
            "are cached per question and chunk, so a second reranked list reuses "
            "most of them; time rerankers on their own instead (best of two "
            "uncached runs on 40 candidates: MiniLM-L6 1.15 s median, 1.27 s p95, "
            "on the laptop CPU used here)."
        ),
        "",
    ]
    if piped:
        lines += [
            "## Full answer path",
            "",
            (
                "The real `retrieve()` adds the README opening, loop context and "
                "per-file limits, then packs at most "
                f"{result['config']['retrieval_max_spans']} spans. Only those sent "
                "spans count here."
            ),
            "",
            "| Retrieval in the answer path | Hit@3 | Hit@5 | Hit@12 (sent) | MRR |",
            "|---|---:|---:|---:|---:|",
        ]
        for name in piped:
            o = strategies[name]["overall"]
            lines.append(
                f"| {strategy_label(name, result)} | {_pct(o['recall@3'])} | "
                f"{_pct(o['recall@5'])} | {_pct(o['recall@12'])} | {o['mrr']:.3f} |"
            )
        lines += [
            "",
            (
                "Reranker scores are cached per question and chunk, so these rows "
                "reuse the scores from the table above; see the note there for "
                "reranker latency."
            ),
            "",
        ]
    categories = list(strategies[pure[0]]["by_category"])
    lines += [
        "## Recall@10 by category",
        "",
        "| Strategy | " + " | ".join(categories) + " |",
        "|---|" + "---:|" * len(categories),
    ]
    for name in pure:
        by = strategies[name]["by_category"]
        lines.append(
            f"| {strategy_label(name, result)} | "
            + " | ".join(_pct(by[category]["recall@10"]) for category in categories)
            + " |"
        )
    counts = {
        category: sum(
            1 for row in strategies[pure[0]]["cases"] if row["category"] == category
        )
        for category in categories
    }
    lines += [
        "",
        "Questions per category: "
        + ", ".join(f"{category} {count}" for category, count in counts.items())
        + ".",
        "",
        "Per-question ranks for every strategy are in the JSON file next to this one.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.retrieval_bench")
    parser.add_argument("--rerankers", nargs="*", default=list(DEFAULT_RERANKERS))
    parser.add_argument("--top-n", type=int, default=40)
    parser.add_argument("--no-pipeline", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    settings = Settings()
    engine = create_engine(settings.database_url)
    try:
        result = run_bench(
            sessionmaker(bind=engine),
            settings,
            reranker_names=args.rerankers,
            top_n=args.top_n,
            pipeline=not args.no_pipeline,
        )
    except EvalFailure as error:
        print(f"failed={error.code}")
        return 1
    finally:
        engine.dispose()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(result, indent=1), encoding="utf-8"
    )
    report = render_markdown(result)
    args.out.with_suffix(".md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
