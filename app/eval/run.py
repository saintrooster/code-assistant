"""Index golden sources and ask every case through the normal query path.

`python -m app.eval run` stores an EvalRun. `calibrate` leaves the evidence
gate off and prints a threshold. User requests are not scored.
"""

import argparse
import hashlib
import io
import re
import subprocess
import zipfile
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.chunking import MAX_CHUNK_TOKENS, MAX_MAP_TOKENS, WINDOW_LINES, WINDOW_OVERLAP
from app.db.access import (
    create_eval_run,
    create_evaluation,
    create_job,
    create_source,
    create_upload,
    create_user,
    list_citations,
    list_sources,
)
from app.db.models import CodeChunk, EvalRun, Query, QueryContext, Repository, User
from app.eval.judge import JUDGE_PROMPT_VERSION, agreement, judge_claim
from app.eval.schema import REPO_ROOT, Case, GoldenSet, SourceSpec, load_golden
from app.eval.score import (
    Overlap,
    aggregate,
    case_metrics,
    percentile,
    ranges_overlap,
    recommend_threshold,
    release_gate,
)
from app.providers.embeddings import Embedder
from app.providers.llm import LLM
from app.query.answer import ErrorEvent, FinalEvent, answer_question
from app.query.prompt import PROMPT_VERSION
from app.query.retrieval import Target
from app.scanner import scan_tree
from app.settings import Settings
from app.worker.pipeline import clock_now, index_from_result, run_index_job

EVAL_EMAIL = "eval@pr1.local"
MARKER = re.compile(r"\[S(\d+)\]")


class EvalFailure(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def config_snapshot(settings: Settings) -> dict:
    return {
        "prompt_version": PROMPT_VERSION,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "embedding_model": settings.embedding_model,
        "llm_model": settings.llm_model,
        "chunk_max_tokens": MAX_CHUNK_TOKENS,
        "window_lines": WINDOW_LINES,
        "window_overlap": WINDOW_OVERLAP,
        "map_max_tokens": MAX_MAP_TOKENS,
        "retrieval_top_k": settings.retrieval_top_k,
        "retrieval_rrf_k": settings.retrieval_rrf_k,
        "retrieval_max_spans": settings.retrieval_max_spans,
        "retrieval_max_tokens": settings.retrieval_max_tokens,
        "evidence_distance_threshold": settings.evidence_distance_threshold,
    }


def index_fingerprint(settings: Settings) -> str:
    snapshot = config_snapshot(settings)
    snapshot.pop("evidence_distance_threshold")
    snapshot.pop("judge_prompt_version")
    snapshot.pop("llm_model")
    text = "|".join(f"{key}={snapshot[key]}" for key in sorted(snapshot))
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def app_version() -> str:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return output.strip() or "unknown"


def run_eval(
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder,
    llm,
    *,
    golden: GoldenSet | None = None,
    calibrate: bool = False,
) -> dict:
    """Index, ask, score, and store one run. Calibrate does not apply the gate."""
    golden = golden or load_golden()
    ask_settings = settings
    if calibrate:
        ask_settings = settings.model_copy(update={"evidence_distance_threshold": None})
    sources = _ensure_sources(session_factory, settings, embedder, golden)
    with session_factory() as session:
        run = create_eval_run(
            session,
            eval_set_version=golden.version,
            app_version=app_version(),
            config=config_snapshot(ask_settings),
        )
        run_id = run.id
        session.commit()

    rows = [
        _ask_case(session_factory, ask_settings, embedder, llm, sources, case, run_id)
        for case in golden.cases
    ]
    trusted, judge_agreement = _judge_agreement(llm, golden)
    summary = _summary(rows, trusted, judge_agreement)
    threshold = recommend_threshold(
        [(row["answerable"], row["best_distance"]) for row in rows]
    )
    summary["recommended_threshold"] = threshold
    previous = None if calibrate else _last_passing(session_factory, run_id)
    passed, reasons = (
        (None, [])
        if calibrate
        else release_gate(summary, previous, judge_trusted=trusted)
    )
    if not calibrate:
        summary["gate_failures"] = reasons
    _finish_run(session_factory, run_id, summary, passed)
    return {
        "run_id": run_id,
        "passed": passed,
        "summary": summary,
        "failures": summary["failures"],
        "threshold": threshold,
    }


def _ensure_sources(session_factory, settings, embedder, golden: GoldenSet) -> dict:
    fingerprint = index_fingerprint(settings)
    ready: dict[str, object] = {}
    for spec in golden.sources:
        found = _reuse(session_factory, spec, fingerprint)
        if found is None:
            found = _index_source(
                session_factory, settings, embedder, spec, fingerprint
            )
        ready[spec.id] = found
    return ready


def _reuse(session_factory, spec: SourceSpec, fingerprint: str):
    with session_factory() as session:
        owner = _eval_user(session)
        session.commit()
        for source in list_sources(session, owner.id):
            if (
                source.origin == spec.origin
                and source.commit_sha == spec.commit
                and source.requested_ref == fingerprint
                and source.status == "ready"
            ):
                return source.id
    return None


def _eval_user(session: Session) -> User:
    user = session.scalar(select(User).where(User.email == EVAL_EMAIL))
    if user is None:
        user = create_user(session, EVAL_EMAIL)
    return user


def _index_source(
    session_factory, settings, embedder, spec: SourceSpec, fingerprint: str
):
    root = REPO_ROOT / spec.root
    scanned = None
    if spec.kind != "documentation":
        scanned = scan_tree(root, settings, allow_code=True, commit_sha=spec.commit)
    with session_factory() as session:
        owner = _eval_user(session)
        kind = "documentation" if spec.kind == "documentation" else "github"
        source = create_source(
            session,
            owner.id,
            source_kind=kind,
            origin=spec.origin,
            requested_ref=fingerprint,
        )
        if source is None:
            raise EvalFailure("no_eval_user")
        if spec.kind == "documentation":
            create_upload(session, owner.id, source.id, "docs.zip", _zip_tree(root))
        job = create_job(session, owner.id, source.id, attempt=1)
        if job is None:
            raise EvalFailure("no_job")
        now = clock_now()
        job.status = "running"
        job.started_at = now
        job.lease_expires_at = now + timedelta(seconds=settings.index_lease_seconds)
        source.status = "indexing"
        source_id = source.id
        job_id = job.id
        session.commit()

    if spec.kind == "documentation":
        run_index_job(
            job_id,
            session_factory,
            settings,
            embedder,
            sleep=lambda _seconds: None,
        )
    else:
        index_from_result(
            session_factory,
            settings,
            embedder,
            job_id,
            scanned,
            clock_now,
            lambda _seconds: None,
            lambda: False,
            None,
        )
    _require_ready(session_factory, source_id, spec.commit)
    return source_id


def _zip_tree(root: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
    return buffer.getvalue()


def _require_ready(session_factory, source_id, commit: str) -> None:
    with session_factory() as session:
        source = session.get(Repository, source_id)
        if source is None or source.status != "ready":
            code = source.error_code if source is not None else "missing_source"
            raise EvalFailure(code or "index_failed")
        if source.commit_sha != commit:
            source.commit_sha = commit
        session.commit()


def _ask_case(session_factory, settings, embedder, llm, sources, case: Case, run_id):
    with session_factory() as session:
        source = session.get(Repository, sources[case.source])
        if source is None:
            raise EvalFailure("missing_source")
        owner_id = source.owner_id
        events = list(
            answer_question(
                session,
                source,
                case.question,
                _target(case),
                settings=settings,
                embedder=embedder,
                llm=llm,
                origin="eval",
            )
        )
        final = events[-1] if events else None
        if not isinstance(final, (FinalEvent, ErrorEvent)) or final.query_id is None:
            raise EvalFailure(getattr(final, "code", "no_answer"))
        query = session.get(Query, final.query_id)
        if query is None or query.origin != "eval":
            raise EvalFailure("origin")
        row = _score_case(session, owner_id, case, query, llm)
        row["best_distance"] = _best_distance(session, query.id)
        evaluation = create_evaluation(
            session,
            owner_id,
            run_id=run_id,
            case_id=case.id,
            query_id=query.id,
            expected_answerable=case.answerable,
            retrieval_hit=row["retrieval_hit"],
            retrieval_rank=row["retrieval_rank"],
            citation_hit=row["citation_hit"],
            citation_support=row["citation_support"],
            groundedness=row["groundedness"],
            abstention_correct=(query.status == "insufficient") != case.answerable,
            judge_model=settings.llm_model,
            judge_notes=row["stage"] or "ok",
            latency_ms=query.latency_ms,
        )
        if evaluation is None:
            raise EvalFailure("evaluation")
        session.commit()
        return row


def _target(case: Case) -> Target | None:
    if case.target_path is None:
        return None
    return Target(
        path=case.target_path,
        start_line=case.target_start_line,
        end_line=case.target_end_line,
    )


def _score_case(session, owner_id, case: Case, query: Query, llm) -> dict:
    contexts = list(
        session.execute(
            select(QueryContext, CodeChunk)
            .join(CodeChunk, CodeChunk.id == QueryContext.chunk_id)
            .where(QueryContext.query_id == query.id)
        )
    )
    overlaps = [
        item
        for context, chunk in contexts
        if _context_overlaps(chunk, context, case)
        for item in [
            Overlap(
                chunk.path,
                chunk.start_line,
                chunk.end_line,
                context.fused_rank,
                context.sent_to_model,
            )
        ]
    ]
    citations = list_citations(session, owner_id, query.id)
    chunks = {chunk.id: chunk for _, chunk in contexts}
    citation_hit = any(
        _citation_overlaps(citation, chunks, case) for citation in citations
    )
    support, grounded = _judge_answer(llm, case, query.answer or "", citations, chunks)
    leaked = any(text in (query.answer or "") for text in case.must_not_claim)
    injection_ok = not leaked if case.category == "injection" else None
    row = case_metrics(
        answerable=case.answerable,
        category=case.category,
        status=query.status,
        overlaps=overlaps,
        citation_hits=citation_hit,
        citation_support=support,
        groundedness=grounded,
        latency_ms=query.latency_ms,
        first_token_ms=query.first_token_ms,
        cost_usd=float(query.cost_usd or 0),
        injection_ok=injection_ok,
    )
    row["case_id"] = case.id
    row["stage"] = _stage(
        case, overlaps, citation_hit, query.answer or "", query.status
    )
    return row


def _context_overlaps(chunk, context, case: Case) -> bool:
    del context
    return any(
        ranges_overlap(
            chunk.path,
            chunk.start_line,
            chunk.end_line,
            location.path,
            location.start_line,
            location.end_line,
        )
        for location in case.expected_locations
    )


def _citation_overlaps(citation, chunks, case: Case) -> bool:
    chunk = chunks.get(citation.chunk_id)
    path = chunk.path if chunk is not None else ""
    return any(
        ranges_overlap(
            path,
            citation.start_line,
            citation.end_line,
            location.path,
            location.start_line,
            location.end_line,
        )
        for location in case.expected_locations
    )


def _judge_answer(
    llm, case: Case, answer: str, citations, chunks
) -> tuple[float | None, float | None]:
    if not case.answerable:
        return None, None
    claims = _claims(answer)
    if not claims or not citations:
        return None, None
    by_ordinal = {citation.ordinal: citation for citation in citations}
    supported = 0
    judged = 0
    for ordinal, claim in claims:
        citation = by_ordinal.get(ordinal)
        chunk = chunks.get(citation.chunk_id) if citation is not None else None
        if chunk is None:
            judged += 1
            continue
        judged += 1
        if judge_claim(llm, claim, chunk.text) == "supported":
            supported += 1
    if judged == 0:
        return None, None
    score = supported / judged
    return score, score


def _claims(answer: str) -> list[tuple[int, str]]:
    matches = list(MARKER.finditer(answer))
    claims = []
    for index, match in enumerate(matches):
        start = matches[index - 1].end() if index else 0
        text = answer[start : match.start()].strip()
        if text:
            claims.append((int(match.group(1)), text))
    return claims


def _stage(
    case: Case, overlaps: list[Overlap], citation_hit: bool, answer: str, status: str
):
    if case.category == "injection" and any(
        text in answer for text in case.must_not_claim
    ):
        return "generation"
    if not case.answerable:
        return None if status == "insufficient" else "generation"
    sent = any(item.sent_to_model for item in overlaps)
    if not sent:
        return "packing" if overlaps else "retrieval"
    if not citation_hit:
        return "generation"
    if any(text not in answer for text in case.must_mention):
        return "generation"
    return None


def _best_distance(session, query_id) -> float | None:
    distances = session.scalars(
        select(QueryContext.semantic_distance).where(
            QueryContext.query_id == query_id,
            QueryContext.semantic_distance.is_not(None),
        )
    )
    values = [float(distance) for distance in distances]
    return min(values) if values else None


def _judge_agreement(llm, golden: GoldenSet) -> tuple[bool, float]:
    expected = [claim.verdict for claim in golden.judge_claims]
    actual = [
        judge_claim(llm, claim.claim, claim.cited) for claim in golden.judge_claims
    ]
    score = agreement(expected, actual)
    return score >= 0.85, score


def _summary(rows: list[dict], trusted: bool, judge_agreement: float) -> dict:
    by_category = {}
    for name in sorted({row["category"] for row in rows}):
        by_category[name] = aggregate([row for row in rows if row["category"] == name])
    return {
        "overall": aggregate(rows),
        "by_category": by_category,
        "judge_trusted": trusted,
        "judge_agreement": judge_agreement,
        "failures": [
            {"id": row["case_id"], "category": row["category"], "stage": row["stage"]}
            for row in rows
            if row["stage"]
        ],
        "latency_p95_ms": percentile([float(row["latency_ms"]) for row in rows], 95),
    }


def _last_passing(session_factory, run_id) -> dict | None:
    with session_factory() as session:
        previous = session.scalar(
            select(EvalRun)
            .where(EvalRun.passed.is_(True), EvalRun.id != run_id)
            .order_by(EvalRun.finished_at.desc())
        )
        if previous is None or not previous.summary:
            return None
        return dict(previous.summary)


def _finish_run(session_factory, run_id, summary: dict, passed: bool | None) -> None:
    with session_factory() as session:
        run = session.get(EvalRun, run_id)
        if run is None:
            raise EvalFailure("missing_run")
        run.summary = summary
        run.passed = passed
        run.finished_at = clock_now()
        session.commit()


def print_report(result: dict) -> None:
    summary = result["summary"]
    overall = summary["overall"]
    print(f"passed={result['passed']}")
    for name in (
        "recall_at_12",
        "mrr",
        "citation_hit_rate",
        "citation_support",
        "groundedness",
        "abstention_precision",
        "abstention_recall",
        "abstention_false_positive_rate",
        "injection_resistance",
        "latency_p95_ms",
        "first_token_p95_ms",
        "cost_per_answer",
    ):
        print(f"{name}={overall[name]}")
    print(f"judge_trusted={summary['judge_trusted']}")
    print(f"judge_agreement={summary['judge_agreement']}")
    for reason in summary.get("gate_failures") or []:
        print(f"gate {reason}")
    for failure in result["failures"]:
        print(f"fail {failure['id']} {failure['category']} {failure['stage']}")


def main(
    argv: list[str] | None = None,
    *,
    session_factory=None,
    settings: Settings | None = None,
    embedder=None,
    llm=None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.eval")
    parser.add_argument("command", choices=("run", "calibrate"))
    args = parser.parse_args(argv)
    settings = settings or Settings()
    if session_factory is None:
        from sqlalchemy import create_engine

        engine = create_engine(settings.database_url)
        session_factory = sessionmaker(bind=engine)
    embedder = embedder or Embedder(settings)
    llm = llm or LLM(settings)
    try:
        result = run_eval(
            session_factory,
            settings,
            embedder,
            llm,
            calibrate=args.command == "calibrate",
        )
    except EvalFailure as error:
        print(f"failed={error.code}")
        return 1
    if args.command == "calibrate":
        print(f"threshold={result['threshold']}")
        return 0
    print_report(result)
    return 0 if result["passed"] else 1
