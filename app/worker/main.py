"""Run the indexing loop and the reaper until interrupted.

python -m app.worker
"""

import signal
import threading
import time
from collections.abc import Callable
from datetime import timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.providers.embeddings import Embedder
from app.settings import Settings
from app.worker.pipeline import (
    EmbedderLike,
    claim_next_job,
    clock_now,
    reap_expired,
    run_index_job,
)


def serve(
    settings: Settings,
    session_factory: Callable[[], Session],
    embedder: EmbedderLike,
    stop: threading.Event,
    *,
    clock: Callable = clock_now,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 0.5,
) -> None:
    """Claim queued jobs and reap expired leases until `stop` is set."""
    next_reap = clock()
    while not stop.is_set():
        if clock() >= next_reap:
            with session_factory() as session:
                reap_expired(session, settings, clock)
                session.commit()
            next_reap = clock() + timedelta(seconds=settings.reaper_interval_seconds)
        if stop.is_set():
            return
        with session_factory() as session:
            job_id = claim_next_job(session, settings, clock)
            session.commit()
        if job_id is None:
            if stop.wait(poll_seconds):
                return
            continue
        run_index_job(
            job_id,
            session_factory,
            settings,
            embedder,
            clock=clock,
            sleep=sleep,
            stop=stop.is_set,
        )


def main() -> int:
    stop = threading.Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    settings = Settings()
    engine = create_engine(settings.database_url)
    factory = sessionmaker(bind=engine)
    try:
        serve(settings, factory, Embedder(settings), stop)
    except KeyboardInterrupt:
        stop.set()
    finally:
        engine.dispose()
    return 0
