"""Entry point for the analyzer service."""

from __future__ import annotations

import logging
import os
import signal
import sys
import time
from datetime import UTC, datetime

from analyzer.classifier import classify_sources, train_isolation_forest
from analyzer.config import Config
from analyzer.db import Observation, check_connection, make_session
from analyzer.statistical import detect_statistical_anomalies

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("analyzer")

_shutdown = False


def _handle_signal(signum: int, frame: object) -> None:
    global _shutdown
    log.info("Received signal %d, shutting down gracefully", signum)
    _shutdown = True


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    config = Config()
    worker_id = f"analyzer-{os.getpid()}"

    log.info("RomanEcho Analyzer starting (worker=%s)", worker_id)

    if not check_connection(config):
        log.error("Cannot connect to database, exiting")
        sys.exit(1)

    Session = make_session(config)
    log.info("Connected to database")

    while not _shutdown:
        analyzed = 0
        try:
            with Session() as session:
                observations = (
                    session.query(Observation)
                    .filter(Observation.status == "processed")
                    .all()
                )

                for obs in observations:
                    if _shutdown:
                        break

                    stat_count = detect_statistical_anomalies(session, config, obs.id)
                    if_count = train_isolation_forest(session, config, obs.id)
                    classify_sources(session, config, obs.id)

                    obs.status = "analyzed"
                    obs.updated_at = datetime.now(UTC)
                    session.commit()
                    analyzed += 1

                    log.info(
                        "Observation %d: %d stat + %d IF anomalies",
                        obs.id,
                        stat_count,
                        if_count,
                    )

        except Exception:
            log.exception("Analysis cycle failed")

        if analyzed > 0:
            log.info("Analyzed %d observations this cycle", analyzed)

        if not _shutdown:
            for _ in range(config.poll_interval):
                if _shutdown:
                    break
                time.sleep(1)

    log.info("Analyzer shut down cleanly")


if __name__ == "__main__":
    main()
