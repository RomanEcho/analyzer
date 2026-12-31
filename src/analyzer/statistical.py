"""Statistical anomaly detection on photometric measurements."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

from analyzer.db import Anomaly, Source

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from analyzer.config import Config

log = logging.getLogger("analyzer.statistical")


def detect_statistical_anomalies(
    session: Session, config: Config, observation_id: int
) -> int:
    """Find sources with anomalous flux/magnitude within one observation.

    Uses robust z-scores (median absolute deviation) to flag outliers
    in flux, sharpness, and roundness. Returns number of anomalies found.
    """
    sources = (
        session.query(Source).filter(Source.observation_id == observation_id).all()
    )

    if len(sources) < config.min_sources_per_obs:
        log.info(
            "Observation %d has only %d sources (min %d), skipping",
            observation_id,
            len(sources),
            config.min_sources_per_obs,
        )
        return 0

    fluxes = np.array([s.flux for s in sources])
    sharpnesses = np.array([s.sharpness for s in sources])
    roundnesses = np.array([s.roundness for s in sources])

    anomaly_count = 0

    for metric_name, values in [
        ("flux_outlier", fluxes),
        ("sharpness_outlier", sharpnesses),
        ("roundness_outlier", roundnesses),
    ]:
        outlier_indices = _find_mad_outliers(values, config.sigma_threshold)

        for idx in outlier_indices:
            src = sources[idx]
            median_val = float(np.median(values))
            mad_val = float(stats.median_abs_deviation(values, scale="normal"))
            z_score = (values[idx] - median_val) / mad_val if mad_val > 0 else 0

            existing = (
                session.query(Anomaly)
                .filter(
                    Anomaly.source_id == src.id,
                    Anomaly.anomaly_type == metric_name,
                )
                .first()
            )
            if existing:
                continue

            anomaly = Anomaly(
                source_id=src.id,
                observation_id=observation_id,
                anomaly_type=metric_name,
                score=float(abs(z_score)),
                details={
                    "value": float(values[idx]),
                    "median": median_val,
                    "mad": mad_val,
                    "z_score": float(z_score),
                    "metric": metric_name,
                },
                status="candidate",
            )
            session.add(anomaly)
            anomaly_count += 1

    session.commit()
    log.info(
        "Observation %d: %d statistical anomalies from %d sources",
        observation_id,
        anomaly_count,
        len(sources),
    )
    return anomaly_count


def _find_mad_outliers(values: np.ndarray, sigma: float) -> list[int]:
    """Return indices of values beyond sigma * MAD from the median."""
    median = np.median(values)
    mad = stats.median_abs_deviation(values, scale="normal")
    if mad == 0:
        return []
    z_scores = np.abs((values - median) / mad)
    return list(np.where(z_scores > sigma)[0])
