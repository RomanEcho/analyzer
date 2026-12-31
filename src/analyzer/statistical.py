"""Statistical anomaly detection based on PSF morphology deviation.

A bright or faint star is NOT an anomaly — astronomical sources naturally
span many orders of magnitude in flux. Instead we flag sources whose
*shape* deviates from the expected PSF: unusual sharpness, roundness,
or combinations that suggest the source is not a normal point source.

Only sources that pass basic quality cuts enter anomaly detection.
"""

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
    """Find sources with anomalous PSF morphology within one observation.

    Uses robust z-scores (MAD) on a combined PSF deviation metric.
    Pure flux outliers are NOT flagged — brightness variation is expected.
    Returns number of anomaly candidates found.
    """
    sources = (
        session.query(Source).filter(Source.observation_id == observation_id).all()
    )

    if len(sources) < config.min_sources_per_obs:
        log.info(
            "Observation %d: %d sources < %d minimum, skipping",
            observation_id,
            len(sources),
            config.min_sources_per_obs,
        )
        return 0

    good_sources = [s for s in sources if _passes_quality_cuts(s)]
    if len(good_sources) < config.min_sources_per_obs:
        log.info(
            "Observation %d: only %d sources pass quality cuts",
            observation_id,
            len(good_sources),
        )
        return 0

    sharpnesses = np.array([s.sharpness for s in good_sources])
    roundnesses = np.array([s.roundness for s in good_sources])

    psf_deviation = np.sqrt(sharpnesses**2 + roundnesses**2)

    anomaly_count = 0

    outlier_indices = _find_mad_outliers(psf_deviation, config.sigma_threshold)

    for idx in outlier_indices:
        src = good_sources[idx]
        median_val = float(np.median(psf_deviation))
        mad_val = float(stats.median_abs_deviation(psf_deviation, scale="normal"))
        z_score = (psf_deviation[idx] - median_val) / mad_val if mad_val > 0 else 0

        existing = (
            session.query(Anomaly)
            .filter(
                Anomaly.source_id == src.id,
                Anomaly.anomaly_type == "psf_anomaly",
            )
            .first()
        )
        if existing:
            continue

        desc = (
            f"PSF morphology anomaly: "
            f"sharpness={src.sharpness:.4g}, roundness={src.roundness:.4g}, "
            f"combined_deviation={psf_deviation[idx]:.4g}, "
            f"median={median_val:.4g}, MAD={mad_val:.4g}, "
            f"z_score={z_score:.2f} (uncalibrated)"
        )

        anomaly = Anomaly(
            source_id=src.id,
            observation_id=observation_id,
            anomaly_type="psf_anomaly",
            confidence=_uncalibrated_score(z_score, config.sigma_threshold),
            description=desc,
            status="candidate",
        )
        session.add(anomaly)
        anomaly_count += 1

    session.commit()

    pct = (anomaly_count / len(good_sources) * 100) if good_sources else 0
    log.info(
        "Observation %d: %d PSF anomaly candidates from %d sources (%.2f%%)",
        observation_id,
        anomaly_count,
        len(good_sources),
        pct,
    )
    return anomaly_count


def _passes_quality_cuts(src: Source) -> bool:
    """Basic quality filter before anomaly detection."""
    if src.flux is None or src.flux <= 0:
        return False
    if src.sharpness is None or src.roundness is None:
        return False
    return not (src.fwhm is not None and (src.fwhm <= 0 or src.fwhm > 20))


def _uncalibrated_score(z_score: float, threshold: float) -> float:
    """Map z-score to [0, 1] range. NOT a calibrated probability."""
    excess = abs(z_score) - threshold
    if excess <= 0:
        return 0.0
    return min(excess / (threshold * 2), 0.95)


def _find_mad_outliers(values: np.ndarray, sigma: float) -> list[int]:
    """Return indices of values beyond sigma * MAD from the median."""
    median = np.median(values)
    mad = stats.median_abs_deviation(values, scale="normal")
    if mad == 0:
        return []
    z_scores = np.abs((values - median) / mad)
    return list(np.where(z_scores > sigma)[0])
