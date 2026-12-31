"""Source classification and unsupervised anomaly flagging.

Classification uses morphological rules (sharpness, roundness, FWHM)
to separate point sources, extended objects, and artifacts.

Isolation Forest flags multi-dimensional outliers for further
investigation — these are NOT confirmed anomalies, only candidates.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from analyzer.db import Anomaly, Source

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from analyzer.config import Config

log = logging.getLogger("analyzer.classifier")

MODEL_DIR = Path("/data/models")


def extract_features(sources: list[Source]) -> np.ndarray:
    """Build feature matrix from source measurements."""
    features = np.array(
        [
            [
                s.sharpness,
                s.roundness,
                s.fwhm if s.fwhm is not None else 0.0,
                abs(s.sharpness),
                abs(s.roundness),
                s.peak / s.flux if s.flux and s.flux != 0 else 0.0,
            ]
            for s in sources
        ]
    )
    return features


def train_isolation_forest(
    session: Session, config: Config, observation_id: int
) -> int:
    """Flag multi-dimensional morphological outliers for investigation.

    Uses Isolation Forest on shape features (NOT flux — brightness
    variation is expected). Contamination set to 0.005 (0.5%) to
    keep candidate rate scientifically reasonable.

    These are candidates for further analysis, not confirmed anomalies.
    """
    sources = (
        session.query(Source).filter(Source.observation_id == observation_id).all()
    )

    if len(sources) < config.min_sources_per_obs:
        return 0

    good_sources = [s for s in sources if _has_valid_morphology(s)]
    if len(good_sources) < config.min_sources_per_obs:
        return 0

    features = extract_features(good_sources)

    scaler = RobustScaler()
    features_scaled = scaler.fit_transform(features)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.005,
        random_state=42,
        n_jobs=1,
    )
    model.fit(features_scaled)

    predictions = model.predict(features_scaled)
    scores = model.decision_function(features_scaled)

    anomaly_count = 0
    for i, (pred, score) in enumerate(zip(predictions, scores)):
        if pred == -1:
            src = good_sources[i]
            existing = (
                session.query(Anomaly)
                .filter(
                    Anomaly.source_id == src.id,
                    Anomaly.anomaly_type == "morphology_outlier",
                )
                .first()
            )
            if existing:
                continue

            raw_score = min(max(-score, 0.0), 1.0)
            feat = features[i]
            desc = (
                f"Morphology outlier (investigate): "
                f"IF_score={score:.4f}, "
                f"sharp={feat[0]:.4g}, round={feat[1]:.4g}, "
                f"fwhm={feat[2]:.4g}, peak_flux_ratio={feat[5]:.4g}"
            )

            anomaly = Anomaly(
                source_id=src.id,
                observation_id=observation_id,
                anomaly_type="morphology_outlier",
                confidence=raw_score,
                description=desc,
                status="candidate",
            )
            session.add(anomaly)
            anomaly_count += 1

    if anomaly_count > 0:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f"iforest_obs_{observation_id}.joblib"
        joblib.dump({"model": model, "scaler": scaler}, model_path)

    session.commit()

    pct = (anomaly_count / len(good_sources) * 100) if good_sources else 0
    log.info(
        "Observation %d: %d morphology outlier candidates from %d sources (%.2f%%)",
        observation_id,
        anomaly_count,
        len(good_sources),
        pct,
    )
    return anomaly_count


def classify_sources(
    session: Session, config: Config, observation_id: int
) -> dict[str, int]:
    """Classify sources by morphology.

    Categories based on PSF shape, not brightness:
    - point_source: consistent with PSF (normal star)
    - extended: resolved, broader than PSF
    - artifact: extreme shape parameters, likely not real
    - saturated: very high peak/flux ratio suggesting saturation
    """
    sources = (
        session.query(Source).filter(Source.observation_id == observation_id).all()
    )

    if len(sources) < 10:
        return {}

    counts: dict[str, int] = {}

    for src in sources:
        if src.sharpness is None or src.roundness is None:
            cat = "unclassified"
        elif abs(src.roundness) > 0.5 or abs(src.sharpness) > 2.0:
            cat = "artifact"
        elif src.fwhm is not None and src.fwhm > 8.0:
            cat = "extended"
        elif (
            src.peak is not None
            and src.flux is not None
            and src.flux > 0
            and src.peak / src.flux > 0.9
        ):
            cat = "saturated"
        else:
            cat = "point_source"

        counts[cat] = counts.get(cat, 0) + 1

    log.info(
        "Observation %d classified: %s",
        observation_id,
        json.dumps(counts, sort_keys=True),
    )
    return counts


def _has_valid_morphology(src: Source) -> bool:
    """Check source has valid shape measurements for IF analysis."""
    if src.flux is None or src.flux <= 0:
        return False
    if src.sharpness is None or src.roundness is None:
        return False
    return src.peak is not None
