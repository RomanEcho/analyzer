"""ML-based source classification using Isolation Forest and feature engineering."""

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
                s.flux,
                s.peak,
                s.sharpness,
                s.roundness,
                s.fwhm,
                s.mag if s.mag is not None else -99.0,
                s.peak / s.flux if s.flux != 0 else 0.0,
                abs(s.sharpness),
                abs(s.roundness),
            ]
            for s in sources
        ]
    )
    return features


def train_isolation_forest(
    session: Session, config: Config, observation_id: int
) -> int:
    """Train Isolation Forest on one observation's sources and flag anomalies.

    The model learns the normal distribution of source features and
    flags outliers. This is unsupervised — no labeled training data needed.
    Returns number of anomalies found.
    """
    sources = (
        session.query(Source).filter(Source.observation_id == observation_id).all()
    )

    if len(sources) < config.min_sources_per_obs:
        return 0

    features = extract_features(sources)

    scaler = RobustScaler()
    features_scaled = scaler.fit_transform(features)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.01,
        random_state=42,
        n_jobs=1,
    )
    model.fit(features_scaled)

    predictions = model.predict(features_scaled)
    scores = model.decision_function(features_scaled)

    anomaly_count = 0
    for i, (pred, score) in enumerate(zip(predictions, scores)):
        if pred == -1:
            src = sources[i]
            existing = (
                session.query(Anomaly)
                .filter(
                    Anomaly.source_id == src.id,
                    Anomaly.anomaly_type == "isolation_forest",
                )
                .first()
            )
            if existing:
                continue

            confidence = min(max(-score, 0.0), 1.0)
            feat = features[i]
            desc = (
                f"IF anomaly: score={score:.4f}, "
                f"flux={feat[0]:.4g}, peak={feat[1]:.4g}, "
                f"sharp={feat[2]:.4g}, round={feat[3]:.4g}"
            )

            anomaly = Anomaly(
                source_id=src.id,
                observation_id=observation_id,
                anomaly_type="isolation_forest",
                confidence=confidence,
                description=desc,
                status="new",
            )
            session.add(anomaly)
            anomaly_count += 1

    if anomaly_count > 0:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f"iforest_obs_{observation_id}.joblib"
        joblib.dump({"model": model, "scaler": scaler}, model_path)

    session.commit()
    log.info(
        "Observation %d: %d IF anomalies from %d sources",
        observation_id,
        anomaly_count,
        len(sources),
    )
    return anomaly_count


def classify_sources(
    session: Session, config: Config, observation_id: int
) -> dict[str, int]:
    """Classify sources using simple heuristic rules.

    Categories:
    - star: point-like, normal sharpness/roundness
    - extended: resolved, low sharpness
    - artifact: extreme roundness or sharpness
    - bright: very high flux
    - faint: very low flux

    Returns counts per category.
    """
    sources = (
        session.query(Source).filter(Source.observation_id == observation_id).all()
    )

    if len(sources) < 10:
        return {}

    fluxes = np.array([s.flux for s in sources])
    flux_median = np.median(fluxes)
    flux_std = np.std(fluxes)

    counts: dict[str, int] = {}

    for src in sources:
        if abs(src.roundness) > 0.5 or abs(src.sharpness) > 2.0:
            cat = "artifact"
        elif src.flux > flux_median + 3 * flux_std:
            cat = "bright"
        elif src.flux < flux_median - 2 * flux_std and src.flux > 0:
            cat = "faint"
        elif abs(src.sharpness) < 0.3:
            cat = "extended"
        else:
            cat = "star"

        counts[cat] = counts.get(cat, 0) + 1

    log.info(
        "Observation %d classified: %s",
        observation_id,
        json.dumps(counts, sort_keys=True),
    )
    return counts
