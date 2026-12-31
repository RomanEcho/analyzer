"""Tests for statistical anomaly detection."""

import numpy as np

from analyzer.statistical import _find_mad_outliers, _uncalibrated_score


def test_no_outliers_in_uniform_data():
    rng = np.random.default_rng(42)
    values = rng.normal(1.0, 0.1, 500)
    outliers = _find_mad_outliers(values, 7.0)
    assert len(outliers) < 5


def test_detects_extreme_outlier():
    rng = np.random.default_rng(42)
    values = np.append(rng.normal(1.0, 0.1, 500), [10.0, 15.0])
    outliers = _find_mad_outliers(values, 7.0)
    assert len(outliers) >= 1
    assert 500 in outliers or 501 in outliers


def test_zero_mad_returns_empty():
    values = np.array([1.0] * 100)
    assert _find_mad_outliers(values, 5.0) == []


def test_uncalibrated_score_below_threshold():
    assert _uncalibrated_score(5.0, 7.0) == 0.0


def test_uncalibrated_score_above_threshold():
    score = _uncalibrated_score(10.0, 7.0)
    assert 0.0 < score < 0.95


def test_uncalibrated_score_capped():
    score = _uncalibrated_score(100.0, 7.0)
    assert score == 0.95
