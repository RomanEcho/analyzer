"""Tests for statistical anomaly detection."""

import numpy as np

from analyzer.statistical import _find_mad_outliers


def test_no_outliers_in_uniform_data():
    values = np.array([10.0, 10.1, 9.9, 10.05, 9.95])
    result = _find_mad_outliers(values, sigma=5.0)
    assert result == []


def test_detects_clear_outlier():
    rng = np.random.default_rng(42)
    values = rng.normal(10.0, 1.0, 200)
    values = np.append(values, 1000.0)
    result = _find_mad_outliers(values, sigma=5.0)
    assert 200 in result


def test_zero_mad_returns_empty():
    values = np.array([5.0, 5.0, 5.0, 5.0])
    result = _find_mad_outliers(values, sigma=3.0)
    assert result == []


def test_multiple_outliers():
    rng = np.random.default_rng(42)
    values = rng.normal(10.0, 1.0, 200)
    values = np.append(values, [-50.0, 999.0])
    result = _find_mad_outliers(values, sigma=5.0)
    assert len(result) >= 2
