"""Tests for ML classifier feature extraction."""

from analyzer.classifier import _has_valid_morphology, extract_features


class FakeSource:
    def __init__(self, flux, peak, sharpness, roundness, fwhm, mag=None):
        self.flux = flux
        self.peak = peak
        self.sharpness = sharpness
        self.roundness = roundness
        self.fwhm = fwhm
        self.mag = mag


def test_extract_features_shape():
    sources = [
        FakeSource(100.0, 50.0, 0.5, 0.1, 3.0),
        FakeSource(200.0, 80.0, 0.3, -0.2, 3.0),
    ]
    features = extract_features(sources)
    assert features.shape == (2, 6)


def test_extract_features_zero_flux():
    sources = [FakeSource(0.0, 50.0, 0.5, 0.1, 3.0)]
    features = extract_features(sources)
    assert features[0, 5] == 0.0


def test_has_valid_morphology_good():
    s = FakeSource(100.0, 50.0, 0.5, 0.1, 3.0)
    assert _has_valid_morphology(s) is True


def test_has_valid_morphology_zero_flux():
    s = FakeSource(0.0, 50.0, 0.5, 0.1, 3.0)
    assert _has_valid_morphology(s) is False


def test_has_valid_morphology_none_sharp():
    s = FakeSource(100.0, 50.0, None, 0.1, 3.0)
    assert _has_valid_morphology(s) is False
