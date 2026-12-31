"""Tests for ML classifier feature extraction."""


from analyzer.classifier import extract_features


class FakeSource:
    def __init__(self, flux, peak, sharpness, roundness, fwhm, mag):
        self.flux = flux
        self.peak = peak
        self.sharpness = sharpness
        self.roundness = roundness
        self.fwhm = fwhm
        self.mag = mag


def test_extract_features_shape():
    sources = [
        FakeSource(100.0, 50.0, 0.5, 0.1, 3.0, 20.0),
        FakeSource(200.0, 80.0, 0.3, -0.2, 3.0, 19.0),
    ]
    features = extract_features(sources)
    assert features.shape == (2, 9)


def test_extract_features_null_mag():
    sources = [FakeSource(100.0, 50.0, 0.5, 0.1, 3.0, None)]
    features = extract_features(sources)
    assert features[0, 5] == -99.0


def test_extract_features_zero_flux():
    sources = [FakeSource(0.0, 50.0, 0.5, 0.1, 3.0, 20.0)]
    features = extract_features(sources)
    assert features[0, 6] == 0.0
