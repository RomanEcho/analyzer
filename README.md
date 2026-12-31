# RomanEcho Analyzer

Classification, machine learning, and anomaly detection for astronomical sources.

## Overview

The Analyzer classifies detected sources by cross-matching with astronomical catalogs, applies machine learning models for classification, and identifies anomalous objects for follow-up investigation.

## Features

- Catalog cross-matching (Gaia, SIMBAD)
- Feature extraction from photometric measurements
- Classical ML classification (Random Forest, Gradient Boosting)
- Statistical anomaly detection
- Anomaly candidate management with evidence collection
- Model versioning and evaluation

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
