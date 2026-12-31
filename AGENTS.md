# Analyzer Development Guidelines

## Language and Tools

- Python 3.12+
- scikit-learn for ML
- astropy for catalog queries
- numpy, scipy for numerical work
- pytest for testing

## Architecture

- Runs as a Docker container
- Picks jobs from PostgreSQL queue
- Reads processed source data from PostgreSQL
- Cross-matches with external catalogs
- Writes classifications and anomaly candidates to PostgreSQL
- Writes evidence images to S3 via boto3

## Code Style

- Format with black (line length 88)
- Type hints on all public functions
- Lint with ruff

## Scientific Integrity

- Never label an anomaly as a discovery
- Track false positive rates
- Document model parameters and training data
- Preserve reproducibility metadata

## Commits

- English commit messages
- No Co-Authored-By trailers
- Work on feature branches, PR to main
