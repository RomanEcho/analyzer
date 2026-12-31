"""Configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    db_host: str = field(default_factory=lambda: os.environ.get("DB_HOST", "localhost"))
    db_port: int = field(default_factory=lambda: int(os.environ.get("DB_PORT", "5432")))
    db_name: str = field(default_factory=lambda: os.environ.get("DB_NAME", "romanecho"))
    db_user: str = field(default_factory=lambda: os.environ.get("DB_USER", "romanecho"))
    db_password: str = field(default_factory=lambda: os.environ.get("DB_PASSWORD", ""))
    s3_endpoint: str = field(
        default_factory=lambda: os.environ.get(
            "S3_ENDPOINT", "https://nbg1.your-objectstorage.com"
        )
    )
    s3_access_key: str = field(
        default_factory=lambda: os.environ.get("S3_ACCESS_KEY", "")
    )
    s3_secret_key: str = field(
        default_factory=lambda: os.environ.get("S3_SECRET_KEY", "")
    )
    s3_bucket: str = field(
        default_factory=lambda: os.environ.get("S3_BUCKET", "romanecho")
    )
    sigma_threshold: float = field(
        default_factory=lambda: float(os.environ.get("ANOMALY_SIGMA", "7.0"))
    )
    min_sources_per_obs: int = field(
        default_factory=lambda: int(os.environ.get("MIN_SOURCES_PER_OBS", "100"))
    )
    poll_interval: int = field(
        default_factory=lambda: int(os.environ.get("POLL_INTERVAL", "60"))
    )

    @property
    def db_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )
