"""Database models and session factory for the analyzer."""

from __future__ import annotations

from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from analyzer.config import Config


class Base(DeclarativeBase):
    pass


class Observation(Base):
    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True)
    obs_id: Mapped[str] = mapped_column(sa.Text, unique=True)
    filter: Mapped[str | None] = mapped_column(sa.Text)
    target_name: Mapped[str | None] = mapped_column(sa.Text)
    ra_center: Mapped[float | None] = mapped_column(sa.Float)
    dec_center: Mapped[float | None] = mapped_column(sa.Float)
    status: Mapped[str] = mapped_column(sa.Text, default="discovered")
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True)
    observation_id: Mapped[int] = mapped_column(sa.BigInteger)
    ra: Mapped[float] = mapped_column(sa.Float)
    dec_: Mapped[float] = mapped_column("dec_", sa.Float)
    flux: Mapped[float] = mapped_column(sa.Float)
    peak: Mapped[float] = mapped_column(sa.Float)
    fwhm: Mapped[float] = mapped_column(sa.Float)
    sharpness: Mapped[float] = mapped_column(sa.Float)
    roundness: Mapped[float] = mapped_column(sa.Float)
    mag: Mapped[float | None] = mapped_column(sa.Float)
    flags: Mapped[int] = mapped_column(sa.Integer, default=0)


class Anomaly(Base):
    __tablename__ = "anomalies"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    source_id: Mapped[int | None] = mapped_column(sa.BigInteger)
    observation_id: Mapped[int] = mapped_column(sa.BigInteger)
    anomaly_type: Mapped[str] = mapped_column(sa.Text)
    confidence: Mapped[float] = mapped_column(sa.Float)
    description: Mapped[str | None] = mapped_column(sa.Text)
    evidence_path: Mapped[str | None] = mapped_column(sa.Text)
    catalog_match: Mapped[str | None] = mapped_column(sa.Text)
    status: Mapped[str] = mapped_column(sa.Text, default="new")
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True)
    observation_id: Mapped[int | None] = mapped_column(sa.BigInteger)
    job_type: Mapped[str] = mapped_column(sa.Text)
    status: Mapped[str] = mapped_column(sa.Text, default="queued")
    priority: Mapped[int] = mapped_column(sa.Integer, default=0)
    parameters: Mapped[dict | None] = mapped_column(sa.JSON)
    attempts: Mapped[int] = mapped_column(sa.Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(sa.Integer, default=3)
    worker_id: Mapped[str | None] = mapped_column(sa.Text)
    error_message: Mapped[str | None] = mapped_column(sa.Text)
    started_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    progress: Mapped[float | None] = mapped_column(sa.Float)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True)
    )


def make_session(config: Config) -> sessionmaker:
    engine = create_engine(config.db_url, pool_pre_ping=True)
    return sessionmaker(bind=engine)


def check_connection(config: Config) -> bool:
    try:
        engine = create_engine(config.db_url)
        with engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
        return True
    except (sa.exc.OperationalError, OSError):
        return False
