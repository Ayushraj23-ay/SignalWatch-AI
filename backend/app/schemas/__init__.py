"""Pydantic request/response schemas (API contract, mirrored in frontend/src/types)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

T = TypeVar("T")


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    @field_validator("*", mode="after")
    @classmethod
    def _utc(cls, v):
        # SQLite returns naive datetimes; all stored values are UTC.
        if isinstance(v, datetime) and v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int


class DatasetOut(ORM):
    id: int
    name: str
    source: str | None
    row_count: int
    quality_report: dict[str, Any]
    created_at: datetime


class ClusteringIn(BaseModel):
    method: Literal["threshold", "hdbscan"] = "threshold"
    min_cluster_size: int = Field(15, ge=2, le=1000)
    min_samples: int | None = Field(5, ge=1, le=1000)
    pca_components: int | None = Field(32, ge=2, le=512)
    distance_threshold: float = Field(0.6, gt=0, lt=2)
    n_representatives: int = Field(5, ge=1, le=20)
    seed: int = 42


class DetectorIn(BaseModel):
    name: Literal["fixed_threshold", "mean_std", "robust_mad"] = "robust_mad"
    threshold: float = Field(10, ge=1)
    window: int = Field(14, ge=2, le=365)
    k: float = Field(3.0, gt=0, le=20)
    min_count: int = Field(5, ge=1)
    min_history: int = Field(7, ge=1)
    min_spread: float = Field(1.0, ge=0)
    seasonal_period: int | None = Field(None, ge=2, le=168)
    persistence: int = Field(1, ge=1, le=10)


class RunConfigIn(BaseModel):
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    clustering: ClusteringIn = ClusteringIn()
    detector: DetectorIn = DetectorIn()
    window: Literal["hour", "day", "week"] = "day"

    @field_validator("embedding_model")
    @classmethod
    def _model_name(cls, v: str) -> str:
        # Only allow tfidf or Hugging Face style ids (no paths / URLs).
        import re

        if v != "tfidf" and not re.fullmatch(r"[\w.-]+/[\w.-]+", v):
            raise ValueError("embedding_model must be 'tfidf' or a model id like 'org/name'")
        return v


class RunCreate(BaseModel):
    dataset_id: int
    config: RunConfigIn = RunConfigIn()
    force: bool = False  # create a new run even if an identical one exists


class RunOut(ORM):
    id: int
    dataset_id: int
    model_id: str | None
    config_json: dict[str, Any]
    status: str
    stage: str | None
    error: str | None
    retry_count: int
    metrics: dict[str, Any]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ClusterOut(ORM):
    cluster_id: int
    label: str
    keywords: list[str]
    size: int
    representative_ids: list[str]


class MessageOut(ORM):
    message_id: str
    text: str
    timestamp: datetime
    source: str | None


class TimelinePoint(ORM):
    cluster_id: int
    start: datetime
    end: datetime
    count: int


class ReviewIn(BaseModel):
    decision: Literal["confirmed", "false_alarm", "duplicate", "needs_review"]
    note: str | None = Field(None, max_length=2000)
    reviewer: str | None = Field(None, max_length=100)


class ReviewOut(ORM):
    id: int
    decision: str
    note: str | None
    reviewer: str | None
    created_at: datetime


class AlertOut(ORM):
    id: int
    run_id: int
    cluster_id: int
    detector: str
    window_start: datetime
    window_end: datetime
    observed: int
    baseline: float | None
    threshold: float | None
    status: str


class AlertDetail(AlertOut):
    detector_config: dict[str, Any]
    evidence: dict[str, Any]
    summary: dict[str, Any]
    reviews: list[ReviewOut]
