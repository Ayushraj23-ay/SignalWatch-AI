"""Data-access helpers. Keeps SQL out of API handlers and the worker."""
from __future__ import annotations

import hashlib
import json
from datetime import timezone

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db import models as m


def as_utc(dt):
    """SQLite drops tzinfo; every stored datetime is UTC, so re-attach it."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def config_hash(dataset_id: int, config: dict) -> str:
    return hashlib.sha256(json.dumps({"d": dataset_id, "c": config}, sort_keys=True).encode()).hexdigest()


def create_dataset(db: Session, name: str, source: str | None, records: list[dict], report: dict) -> m.Dataset:
    ds = m.Dataset(name=name, source=source, row_count=len(records), quality_report=report)
    db.add(ds)
    db.flush()
    db.bulk_insert_mappings(
        m.FeedbackMessage,
        [
            {
                "dataset_id": ds.id,
                "message_id": r["message_id"],
                "original_text": r["original_text"],
                "cleaned_text": r["cleaned_text"],
                "timestamp": r["timestamp"],
                "source": r["source"],
                "product": r["product"],
                "issue_label": r["issue_label"],
                "content_hash": r["content_hash"],
            }
            for r in records
        ],
    )
    db.commit()
    return ds


def messages_frame(db: Session, dataset_id: int) -> pd.DataFrame:
    rows = db.execute(
        select(
            m.FeedbackMessage.id, m.FeedbackMessage.message_id, m.FeedbackMessage.cleaned_text,
            m.FeedbackMessage.timestamp, m.FeedbackMessage.source, m.FeedbackMessage.content_hash,
        ).where(m.FeedbackMessage.dataset_id == dataset_id)
    ).all()
    df = pd.DataFrame(rows, columns=["pk", "message_id", "cleaned_text", "timestamp", "source", "content_hash"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def find_reusable_run(db: Session, dataset_id: int, chash: str) -> m.AnalysisRun | None:
    """Idempotency: an identical run that is queued/running/completed is reused."""
    return db.scalars(
        select(m.AnalysisRun)
        .where(m.AnalysisRun.dataset_id == dataset_id, m.AnalysisRun.config_hash == chash,
               m.AnalysisRun.status.in_(["queued", "running", "completed"]))
        .order_by(m.AnalysisRun.id.desc())
    ).first()


def clear_run_results(db: Session, run_id: int) -> None:
    """Delete partial results so a retried job never creates duplicates."""
    alert_ids = select(m.Alert.id).where(m.Alert.run_id == run_id)
    db.execute(delete(m.AlertReview).where(m.AlertReview.alert_id.in_(alert_ids)))
    for model in (m.Alert, m.TimeBucket, m.ClusterAssignment, m.Cluster):
        db.execute(delete(model).where(model.run_id == run_id))


def paginate(db: Session, stmt, page: int, page_size: int):
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery()))
    items = db.scalars(stmt.offset((page - 1) * page_size).limit(page_size)).all()
    return items, total
