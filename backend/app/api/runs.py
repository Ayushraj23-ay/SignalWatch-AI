from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db import models as m
from app.db.repository import config_hash, find_reusable_run, paginate
from app.db.session import get_db
from app.schemas import ClusterOut, MessageOut, Page, RunCreate, RunOut, TimelinePoint
from app.services.pipeline import RunConfig
from app.workers.tasks import run_analysis

router = APIRouter(prefix="/api/runs", tags=["runs"])


def _run_or_404(db: Session, run_id: int) -> m.AnalysisRun:
    run = db.get(m.AnalysisRun, run_id)
    if not run:
        raise HTTPException(404, detail={"code": "NOT_FOUND", "message": "Run not found."})
    return run


@router.post("", response_model=RunOut, status_code=202)
def create_run(body: RunCreate, background: BackgroundTasks, response: Response, db: Session = Depends(get_db)):
    if not db.get(m.Dataset, body.dataset_id):
        raise HTTPException(404, detail={"code": "NOT_FOUND", "message": "Dataset not found."})
    cfg = RunConfig.from_dict(body.config.model_dump()).to_dict()  # full config incl. versions
    chash = config_hash(body.dataset_id, cfg)
    if not body.force and (existing := find_reusable_run(db, body.dataset_id, chash)):
        response.status_code = 200  # idempotent: same dataset + config -> same run
        return existing
    run = m.AnalysisRun(dataset_id=body.dataset_id, config_json=cfg, config_hash=chash, status="queued")
    db.add(run)
    db.commit()
    background.add_task(run_analysis, run.id)  # API returns immediately; work happens off-request
    return run


@router.get("", response_model=list[RunOut])
def list_runs(dataset_id: int | None = None, db: Session = Depends(get_db)):
    stmt = select(m.AnalysisRun).order_by(m.AnalysisRun.id.desc())
    if dataset_id is not None:
        stmt = stmt.where(m.AnalysisRun.dataset_id == dataset_id)
    return db.scalars(stmt.limit(100)).all()


@router.get("/{run_id}", response_model=RunOut)
def get_run(run_id: int, db: Session = Depends(get_db)):
    return _run_or_404(db, run_id)


@router.get("/{run_id}/clusters", response_model=Page[ClusterOut])
def list_clusters(run_id: int, page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=settings.max_page_size),
                  db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    stmt = select(m.Cluster).where(m.Cluster.run_id == run_id).order_by(m.Cluster.size.desc())
    items, total = paginate(db, stmt, page, page_size)
    return Page(items=items, total=total, page=page, page_size=page_size)


@router.get("/{run_id}/clusters/{cluster_id}/messages", response_model=Page[MessageOut])
def cluster_messages(run_id: int, cluster_id: int, page: int = Query(1, ge=1),
                     page_size: int = Query(50, ge=1, le=settings.max_page_size), db: Session = Depends(get_db)):
    """Messages of one cluster; ``cluster_id=-1`` lists noise/unassigned messages."""
    _run_or_404(db, run_id)
    stmt = (
        select(m.FeedbackMessage)
        .join(m.ClusterAssignment, m.ClusterAssignment.message_pk == m.FeedbackMessage.id)
        .where(m.ClusterAssignment.run_id == run_id, m.ClusterAssignment.cluster_id == cluster_id)
        .order_by(m.FeedbackMessage.timestamp)
    )
    items, total = paginate(db, stmt, page, page_size)
    out = [MessageOut(message_id=x.message_id, text=x.cleaned_text, timestamp=x.timestamp, source=x.source) for x in items]
    return Page(items=out, total=total, page=page, page_size=page_size)


@router.get("/{run_id}/timeline", response_model=list[TimelinePoint])
def timeline(run_id: int, cluster_id: int | None = None, db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    stmt = select(m.TimeBucket).where(m.TimeBucket.run_id == run_id)
    if cluster_id is not None:
        stmt = stmt.where(m.TimeBucket.cluster_id == cluster_id)
    rows = db.scalars(stmt.order_by(m.TimeBucket.cluster_id, m.TimeBucket.start)).all()
    return [TimelinePoint(cluster_id=r.cluster_id, start=r.start, end=r.end, count=r.count) for r in rows]


@router.get("/{run_id}/export")
def export_run(run_id: int, db: Session = Depends(get_db)):
    """Clusters + alerts + configuration. Contains no secrets or internal paths."""
    run = _run_or_404(db, run_id)
    clusters = db.scalars(select(m.Cluster).where(m.Cluster.run_id == run_id)).all()
    alerts = db.scalars(select(m.Alert).where(m.Alert.run_id == run_id)).all()
    return {
        "run": RunOut.model_validate(run).model_dump(mode="json"),
        "clusters": [ClusterOut.model_validate(c).model_dump() for c in clusters],
        "alerts": [
            {"id": a.id, "cluster_id": a.cluster_id, "status": a.status, "evidence": a.evidence, "summary": a.summary}
            for a in alerts
        ],
    }
