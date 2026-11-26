from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db import models as m
from app.db.repository import paginate
from app.db.session import get_db
from app.schemas import AlertDetail, AlertOut, Page, ReviewIn, ReviewOut

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


@router.get("", response_model=Page[AlertOut])
def list_alerts(run_id: int | None = None, status: str | None = None, page: int = Query(1, ge=1),
                page_size: int = Query(50, ge=1, le=settings.max_page_size), db: Session = Depends(get_db)):
    stmt = select(m.Alert).order_by(m.Alert.window_start.desc(), m.Alert.id)
    if run_id is not None:
        stmt = stmt.where(m.Alert.run_id == run_id)
    if status:
        stmt = stmt.where(m.Alert.status == status)
    items, total = paginate(db, stmt, page, page_size)
    return Page(items=items, total=total, page=page, page_size=page_size)


@router.get("/{alert_id}", response_model=AlertDetail)
def get_alert(alert_id: int, db: Session = Depends(get_db)):
    alert = db.get(m.Alert, alert_id)
    if not alert:
        raise HTTPException(404, detail={"code": "NOT_FOUND", "message": "Alert not found."})
    return alert


@router.post("/{alert_id}/review", response_model=ReviewOut, status_code=201)
def review_alert(alert_id: int, body: ReviewIn, db: Session = Depends(get_db)):
    alert = db.get(m.Alert, alert_id)
    if not alert:
        raise HTTPException(404, detail={"code": "NOT_FOUND", "message": "Alert not found."})
    review = m.AlertReview(alert_id=alert_id, decision=body.decision, note=body.note, reviewer=body.reviewer)
    alert.status = body.decision  # latest decision is the alert's triage status
    db.add(review)
    db.commit()
    return review
