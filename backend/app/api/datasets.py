from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db import models as m
from app.db.repository import create_dataset
from app.db.session import get_db
from app.schemas import DatasetOut
from app.services.validation import DatasetValidationError, validate_csv

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("/upload", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str | None = Form(None, max_length=200),
    source: str | None = Form(None, max_length=200),
    assume_utc: bool = Form(False),
    db: Session = Depends(get_db),
):
    # Read at most limit+1 bytes so oversized uploads are rejected without loading everything.
    data = await file.read(settings.max_upload_bytes + 1)
    try:
        result = validate_csv(data, file.filename or "upload.csv", settings.max_upload_bytes, settings.max_rows, assume_utc)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": exc.message})
    if not result.records:
        raise HTTPException(status_code=422, detail={"code": "NO_VALID_ROWS", "message": "No valid rows.", "report": result.report})
    return create_dataset(db, name or file.filename or "dataset", source, result.records, result.report)


@router.get("", response_model=list[DatasetOut])
def list_datasets(db: Session = Depends(get_db)):
    return db.scalars(select(m.Dataset).order_by(m.Dataset.id.desc())).all()


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.get(m.Dataset, dataset_id)
    if not ds:
        raise HTTPException(404, detail={"code": "NOT_FOUND", "message": "Dataset not found."})
    return ds


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    """Retention/deletion support: removes messages, runs, alerts and reviews."""
    ds = db.get(m.Dataset, dataset_id)
    if not ds:
        raise HTTPException(404, detail={"code": "NOT_FOUND", "message": "Dataset not found."})
    db.delete(ds)
    db.commit()
