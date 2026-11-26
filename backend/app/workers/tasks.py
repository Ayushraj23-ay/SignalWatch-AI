"""Background analysis job (guide section 14.1).

Lifecycle: queued -> running -> completed | failed. Progress stage, timings,
safe error summary and retry count are stored on the run row. Transient errors
(I/O, model download) are retried; invalid input is not. Results are written
in one transaction after clearing previous partial results, so retries are
idempotent.

The prototype runs jobs in-process (FastAPI BackgroundTasks thread). The
function signature is queue-agnostic, so it can be wrapped as a Celery task
without changes.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from app.config import settings
from app.db import models as m
from app.db.repository import as_utc, clear_run_results, messages_frame
from app.db.session import SessionLocal
from app.services.aggregation import bucket_delta
from app.services.embeddings import EmbeddingModelError
from app.services.pipeline import RunConfig, run_pipeline

log = logging.getLogger(__name__)

MAX_RETRIES = 2
TRANSIENT_ERRORS = (OSError, ConnectionError, TimeoutError, EmbeddingModelError)


def _set(run_id: int, **fields) -> None:
    with SessionLocal() as db:
        run = db.get(m.AnalysisRun, run_id)
        for k, v in fields.items():
            setattr(run, k, v)
        db.commit()


def run_analysis(run_id: int) -> None:
    with SessionLocal() as db:
        run = db.get(m.AnalysisRun, run_id)
        if run is None or run.status == "completed":
            return  # guard against duplicate execution
        dataset_id, cfg_dict = run.dataset_id, run.config_json
    _set(run_id, status="running", stage="loading", started_at=m.utcnow(), error=None)

    attempt = 0
    while True:
        try:
            _execute(run_id, dataset_id, RunConfig.from_dict(cfg_dict))
            return
        except TRANSIENT_ERRORS as exc:
            attempt += 1
            log.warning("run %s transient failure (%s), attempt %s", run_id, type(exc).__name__, attempt)
            if attempt > MAX_RETRIES:
                _set(run_id, status="failed", finished_at=m.utcnow(), retry_count=attempt - 1,
                     error=f"{type(exc).__name__}: transient failure after {MAX_RETRIES} retries")
                return
            _set(run_id, retry_count=attempt)
            time.sleep(0.5 * attempt)
        except (ValueError, KeyError, TypeError) as exc:  # invalid input/config: do not retry
            # Store only a short, safe message (never raw feedback text).
            _set(run_id, status="failed", finished_at=m.utcnow(), error=f"{type(exc).__name__}: {str(exc)[:200]}")
            return
        except Exception as exc:  # unexpected bug: fail visibly
            log.exception("run %s failed", run_id)
            _set(run_id, status="failed", finished_at=m.utcnow(), error=f"Internal error ({type(exc).__name__})")
            return


def _execute(run_id: int, dataset_id: int, cfg: RunConfig) -> None:
    with SessionLocal() as db:
        df = messages_frame(db, dataset_id)
    out = run_pipeline(df, cfg, cache_dir=settings.cache_dir, on_stage=lambda s: _set(run_id, stage=s))
    _set(run_id, stage="saving")
    df = df.sort_values("timestamp").reset_index(drop=True)  # same order as the pipeline
    delta = bucket_delta(cfg.window)
    with SessionLocal() as db, db.begin():
        clear_run_results(db, run_id)
        for c in out.clustering.clusters:
            db.add(m.Cluster(run_id=run_id, cluster_id=c.cluster_id, label=c.label, keywords=c.keywords,
                             size=c.size, representative_ids=c.representative_ids))
        db.bulk_insert_mappings(m.ClusterAssignment, [
            {"run_id": run_id, "message_pk": int(pk), "cluster_id": int(l)}
            for pk, l in zip(df["pk"], out.clustering.labels)
        ])
        rows = []
        for cid in out.counts.columns:
            for start, n in out.counts[cid].items():
                rows.append({"run_id": run_id, "cluster_id": int(cid), "start": start.to_pydatetime(),
                             "end": (start + delta).to_pydatetime(), "count": int(n)})
        db.bulk_insert_mappings(m.TimeBucket, rows)
        for a, bundle, summary in out.alerts:
            bundle["run_id"] = run_id
            db.add(m.Alert(
                run_id=run_id, cluster_id=a.cluster_id, detector=a.detector["name"], detector_config=a.detector,
                window_start=a.window_start.to_pydatetime(), window_end=a.window_end.to_pydatetime(),
                observed=a.observed, baseline=None if np.isnan(a.baseline) else float(a.baseline),
                threshold=None if np.isnan(a.threshold) else float(a.threshold),
                evidence=bundle, summary=summary,
            ))
        run = db.get(m.AnalysisRun, run_id)
        run.model_id = out.model_id
        run.metrics = out.metrics
        run.status, run.stage, run.finished_at = "completed", "done", m.utcnow()
        log.info("run %s completed in %.1fs", run_id, (run.finished_at - as_utc(run.started_at)).total_seconds())
