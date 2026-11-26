# Architecture

SignalWatch is a **modular monolith** (guide section 4.2): one FastAPI process with clearly separated layers. Every pipeline stage is a plain Python function, so the same code runs from the API, from the background worker and from the experiment scripts.

```mermaid
flowchart LR
  UI[React + TS dashboard] -->|typed fetch /api| API[FastAPI routes<br/>Pydantic schemas]
  API --> DB[(SQLite / PostgreSQL<br/>SQLAlchemy ORM)]
  API -->|BackgroundTasks| W[Worker: run_analysis<br/>queued→running→completed/failed]
  W --> P[services/pipeline.py]
  P --> E[embeddings.py<br/>MiniLM / TF-IDF + cache]
  P --> C[clustering.py<br/>agglomerative / HDBSCAN]
  P --> A[aggregation.py<br/>UTC time buckets]
  P --> D[detection.py<br/>fixed / mean-std / median-MAD]
  P --> V[evidence.py + summarization.py<br/>bundle + grounded template]
  W --> DB
  X[experiments/replay.py<br/>causal replay] --> E & C & D
```

## Layers
| Layer | Location | Responsibility |
|---|---|---|
| UI | `frontend/src` | Upload, run config and status polling, cluster explorer, alert detail and review, evaluation view. Loading, empty, error and retry states on every page. |
| API | `backend/app/api` | Request validation, pagination, stable error codes (`{"detail": {"code", "message"}}`), run control. Never holds a request open for analysis. |
| Schemas | `backend/app/schemas` | Pydantic contract, mirrored by `frontend/src/types/api.ts`. |
| Services | `backend/app/services` | Pure NLP and statistics. Each stage has an explicit input/output contract and no I/O. |
| Data access | `backend/app/db` | ORM models (`Dataset, FeedbackMessage, AnalysisRun, Cluster, ClusterAssignment, TimeBucket, Alert, AlertReview`) and repository helpers. |
| Worker | `backend/app/workers/tasks.py` | Job lifecycle, progress stage, retries for transient errors (max 2), no retry for invalid input, safe error messages, idempotent writes. |
| Experiments | `experiments/` | Baselines, causal replay, evaluation and report generation. |

## Data flow of a dashboard run
1. `POST /api/datasets/upload`: the size limit is enforced while reading. `validate_csv` parses the file, normalises timestamps to UTC (keeping the original value), rejects rows with reason codes, and computes the content hash for duplicates. Rows are stored with `original_text` and `cleaned_text`.
2. `POST /api/runs`: the full config, including pipeline, detector and model versions, is stored and hashed. An identical queued, running or completed run is returned instead of a duplicate (idempotency). Work starts in a background task, and the API answers `202` immediately.
3. Worker stages: `embedding → clustering → aggregation → detection → evidence → saving`. The stage is written to the run row so the UI can show progress. Results are written in one transaction after clearing partial results from earlier attempts.
4. The dashboard queries clusters, timelines and alerts. Reviews are stored as an append-only history, and the latest decision becomes the alert status.

## Key design decisions
* **Embedding cache** keyed by `(model_id including library version, content_hash)`, stored as `.npz` per model under `.cache/embeddings`. A model upgrade never reuses stale vectors. TF-IDF vectors depend on the fitted corpus and are never cached.
* **Run-specific cluster ids.** Cross-run relations use `clustering.match_clusters` (Hungarian matching on centroid cosine similarity).
* **Detectors only see the past.** `detect_series` calls `score(series[:t], series[t])`, so the current window is never part of its own baseline. A low-volume guard (`min_count`), a spread floor (`min_spread`), `persistence` and optional seasonal comparison (`seasonal_period`) control false alarms.
* **Alert = episode.** Consecutive exceeding windows extend one alert instead of creating many.
* **Evidence-first alerts.** An alert is persisted only if there are messages inside its window (`MissingEvidenceError` otherwise).
* **Grounded summaries.** The default is a deterministic template. Any optional generator output is checked for unsupported numbers, unknown message ids and causal claims ("caused by", "due to", "root cause is"), and falls back to the template if a check fails.
* **Background jobs in-process.** The guide allows Celery and Redis to be optional for the first prototype. `run_analysis(run_id)` is queue-agnostic and can be wrapped as a Celery task without changes.
* **Database.** SQLite for local use (foreign keys enforced, cascade deletes support dataset deletion). The same models run on PostgreSQL via `SIGNALWATCH_DATABASE_URL`. Tables are created on start-up; a deployed version should add Alembic migrations.

## Security and privacy controls (guide section 18)
Upload type, size and row limits; UTF-8 and malformed-file checks; email and phone redaction in `cleaned_text`; strict validation of the model id (no paths or URLs); logs never contain message text; safe error messages; export excludes configuration secrets; no external LLM or API calls; dataset deletion cascades to all derived records. **Missing for public deployment:** authentication, workspace ownership and rate limiting.
