# SignalWatch AI

**Semantic incident early-warning for time-stamped feedback.** SignalWatch groups messages (app reviews, support tickets, bug reports) by meaning with sentence embeddings, tracks each group over time, flags unusual increases with time-aware detectors, and shows the evidence behind every alert so a person can investigate.

> Alerts are *candidates for human investigation*. SignalWatch never claims a root cause from text volume alone.

| | |
|---|---|
| **Research question** | Can semantic grouping plus time-aware change detection surface emerging issues earlier than keyword and fixed-threshold baselines without an unacceptable number of false alarms? |
| **Stack** | Python 3.11+ · FastAPI + Pydantic · SQLAlchemy (SQLite, PostgreSQL-ready) · Sentence-Transformers `all-MiniLM-L6-v2` · scikit-learn (TF-IDF, agglomerative, HDBSCAN) · React + TypeScript + Vite |
| **Data** | `data/sample_synthetic.csv`: **synthetic** stream with 10 injected incidents with known onset times (see [data card](docs/data-card.md)) |

## Results (synthetic test period, chronological replay)

Detector parameters were tuned on the validation period (days 60–104). The test period (days 105–149) was scored **once**. All numbers come from `experiments/evaluate.py` → [`results/evaluation.md`](results/evaluation.md). They are measured on **synthetic** data and do not show real-world performance.

<!-- RESULTS:START -->
| Method | Incident recall | Precision | False alerts/day | Median delay (days) | Runtime (tuning, s) | Notes |
|---|---|---|---|---|---|---|
| Keyword + fixed threshold | 0.25 | 1.0 | 0.0 | 3 | 0.05 | Baseline |
| Keyword + robust MAD | 0.5 | 1.0 | 0.0 | 3 | 1.17 | Ablation: detector without semantics |
| TF-IDF clusters + robust MAD | 0.5 | 0.312 | 0.244 | 3 | 5.98 | Ablation: lexical vs semantic |
| Embeddings + fixed threshold | 0.75 | 0.375 | 0.111 | 3 | 0.06 | Semantic effect |
| Embeddings + mean/std | 0.0 | 0.0 | 0.0 | n/a | 0.9 | Detector comparison |
| Embeddings + robust MAD | 0.75 | 0.75 | 0.022 | 2 | 3.32 | Candidate method |
| Embeddings + seasonal MAD | 0.75 | 0.75 | 0.022 | 2 | 1.5 | Seasonality variant |
| Embeddings (HDBSCAN discovery) + robust MAD | 0.5 | 0.5 | 0.044 | 3 | 3.19 | Ablation: clustering method |
<!-- RESULTS:END -->

Main findings (details and caveats in [docs/evaluation.md](docs/evaluation.md)):
* Embeddings + a robust rolling median/MAD detector gave the best balance of recall and precision on validation and test. The test period has only 4 incidents, so each one moves recall by 0.25. Treat the differences as indicative, not statistically significant.
* The keyword baseline is very precise but misses more incidents. New issue types end up in the catch-all 'other' group or are diluted in broad keyword groups.
* The rolling mean/std detector was too conservative once tuned and found nothing in the test period.
* On hand-labelled pairs, MiniLM separates paraphrases better than TF-IDF, but both are fooled by polarity flips ("coupon worked" vs "coupon not working").

* **Alert-hit definition:** an alert counts as a hit only if incident messages explain at least 50% of the increase over the baseline. This replaced an earlier total-count rule after error analysis. Everything was re-run, and the candidate method's numbers did not change (disclosed in [docs/evaluation.md](docs/evaluation.md#scoring)).

![test metrics](results/test_metrics.png)

## Quick start (Windows PowerShell; macOS/Linux commands in comments)

```powershell
# 1. Python environment
python -m venv .venv
.venv\Scripts\Activate.ps1                      # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Tests (51 tests; the one marked "slow" downloads the ~90 MB MiniLM model once)
cd backend
pytest -q                                        # or: pytest -q -m "not slow"

# 3. Reproduce data + experiments (~1 min on CPU after the model is cached)
cd ..
python experiments/generate_synthetic.py         # deterministic (seed 7)
python experiments/evaluate.py                   # writes results/evaluation.{json,md} + plots

# 4. Build the UI once, then run everything from one server
cd frontend; npm install; npm run build; cd ..
cd backend
uvicorn app.main:app --port 8000                 # open http://localhost:8000  (API docs: /docs)
```

Frontend development with hot reload: run `uvicorn` as above, then `cd frontend && npm run dev` and open http://localhost:5173 (Vite proxies `/api` to port 8000).

Optional container: `docker compose up --build` (the Dockerfile is provided but was **not** tested in the development environment).

### Demo walkthrough
1. **Data** → upload `data/sample_synthetic.csv` → read the validation report (accepted, rejected, duplicates, time coverage).
2. **Runs** → keep the defaults (MiniLM, agglomerative clustering, robust MAD detector, daily windows) → *Start analysis*. The status moves through queued → running (stage shown) → completed.
3. **Clusters** → browse groups, their timelines and messages. Noise/unassigned messages are listed separately.
4. **Alerts** → open an alert to see why it fired (observed vs baseline, threshold, window, detector version), the grounded summary and the representative messages. Then record a review decision.
5. **Evaluation** → the replay results from `results/evaluation.json`.

Screenshots of the running app (captured from the live system) are in [`docs/screenshots/`](docs/screenshots/).

## How it works

```
CSV upload → validation (schema, UTC timestamps, duplicates, reason codes) → conservative cleaning (original kept, PII redacted)
  → embeddings (MiniLM, cached by content hash + model version) → clustering (run-specific ids, explicit noise)
  → time buckets (hour/day/week, zero-filled) → detector (fixed / mean-std / median-MAD, seasonal, persistence, prior data only)
  → evidence bundle + template summary with grounding checks → alert stored → human review
```

The architecture, data flow and design decisions are in [docs/architecture.md](docs/architecture.md). Model choices and limitations are in [docs/model-card.md](docs/model-card.md).

**Two analysis modes, deliberately separated**
* *Dashboard runs* (`POST /api/runs`) cluster the whole uploaded dataset at once. This is retrospective exploration: clusters are formed using all messages, including later ones.
* *Chronological replay* (`experiments/replay.py`) is used for every detection claim. Clusters are fitted on history only. New messages are assigned to existing clusters or held in a buffer from which new topics are discovered day by day. Detectors see only prior windows. Tests check that the future cannot change past results.

## Repository layout

```
backend/app/        FastAPI app: api/ (routes) · schemas/ (Pydantic) · services/ (NLP pipeline) · db/ (ORM, repository) · workers/ (job lifecycle)
backend/tests/      pytest suite: validation, preprocessing, embeddings, clustering, aggregation, detection, evidence, replay, API integration
frontend/src/       React + TS: api/ (typed client) · types/ · pages/ · components/ · charts/
experiments/        generate_synthetic.py · baseline_keywords.py · baseline_tfidf.py · similarity_eval.py · replay.py · evaluate.py
data/               sample_synthetic.csv · incidents.csv (onset labels) · paraphrase_pairs.csv · README.md
results/            evaluation.json/.md + plots (generated)
docs/               architecture · data card · model card · evaluation report · screenshots
```

## API

| Method & route | Purpose |
|---|---|
| `POST /api/datasets/upload` | Upload and validate a CSV (multipart `file`, optional `name`, `assume_utc`) |
| `GET /api/datasets`, `GET /api/datasets/{id}`, `DELETE /api/datasets/{id}` | Dataset metadata + quality report; deletion removes all derived data |
| `POST /api/runs` | Create an analysis run (idempotent for the same dataset + config unless `force`) and start background work |
| `GET /api/runs`, `GET /api/runs/{id}` | Status (`queued/running/completed/failed`), stage, safe error, retries, config, model id, timings |
| `GET /api/runs/{id}/clusters` | Paginated clusters with keywords and representative ids |
| `GET /api/runs/{id}/clusters/{cid}/messages` | Paginated messages (`cid=-1` for noise) |
| `GET /api/runs/{id}/timeline?cluster_id=` | Time-series buckets |
| `GET /api/alerts`, `GET /api/alerts/{id}` | Filter alerts; read rationale + evidence + summary + reviews |
| `POST /api/alerts/{id}/review` | Save `confirmed / false_alarm / duplicate / needs_review` with a note |
| `GET /api/runs/{id}/export` | JSON export of clusters + alerts (no secrets or internal paths) |
| `GET /api/health`, `GET /api/evaluation` | Health check; evaluation results |

Interactive OpenAPI documentation is served at `http://localhost:8000/docs`.

## Configuration
Environment variables are documented in [`.env.example`](.env.example): database URL, cache directory, upload size/row limits, default model and CORS origins. No API keys are required. No data is sent to external services; the only network access is the one-time model download from Hugging Face.

## Limitations
* Evaluation uses synthetic data with known onsets. Real public feedback rarely has reliable incident-onset labels, so no real-world early-warning claim is made.
* Small test set (4 incidents), so metrics have high variance.
* Single-process prototype: background jobs run in FastAPI's thread pool rather than Celery/Redis. There is no authentication; add auth and workspace ownership before any deployment with real user data.
* Agglomerative clustering is O(n²) in memory and limited to 20,000 messages. HDBSCAN is available for larger data.
* Summaries are template-based. An optional generator hook exists, but no LLM was used or evaluated.

See [docs/evaluation.md](docs/evaluation.md) for the full error analysis.
