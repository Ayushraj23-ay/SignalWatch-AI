"""FastAPI entry point: ``uvicorn app.main:app --reload`` (run from backend/)."""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import alerts, datasets, runs
from app.config import PROJECT_DIR, settings
from app.db.session import init_engine

logging.basicConfig(level=logging.INFO, format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
RESULTS_DIR = PROJECT_DIR / "results"
FRONTEND_DIST = PROJECT_DIR / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_engine()
    yield


app = FastAPI(title="SignalWatch AI", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["*"], allow_headers=["*"])
app.include_router(datasets.router)
app.include_router(runs.router)
app.include_router(alerts.router)


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    # Stable error code + field locations; never echo uploaded content back.
    errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": {"code": "INVALID_REQUEST", "message": "Invalid request.", "errors": errors}})


@app.get("/api/health", tags=["meta"])
def health():
    return {"status": "ok", "version": app.version}


@app.get("/api/evaluation", tags=["meta"])
def evaluation_results():
    """Serves results produced by experiments/evaluate.py (never hardcoded)."""
    path = RESULTS_DIR / "evaluation.json"
    if not path.exists():
        return JSONResponse(status_code=404, content={"detail": {"code": "NOT_FOUND", "message": "Run experiments/evaluate.py first."}})
    return json.loads(path.read_text(encoding="utf-8"))


# Serve the built React app (npm run build) so a single server hosts the demo.
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        return FileResponse(FRONTEND_DIST / "index.html")
