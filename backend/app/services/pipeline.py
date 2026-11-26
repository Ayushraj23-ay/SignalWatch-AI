"""Batch analysis pipeline: embed -> cluster -> aggregate -> detect -> explain.

Callable from scripts and from the background worker (guide 4.2). Pure
function of (messages, config): it does no database I/O.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from app.services.aggregation import bucket_delta, build_time_series
from app.services.clustering import ClusteringConfig, ClusteringResult, cluster_embeddings
from app.services.detection import CandidateAlert, DetectorConfig, detect_all
from app.services.embeddings import EmbeddingCache, embed_with_cache, get_embedder
from app.services.evidence import MissingEvidenceError, build_evidence_bundle
from app.services.summarization import summarize

PIPELINE_VERSION = "1.0"


@dataclass
class RunConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    window: str = "day"

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return cls(
            embedding_model=d.get("embedding_model", cls.embedding_model),
            clustering=ClusteringConfig(**d.get("clustering", {})),
            detector=DetectorConfig(**d.get("detector", {})),
            window=d.get("window", "day"),
        )

    def to_dict(self) -> dict:
        return {
            "embedding_model": self.embedding_model,
            "clustering": self.clustering.to_dict(),
            "detector": self.detector.to_dict(),
            "window": self.window,
            "pipeline_version": PIPELINE_VERSION,
        }


@dataclass
class PipelineOutput:
    model_id: str
    clustering: ClusteringResult
    counts: pd.DataFrame
    alerts: list[tuple[CandidateAlert, dict, dict]]  # (alert, evidence bundle, summary)
    metrics: dict


def run_pipeline(
    messages: pd.DataFrame,
    config: RunConfig,
    cache_dir: Path | None = None,
    on_stage: Callable[[str], None] = lambda s: None,
) -> PipelineOutput:
    """``messages`` columns: message_id, cleaned_text, timestamp, source, content_hash."""
    if messages.empty:
        raise ValueError("Dataset has no valid messages to analyse.")
    messages = messages.sort_values("timestamp").reset_index(drop=True)
    timings: dict[str, float] = {}

    on_stage("embedding")
    t0 = time.perf_counter()
    embedder = get_embedder(config.embedding_model)
    vecs, emb_metrics = embed_with_cache(
        embedder,
        messages["cleaned_text"].tolist(),
        messages["content_hash"].tolist(),
        EmbeddingCache(cache_dir) if cache_dir else None,
    )
    timings["embedding_s"] = time.perf_counter() - t0

    on_stage("clustering")
    t0 = time.perf_counter()
    result = cluster_embeddings(vecs, messages["message_id"].tolist(), messages["cleaned_text"].tolist(), config.clustering)
    timings["clustering_s"] = time.perf_counter() - t0

    on_stage("aggregation")
    counts = build_time_series(messages["timestamp"], result.labels, config.window)
    delta = bucket_delta(config.window)

    on_stage("detection")
    t0 = time.perf_counter()
    raw_alerts = detect_all(counts, config.detector, delta) if not counts.empty else []
    timings["detection_s"] = time.perf_counter() - t0

    on_stage("evidence")
    by_id = {c.cluster_id: c for c in result.clusters}
    explained = []
    for a in raw_alerts:
        mask = result.labels == a.cluster_id
        c = by_id[a.cluster_id]
        try:
            bundle = build_evidence_bundle(a, None, c.label, messages[mask], vecs[mask], c.centroid)
        except MissingEvidenceError:
            continue  # never persist an alert we cannot support with messages
        explained.append((a, bundle, summarize(bundle)))

    metrics = {
        **{k: round(v, 3) for k, v in timings.items()},
        "embedding": emb_metrics,
        "n_messages": int(len(messages)),
        "n_clusters": len(result.clusters),
        "n_noise": len(result.noise_ids),
        "n_alerts": len(explained),
        "n_buckets": int(len(counts)),
    }
    return PipelineOutput(embedder.model_id, result, counts, explained, metrics)
