"""Embedding sanity check on hand-labelled sentence pairs (guide 9.2-9.3).

data/paraphrase_pairs.csv: 20 paraphrase pairs and 20 non-paraphrase pairs
(15 deliberately hard negatives sharing words/product area, 5 unrelated),
written and labelled by the project author.
Metric: ROC-AUC of cosine similarity (does a paraphrase pair score higher
than a non-paraphrase pair?). Cosine scores are NOT probabilities.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.services.embeddings import SentenceTransformerEmbedder, TfidfEmbedder  # noqa: E402


def evaluate_pairs(embedder, pairs: pd.DataFrame) -> dict:
    a, b = embedder.encode(pairs.text_a.tolist()), embedder.encode(pairs.text_b.tolist())
    sims = (a * b).sum(1)
    y = pairs.label.to_numpy()
    hard = pairs.note.str.startswith("hard").to_numpy()
    worst = pairs.assign(sim=sims)[pairs.label == 0].nlargest(3, "sim")
    return {
        "model": embedder.model_id,
        "roc_auc": round(float(roc_auc_score(y, sims)), 3),
        "roc_auc_hard_negatives_only": round(float(roc_auc_score(y[(y == 1) | hard], sims[(y == 1) | hard])), 3),
        "mean_sim_paraphrase": round(float(sims[y == 1].mean()), 3),
        "mean_sim_non_paraphrase": round(float(sims[y == 0].mean()), 3),
        "most_similar_non_paraphrases": [
            {"a": r.text_a, "b": r.text_b, "sim": round(float(r.sim), 3)} for r in worst.itertuples()
        ],
    }


def run(st_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> list[dict]:
    pairs = pd.read_csv(ROOT / "data" / "paraphrase_pairs.csv")
    corpus = pd.read_csv(ROOT / "data" / "sample_synthetic.csv").text.tolist()
    # TF-IDF fitted on the feedback corpus (not on the test pairs) for a fair vocabulary.
    tfidf = TfidfEmbedder(n_components=128).fit(corpus)
    return [evaluate_pairs(tfidf, pairs), evaluate_pairs(SentenceTransformerEmbedder(st_model), pairs)]


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
