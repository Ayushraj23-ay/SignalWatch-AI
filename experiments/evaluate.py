"""End-to-end evaluation (guide section 16). Usage: python experiments/evaluate.py

1. Embedding similarity check on hand-labelled pairs.
2. Batch clustering quality (pairwise F1 / ARI / NMI) on validation and test periods.
3. Causal chronological replay for each method; detector parameters are
   tuned on the VALIDATION period only, then the TEST period is scored ONCE.
4. Error analysis (false alerts, missed incidents) + plots.

Outputs: results/evaluation.json, results/evaluation.md, results/*.png
All numbers are computed here; nothing is hand-entered.
"""
from __future__ import annotations

import itertools
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.services.clustering import ClusteringConfig, cluster_embeddings, cluster_keywords, pairwise_scores  # noqa: E402
from app.services.detection import DetectorConfig  # noqa: E402
from app.services.embeddings import EmbeddingCache, SentenceTransformerEmbedder, embed_with_cache  # noqa: E402
from app.services.validation import validate_csv  # noqa: E402
from baseline_keywords import GROUP_NAMES, keyword_groups  # noqa: E402
from baseline_tfidf import tfidf_vectors  # noqa: E402
from replay import causal_cluster_replay, evaluate_alerts, replay_detect, static_groups_state  # noqa: E402
import similarity_eval  # noqa: E402

SEED = 42
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPLITS = {"history": (0, 60), "validation": (60, 105), "test": (105, 150)}
RESULTS = ROOT / "results"

# Detector search spaces (tuned on validation only).
GRIDS = {
    "fixed_threshold": [dict(name="fixed_threshold", threshold=t) for t in (4, 6, 8, 10, 12, 15, 20, 25)],
    "mean_std": [dict(name="mean_std", k=k, min_count=m, window=14, min_history=7) for k, m in itertools.product((2, 3, 4, 5), (3, 5, 8))],
    "robust_mad": [
        dict(name="robust_mad", k=k, min_count=m, persistence=p, window=14, min_history=7)
        for k, m, p in itertools.product((2, 3, 4, 5), (3, 5, 8), (1, 2))
    ],
    "seasonal_mad": [
        dict(name="robust_mad", k=k, min_count=m, seasonal_period=7, window=6, min_history=4)
        for k, m in itertools.product((2, 3, 4, 5), (3, 5, 8))
    ],
}


def load_data():
    r = validate_csv((ROOT / "data" / "sample_synthetic.csv").read_bytes(), "sample_synthetic.csv")
    df = pd.DataFrame(r.records).sort_values("timestamp").reset_index(drop=True)
    start = df.timestamp.min().floor("D")
    df["day"] = ((df.timestamp - start) / pd.Timedelta(days=1)).astype(int)
    inc = pd.read_csv(ROOT / "data" / "incidents.csv")
    incidents = [
        {
            "incident_id": x.incident_id,
            "label": x.issue_label,
            "type": x.type,
            "onset_day": int((pd.Timestamp(x.incident_start_time) - start) / pd.Timedelta(days=1)),
            "end_day": int((pd.Timestamp(x.incident_end_time) - start) / pd.Timedelta(days=1)) - 1,
        }
        for x in inc.itertuples()
    ]
    return df, incidents, start, r.report


def tune_and_test(state, days, inc_ids, incidents, grid):
    """Pick the config with best validation F1 (tie: fewer false alerts), then score test once."""
    va, te = SPLITS["validation"], SPLITS["test"]
    best = None
    for params in grid:
        cfg = DetectorConfig(**params)
        m = evaluate_alerts(replay_detect(state, cfg, *va), state, days, inc_ids, incidents, *va)
        key = (m["f1"], -m["false_alerts"])
        if best is None or key > best[0]:
            best = (key, params, m)
    _, params, val_m = best
    test_alerts = replay_detect(state, DetectorConfig(**params), *te)
    test_m = evaluate_alerts(test_alerts, state, days, inc_ids, incidents, *te)
    return params, val_m, test_m


def public(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def main() -> None:
    t_all = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    np.random.seed(SEED)
    df, incidents, start, quality = load_data()
    texts, days = df.cleaned_text.tolist(), df.day.to_numpy()
    inc_ids = df.incident_id.fillna("").to_numpy()
    n_days = int(days.max()) + 1
    hist_end = SPLITS["history"][1]
    out: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {"file": "data/sample_synthetic.csv", "synthetic": True, "messages": len(df), "days": n_days,
                    "splits": SPLITS, "incidents": incidents, "quality_report": {k: quality[k] for k in ("accepted", "rejected", "reasons")}},
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "seed": SEED},
    }
    try:
        out["environment"]["git_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        out["environment"]["git_revision"] = None

    print("[1/4] similarity check")
    out["similarity"] = similarity_eval.run(ST_MODEL)

    print("[2/4] embeddings")
    t0 = time.perf_counter()
    st = SentenceTransformerEmbedder(ST_MODEL)
    st_vecs, emb_metrics = embed_with_cache(st, texts, df.content_hash.tolist(), EmbeddingCache(ROOT / ".cache"))
    emb_metrics["seconds_including_model_load"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    tf_vecs = tfidf_vectors(texts, days < hist_end)  # fitted on history only
    out["runtime"] = {"embedding_minilm": emb_metrics, "tfidf_fit_transform_s": round(time.perf_counter() - t0, 2)}

    print("[3/4] batch clustering quality")
    cl_methods = {
        "TF-IDF + agglomerative(0.6)": (tf_vecs, ClusteringConfig(method="threshold", min_cluster_size=15, distance_threshold=0.6)),
        "MiniLM + agglomerative(0.6)": (st_vecs, ClusteringConfig(method="threshold", min_cluster_size=15, distance_threshold=0.6)),
        "MiniLM + HDBSCAN(mcs=25)": (st_vecs, ClusteringConfig(method="hdbscan", min_cluster_size=25, min_samples=5, pca_components=32)),
    }
    out["clustering"] = {}
    for split in ("validation", "test"):
        a, b = SPLITS[split]
        mask = (days >= a) & (days < b)
        for name, (vecs, cfg) in cl_methods.items():
            t0 = time.perf_counter()
            res = cluster_embeddings(vecs[mask], df.message_id[mask].tolist(), [t for t, m in zip(texts, mask) if m], cfg)
            sc = pairwise_scores(df.issue_label[mask].to_numpy(), res.labels)
            sc.update(n_clusters=len(res.clusters), seconds=round(time.perf_counter() - t0, 2))
            out["clustering"].setdefault(split, {})[name] = sc

    print("[4/4] chronological replay + detection")
    t0 = time.perf_counter()
    states = {"keyword": static_groups_state(keyword_groups(texts), days, n_days)}
    rt = {"keyword_grouping_s": round(time.perf_counter() - t0, 2)}
    base = ClusteringConfig(method="threshold", min_cluster_size=15, distance_threshold=0.6)
    for name, vecs, new_cfg in [
        ("minilm", st_vecs, ClusteringConfig(method="threshold", min_cluster_size=5, distance_threshold=0.5)),
        ("minilm_hdbscan_discovery", st_vecs, ClusteringConfig(method="hdbscan", min_cluster_size=5, min_samples=3, pca_components=None)),
        ("tfidf", tf_vecs, ClusteringConfig(method="threshold", min_cluster_size=5, distance_threshold=0.5)),
    ]:
        t0 = time.perf_counter()
        states[name] = causal_cluster_replay(vecs, days, texts, hist_end, n_days, base, assign_sim=0.5, new_cfg=new_cfg)
        rt[f"{name}_replay_s"] = round(time.perf_counter() - t0, 2)
    out["runtime"].update(rt)

    methods = [
        ("Keyword + fixed threshold", "keyword", "fixed_threshold", "Baseline"),
        ("Keyword + robust MAD", "keyword", "robust_mad", "Ablation: detector without semantics"),
        ("TF-IDF clusters + robust MAD", "tfidf", "robust_mad", "Ablation: lexical vs semantic"),
        ("Embeddings + fixed threshold", "minilm", "fixed_threshold", "Semantic effect"),
        ("Embeddings + mean/std", "minilm", "mean_std", "Detector comparison"),
        ("Embeddings + robust MAD", "minilm", "robust_mad", "Candidate method"),
        ("Embeddings + seasonal MAD", "minilm", "seasonal_mad", "Seasonality variant"),
        ("Embeddings (HDBSCAN discovery) + robust MAD", "minilm_hdbscan_discovery", "robust_mad", "Ablation: clustering method"),
    ]
    out["detection"] = []
    errors = {}
    for label, state_key, grid_key, note in methods:
        t0 = time.perf_counter()
        params, val_m, test_m = tune_and_test(states[state_key], days, inc_ids, incidents, GRIDS[grid_key])
        out["detection"].append({"method": label, "note": note, "chosen_params": params, "validation": public(val_m),
                                 "test": public(test_m), "tuning_s": round(time.perf_counter() - t0, 2),
                                 "n_groups": int(states[state_key].counts.shape[0])})
        errors[label] = (state_key, test_m)
        print(f"   {label:45s} val F1={val_m['f1']:.2f}  test recall={test_m['incident_recall']:.2f} precision={test_m['precision']:.2f} FA/day={test_m['false_alerts_per_day']:.2f}")

    # ---- error analysis for the candidate method ----
    def group_name(state_key, c):
        if state_key == "keyword":
            return GROUP_NAMES[c]
        members = [t for t, l in zip(texts, states[state_key].labels) if l == c][:400]
        kws = cluster_keywords(members + ["x"], np.array([0] * len(members) + [1]))[0]
        return " / ".join(kws[:3])

    def examples(state_key, c, d, k=3):
        mask = (states[state_key].labels == c) & (days == d)
        return df.cleaned_text[mask].head(k).tolist()

    out["error_analysis"] = {}
    for label in ("Embeddings + robust MAD", "Keyword + fixed threshold"):
        sk, m = errors[label]
        out["error_analysis"][label] = {
            "false_alerts": [
                {"day": a.day, "date": str((start + pd.Timedelta(days=a.day)).date()), "group": group_name(sk, a.cluster),
                 "observed": a.observed, "baseline": None if np.isnan(a.baseline) else round(a.baseline, 2),
                 "examples": examples(sk, a.cluster, a.day)}
                for a in m["_fp_alerts"][:10]
            ],
            "missed_incidents": m["missed"],
            "true_alerts": [{"incident": i, "date": str((start + pd.Timedelta(days=a.day)).date()), "group": group_name(sk, a.cluster),
                             "observed": a.observed} for a, i in m["_tp_alerts"][:12]],
        }
    out["runtime"]["total_s"] = round(time.perf_counter() - t_all, 1)
    make_plots(df, incidents, states["minilm"], out, start, days)
    (RESULTS / "evaluation.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    (RESULTS / "evaluation.md").write_text(to_markdown(out), encoding="utf-8")
    print(f"done in {out['runtime']['total_s']}s -> results/")


def make_plots(df, incidents, state, out, start, days):
    # 1) total volume with incident onsets
    fig, ax = plt.subplots(figsize=(11, 3.2))
    daily = np.bincount(days)
    ax.plot(daily, color="#4a6fa5", lw=1.2, label="all messages / day")
    for i in incidents:
        ax.axvspan(i["onset_day"], i["end_day"] + 1, color="#d1495b", alpha=0.18)
        ax.text(i["onset_day"], daily.max() * 0.98, i["incident_id"][-2:], fontsize=7, color="#9b2335")
    for name, (a, b) in SPLITS.items():
        ax.axvline(a, color="grey", ls=":", lw=0.8)
        ax.text(a + 1, daily.min(), name, fontsize=8, color="grey")
    ax.set(xlabel=f"day (day 0 = {start.date()})", ylabel="messages", title="Synthetic stream: daily volume, shaded = injected incidents")
    fig.tight_layout()
    fig.savefig(RESULTS / "stream_volume.png", dpi=130)
    plt.close(fig)

    # 2) test-period metrics per method
    rows = out["detection"]
    names = [r["method"] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4))
    y = np.arange(len(rows))
    ax.barh(y - 0.2, [r["test"]["incident_recall"] for r in rows], 0.4, label="incident recall", color="#2e86ab")
    ax.barh(y + 0.2, [r["test"]["precision"] for r in rows], 0.4, label="alert precision", color="#f6ae2d")
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_title("Test period (scored once, parameters tuned on validation)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "test_metrics.png", dpi=130)
    plt.close(fig)

    # 3) example cluster timeline for the first detected test incident (candidate method)
    cand = next(r for r in rows if r["method"] == "Embeddings + robust MAD")
    if cand["test"]["detected"]:
        inc_id = cand["test"]["detected"][0]
        inc = next(i for i in incidents if i["incident_id"] == inc_id)
        inc_mask = df.incident_id.fillna("").to_numpy() == inc_id
        c = np.bincount(state.labels[inc_mask][state.labels[inc_mask] >= 0]).argmax()
        series = state.counts[c]
        cfg = DetectorConfig(**cand["chosen_params"])
        from app.services.detection import score
        thr = [score(series[:d], series[d], cfg).threshold if d >= state.born_day[c] else np.nan for d in range(len(series))]
        fig, ax = plt.subplots(figsize=(11, 3.2))
        ax.bar(range(len(series)), series, color="#4a6fa5", label=f"cluster {c} daily count")
        ax.plot(thr, color="#d1495b", lw=1, label="detector threshold (prior data only)")
        ax.axvspan(inc["onset_day"], inc["end_day"] + 1, color="#d1495b", alpha=0.15, label=f"{inc_id} ({inc['label']})")
        ax.axvline(state.born_day[c], color="green", ls="--", lw=0.8, label="cluster discovered")
        ax.set(xlabel="day", ylabel="messages", title=f"Example: cluster timeline around {inc_id}")
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        fig.savefig(RESULTS / "example_incident_timeline.png", dpi=130)
        plt.close(fig)


def fmt(x):
    return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def to_markdown(out: dict) -> str:
    L = ["# SignalWatch AI - evaluation results (auto-generated)", "",
         f"Generated {out['generated_at']} by `experiments/evaluate.py`. Dataset: **synthetic** "
         f"({out['dataset']['messages']} messages, {out['dataset']['days']} days). Results on synthetic data do not prove real-world performance.", "",
         "Caveats: the test period contains only 4 incidents (each = 0.25 recall), so differences are indicative, not significant. Alert-hit rule: an alert counts as a true positive only if incident messages explain >= 50% of its excess volume over baseline (this rule replaced an earlier total-count rule during error analysis; see docs/evaluation.md).", "",
         "## 1. Embedding similarity on hand-labelled pairs", "",
         "| Model | ROC-AUC (all) | ROC-AUC (hard negatives) | mean sim paraphrase | mean sim non-paraphrase |", "|---|---|---|---|---|"]
    for s in out["similarity"]:
        L.append(f"| {s['model']} | {s['roc_auc']} | {s['roc_auc_hard_negatives_only']} | {s['mean_sim_paraphrase']} | {s['mean_sim_non_paraphrase']} |")
    L += ["", "Most similar non-paraphrase pairs (MiniLM):", ""]
    L += [f"- \"{p['a']}\" vs \"{p['b']}\" -> {p['sim']}" for p in out["similarity"][1]["most_similar_non_paraphrases"]]
    L += ["", "## 2. Batch clustering quality (labels = issue_label)", "",
          "| Split | Method | clusters | pairwise P | pairwise R | pairwise F1 | ARI | NMI | noise | seconds |", "|---|---|---|---|---|---|---|---|---|---|"]
    for split, d in out["clustering"].items():
        for name, s in d.items():
            L.append(f"| {split} | {name} | {s['n_clusters']} | {s['pairwise_precision']} | {s['pairwise_recall']} | {s['pairwise_f1']} | {s['ari']} | {s['nmi']} | {s['noise_fraction']} | {s['seconds']} |")
    L += ["", "## 3. Detection - chronological replay, TEST period (parameters tuned on validation)", "",
          "| Method | Incident recall | Precision | F1 | False alerts/day | Median delay (days) | Alerts | Missed | Notes |", "|---|---|---|---|---|---|---|---|---|"]
    for r in out["detection"]:
        t = r["test"]
        L.append(f"| {r['method']} | {t['incident_recall']} | {t['precision']} | {t['f1']} | {t['false_alerts_per_day']} | {fmt(t['median_delay_days'])} | {t['n_alerts']} | {', '.join(t['missed']) or '-'} | {r['note']} |")
    L += ["", "Validation-period scores (used for tuning):", "",
          "| Method | Recall | Precision | F1 | FA/day | chosen params |", "|---|---|---|---|---|---|"]
    for r in out["detection"]:
        v = r["validation"]
        p = {k: val for k, val in r["chosen_params"].items() if k != "name"}
        L.append(f"| {r['method']} | {v['incident_recall']} | {v['precision']} | {v['f1']} | {v['false_alerts_per_day']} | `{p}` |")
    L += ["", "Delay = day of first qualifying alert - onset day (0 = alert at the end of the onset day).", "",
          "## 4. Error analysis (test period)", ""]
    for name, e in out["error_analysis"].items():
        L += [f"### {name}", "", f"Missed incidents: {', '.join(e['missed_incidents']) or 'none'}", "", "False alerts:"]
        L += [f"- {a['date']} group '{a['group']}' observed {a['observed']} (baseline {a['baseline']}): {a['examples']}" for a in e["false_alerts"]] or ["- none"]
        L += ["", "True alerts:"] + [f"- {a['date']} {a['incident']} via '{a['group']}' (count {a['observed']})" for a in e["true_alerts"]] + [""]
    L += ["## 5. Runtime", "", "```json", json.dumps(out["runtime"], indent=2), "```", "",
          f"Environment: {out['environment']}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
