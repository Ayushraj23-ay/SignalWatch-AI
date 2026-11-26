# SignalWatch AI - evaluation results (auto-generated)

Generated 2026-11-26T15:10:43.894802+00:00 by `experiments/evaluate.py`. Dataset: **synthetic** (6808 messages, 150 days). Results on synthetic data do not prove real-world performance.

Caveats: the test period contains only 4 incidents (each = 0.25 recall), so differences are indicative, not significant. Alert-hit rule: an alert counts as a true positive only if incident messages explain >= 50% of its excess volume over baseline (this rule replaced an earlier total-count rule during error analysis; see docs/evaluation.md).

## 1. Embedding similarity on hand-labelled pairs

| Model | ROC-AUC (all) | ROC-AUC (hard negatives) | mean sim paraphrase | mean sim non-paraphrase |
|---|---|---|---|---|
| tfidf-svd128 | 0.34 | 0.173 | 0.321 | 0.472 |
| sentence-transformers/all-MiniLM-L6-v2@st6.3.0 | 0.585 | 0.447 | 0.598 | 0.506 |

Most similar non-paraphrase pairs (MiniLM):

- "coupon code is not working" vs "coupon code worked perfectly" -> 0.926
- "my parcel is late by a week" vs "my parcel arrived a week early" -> 0.838
- "charged twice for one order" vs "charged once but order missing" -> 0.811

## 2. Batch clustering quality (labels = issue_label)

| Split | Method | clusters | pairwise P | pairwise R | pairwise F1 | ARI | NMI | noise | seconds |
|---|---|---|---|---|---|---|---|---|---|
| validation | TF-IDF + agglomerative(0.6) | 76 | 0.9708 | 0.1254 | 0.2221 | 0.2039 | 0.6949 | 0.0299 | 0.44 |
| validation | MiniLM + agglomerative(0.6) | 41 | 0.8626 | 0.3422 | 0.49 | 0.4594 | 0.6871 | 0.021 | 0.7 |
| validation | MiniLM + HDBSCAN(mcs=25) | 35 | 0.6381 | 0.2039 | 0.3091 | 0.274 | 0.6092 | 0.1987 | 0.24 |
| test | TF-IDF + agglomerative(0.6) | 73 | 0.9824 | 0.126 | 0.2233 | 0.2057 | 0.6935 | 0.0608 | 0.23 |
| test | MiniLM + agglomerative(0.6) | 42 | 0.8323 | 0.2986 | 0.4395 | 0.4091 | 0.6542 | 0.0217 | 0.62 |
| test | MiniLM + HDBSCAN(mcs=25) | 26 | 0.6375 | 0.2533 | 0.3626 | 0.3251 | 0.6103 | 0.1766 | 0.26 |

## 3. Detection - chronological replay, TEST period (parameters tuned on validation)

| Method | Incident recall | Precision | F1 | False alerts/day | Median delay (days) | Alerts | Missed | Notes |
|---|---|---|---|---|---|---|---|---|
| Keyword + fixed threshold | 0.25 | 1.0 | 0.4 | 0.0 | 3.000 | 1 | INC-07, INC-09, INC-10 | Baseline |
| Keyword + robust MAD | 0.5 | 1.0 | 0.667 | 0.0 | 3.000 | 2 | INC-07, INC-10 | Ablation: detector without semantics |
| TF-IDF clusters + robust MAD | 0.5 | 0.312 | 0.385 | 0.244 | 3.000 | 16 | INC-09, INC-10 | Ablation: lexical vs semantic |
| Embeddings + fixed threshold | 0.75 | 0.375 | 0.5 | 0.111 | 3.000 | 8 | INC-10 | Semantic effect |
| Embeddings + mean/std | 0.0 | 0.0 | 0.0 | 0.0 | n/a | 0 | INC-07, INC-08, INC-09, INC-10 | Detector comparison |
| Embeddings + robust MAD | 0.75 | 0.75 | 0.75 | 0.022 | 2.000 | 4 | INC-10 | Candidate method |
| Embeddings + seasonal MAD | 0.75 | 0.75 | 0.75 | 0.022 | 2.000 | 4 | INC-10 | Seasonality variant |
| Embeddings (HDBSCAN discovery) + robust MAD | 0.5 | 0.5 | 0.5 | 0.044 | 3.000 | 4 | INC-09, INC-10 | Ablation: clustering method |

Validation-period scores (used for tuning):

| Method | Recall | Precision | F1 | FA/day | chosen params |
|---|---|---|---|---|---|
| Keyword + fixed threshold | 0.25 | 1.0 | 0.4 | 0.0 | `{'threshold': 20}` |
| Keyword + robust MAD | 0.75 | 1.0 | 0.857 | 0.0 | `{'k': 3, 'min_count': 3, 'persistence': 2, 'window': 14, 'min_history': 7}` |
| TF-IDF clusters + robust MAD | 0.75 | 0.5 | 0.6 | 0.111 | `{'k': 3, 'min_count': 3, 'persistence': 1, 'window': 14, 'min_history': 7}` |
| Embeddings + fixed threshold | 0.75 | 0.375 | 0.5 | 0.111 | `{'threshold': 8}` |
| Embeddings + mean/std | 0.5 | 1.0 | 0.667 | 0.0 | `{'k': 5, 'min_count': 3, 'window': 14, 'min_history': 7}` |
| Embeddings + robust MAD | 1.0 | 1.0 | 1.0 | 0.0 | `{'k': 5, 'min_count': 3, 'persistence': 1, 'window': 14, 'min_history': 7}` |
| Embeddings + seasonal MAD | 1.0 | 0.714 | 0.833 | 0.044 | `{'k': 5, 'min_count': 3, 'seasonal_period': 7, 'window': 6, 'min_history': 4}` |
| Embeddings (HDBSCAN discovery) + robust MAD | 0.5 | 1.0 | 0.667 | 0.0 | `{'k': 3, 'min_count': 8, 'persistence': 1, 'window': 14, 'min_history': 7}` |

Delay = day of first qualifying alert - onset day (0 = alert at the end of the onset day).

## 4. Error analysis (test period)

### Embeddings + robust MAD

Missed incidents: INC-10

False alerts:
- 2026-05-06 group 'refund / return / days' observed 10 (baseline 2.0): ['refund pending for 10 days after return pickup', 'return picked up but refund still processing', 'ugh please process my refund of 899 rupees thanks']

True alerts:
- 2026-04-29 INC-07 via 'cart / items / cart items' (count 6)
- 2026-05-09 INC-08 via 'refund / return / days' (count 15)
- 2026-05-18 INC-09 via 'tracking / order / track' (count 6)

### Keyword + fixed threshold

Missed incidents: INC-07, INC-09, INC-10

False alerts:
- none

True alerts:
- 2026-05-09 INC-08 via 'refund' (count 22)

## 5. Runtime

```json
{
  "embedding_minilm": {
    "model_id": "sentence-transformers/all-MiniLM-L6-v2@st6.3.0",
    "n_texts": 6808,
    "n_encoded": 0,
    "n_cache_hits": 6808,
    "seconds": 0.036,
    "seconds_including_model_load": 0.04
  },
  "tfidf_fit_transform_s": 0.51,
  "keyword_grouping_s": 0.04,
  "minilm_replay_s": 1.09,
  "minilm_hdbscan_discovery_replay_s": 0.95,
  "tfidf_replay_s": 0.42,
  "total_s": 32.4
}
```

Environment: {'python': '3.14.7', 'platform': 'Windows-11-10.0.26300-SP0', 'seed': 42, 'git_revision': None}
