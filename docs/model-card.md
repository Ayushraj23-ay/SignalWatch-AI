# Model and configuration card

## Embedding model
| | |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), 384-dimensional, English |
| Why | Small (~90 MB), fast on CPU, strong general-purpose sentence similarity, permissive license (guide 9.2 step 14) |
| Version tracking | `model_id = "<name>@st<sentence-transformers version>"`, stored on every run and used as the cache key |
| Runtime (measured) | First full pipeline run on 6,808 messages (model load + encoding + clustering + detection): 56 s on the development CPU. Later runs reuse cached vectors (embedding stage ≈15 s, mostly library import) |
| Baseline | TF-IDF (word 1–2-grams, sublinear TF) + TruncatedSVD (128 dimensions), fitted on the history period only during replay |

Sanity check on 40 hand-labelled pairs (`experiments/similarity_eval.py`): MiniLM ROC-AUC 0.585 versus 0.34 for TF-IDF. On hard negatives only, both are below 0.5. The most similar non-paraphrases are polarity or negation flips ("coupon code is not working" vs "coupon code worked perfectly", cosine 0.93). **Implication:** embeddings group messages by topic, not by the exact failure mode or sentiment, which is why alerts show raw evidence for a human to check. Cosine scores are not probabilities.

## Clustering
| Setting | Value | Reason |
|---|---|---|
| Default method | Agglomerative, average linkage, cosine distance threshold 0.6, groups < 15 messages become noise | Best pairwise F1, ARI and incident capture in the validation-period comparison |
| Alternative | HDBSCAN (`min_cluster_size` 25, `min_samples` 5, PCA to 32 dimensions) | Density-based, labels noise; over-split template-like topics here |
| Replay discovery | New topics from the unassigned buffer (last 7 days): agglomerative 0.5, min 5 messages | Causal; checked by `test_replay.py` |
| Assignment | Nearest centroid if cosine ≥ 0.5, else buffer | |
| Labels | Class-based TF-IDF keywords (provisional) | Transparent |
| Representatives | Members closest to the centroid | Transparent rule (guide 10.2 step 24) |

Known issue: scikit-learn's `cluster_selection_epsilon` for HDBSCAN crashed with the installed NumPy version, so it is not exposed.

## Detectors (version 1.0)
| Name | Rule |
|---|---|
| `fixed_threshold` | alert if count ≥ T |
| `mean_std` | alert if count > mean + k·max(std, min_spread) over the previous `window` buckets |
| `robust_mad` | alert if count > median + k·max(1.4826·MAD, min_spread) |
| seasonal option | baseline = same phase of previous seasons (e.g. same weekday) |
| guards | `min_count`, `min_history`, `persistence` (consecutive exceedances) |

Default dashboard detector = parameters selected on the validation period: `robust_mad, window=14, k=5, min_count=3, min_history=7, persistence=1`.

## Summaries
Template version `template-1.0`. It separates *Observation* from *Hypothesis*, cites message ids and ends with an explicit no-root-cause statement. Grounding checks run on every summary.

## Intended use and out-of-scope use
Intended for analysts triaging feedback streams, with a human deciding every outcome. It is not for automatic remediation, not for root-cause attribution, and not for languages other than English without re-evaluation.
