# Evaluation report

All numbers below are produced by `python experiments/evaluate.py`. The full auto-generated tables, chosen parameters, runtimes and error lists are in [`results/evaluation.md`](../results/evaluation.md) and `results/evaluation.json`. Dataset: **synthetic** (see the [data card](data-card.md)). Results show behaviour under controlled conditions, not real-world performance.

## 1. Experimental design (guide 16.1)
1. **Data card** written; labels are exact because incidents were injected.
2. **Chronological split**: history (days 0–59), validation (60–104), test (105–149). Never random.
3. **Baselines**: keyword groups + fixed threshold; TF-IDF clusters.
4. **Tuning on validation only**: for each method, a grid over detector parameters (fixed threshold T ∈ {4…25}; k ∈ {2,3,4,5}; min_count ∈ {3,5,8}; persistence ∈ {1,2}). The config with the best validation F1 is selected (ties broken by fewer false alerts).
5. **Test period scored once** with the selected parameters.
6. **Error analysis**: false alerts, missed incidents and cluster behaviour.
7. **Reproducibility**: seed, Python version, platform, model id and git revision (if any) are saved in `results/evaluation.json`.

### Causal replay (no temporal leakage, guide 11.3)
* Clusters are fitted on history only. Each later message joins the nearest existing centroid (cosine ≥ 0.5) or waits in a 7-day buffer. At the end of every day the buffer is clustered, and dense groups become new clusters born that day.
* A detector evaluates a cluster on day *d* only if the cluster exists by *d*, using counts from days before *d* as history.
* Tests: `test_detection.py::test_no_future_leakage` (changing future values does not change past alerts) and `test_replay.py::test_replay_past_unchanged_by_future_data` (truncating the stream does not change past assignments or counts).

### Scoring
* An alert is a **true positive** for incident *I* if it fires between *I*'s onset and end + 2 days, **and** messages of *I* explain at least 50% of the alert's excess volume (observed − baseline; the whole count for the fixed threshold). An alert that merely coincides in time with an incident is a false positive.
* *Incident recall* = incidents with at least one true alert / incidents in the period. *Precision* = true alerts / all alerts. *Detection delay* = first true-alert day − onset day (daily windows, so 0 means an alert at the end of the onset day). This is reported only because onset labels are exact.
* **Disclosure:** the first version of the rule required 50% of the *total* daily count. While inspecting errors, this rule marked a refund-surge alert as false because background refund messages dominated the total. We changed the rule to the *excess-volume* definition above, which is the standard way to attribute a surge, and re-ran everything. The candidate method's test numbers did not change; only the TF-IDF and HDBSCAN-discovery ablations moved slightly.

## 2. Results

### Detection (test period)
See the table in the [README](../README.md#results-synthetic-test-period-chronological-replay) (copied from `results/evaluation.json` by `experiments/update_readme.py`).

**Observations**
* **Semantics help find new issue types.** Embedding clusters with fixed or robust detectors detected 3 of the 4 test incidents. The keyword baseline found 1 (fixed threshold) or 2 (robust detector). Inspecting the keyword groups: most INC-09 (tracking error) messages fall into the catch-all 'other' group (17 of 26), so the robust keyword detector caught it only as an 'other' spike. INC-10 (wrong item) is split between 'other' (16) and 'delivery' (13). INC-07 (cart items disappearing) messages do land in the 'cart' group (28 of 36), but that group also collects background messages that mention the cart screen, and the validation-tuned keyword detector (k = 3, persistence 2) did not fire on it.
* **The detector matters as much as the representation.** With the same embedding clusters, a fixed threshold produced 5 false alerts (precision 0.375). Robust median/MAD produced 1 (precision 0.75) with the same recall. Mean/std, tuned on validation, chose k = 5 and found nothing on test: the standard deviation is inflated by earlier spikes in the window, which is exactly the outlier sensitivity the guide warns about (11.2).
* **Agglomerative discovery beat HDBSCAN discovery** (recall 0.75 vs 0.5) in the replay, matching the batch clustering comparison.
* **Seasonal MAD** matched plain MAD on test but had more false alerts on validation. With only about 8 weeks of history, the weekly baseline is short.
* **Delay**: median 2 days from onset for the candidate method. Incidents ramp up, and day 0 usually has only about 35% of peak volume.
* **Lexical TF-IDF clusters** produced the most false alerts (0.24 per day). Template-level splits create small, jumpy groups.

### Clustering quality (batch, by split)
MiniLM + agglomerative had the best pairwise F1 and ARI on both validation and test. TF-IDF had very high pairwise precision but split themes into many small clusters (recall ≈ 0.13). HDBSCAN marked about 18–20% of messages as noise and over-split themes. NMI is similar across methods (0.61–0.69), which shows why no single clustering metric is enough (guide 10.4).

### Embedding similarity
See the [model card](model-card.md#embedding-model). MiniLM > TF-IDF overall, but both fail on polarity and negation hard negatives.

## 3. Error analysis (test period, candidate method)
* **Missed: INC-10 (wrong item delivered)** was missed by every method. Its messages ("received a different product instead of shoes", "got a backpack I never ordered") are absorbed into existing delivery and product-quality clusters, where 8 extra messages per day at peak do not exceed the robust threshold of those busier groups. A finer clustering threshold, or an alert on the cluster's *composition* rather than only its volume, could catch this.
* **False alert: 2026-05-06, refund cluster (observed 10, baseline 2).** This is the onset day of the refund surge (INC-08), but on that day background refund messages still explained most of the excess, so by our strict rule it counts as a false alert. The incident was then caught on 2026-05-09. A reviewer would likely accept the earlier alert as useful, so our precision is conservative.
* **Batch dashboard runs** (whole dataset at once) produced 12 alerts on the same data. That mode is retrospective exploration, and its numbers are not used for any claim.

## 4. Ablations performed (guide 16.3)
| Component replaced | Result |
|---|---|
| Embeddings → TF-IDF | recall 0.75 → 0.5, false alerts/day 0.02 → 0.24 |
| Embeddings → keyword groups | recall 0.75 → 0.5 (robust detector) |
| Robust MAD → fixed threshold | precision 0.75 → 0.375 |
| Robust MAD → mean/std | recall 0.75 → 0.0 |
| Agglomerative → HDBSCAN discovery | recall 0.75 → 0.5 |
| Generated vs template summaries | **Not performed.** No LLM was used, to avoid sending data to third parties. Template summaries pass all grounding checks. |

## 5. Threats to validity
Synthetic data written by the same author as the baselines; only 4 test and 4 validation incidents (each incident = 0.25 recall); one random seed for data generation; no inter-annotator agreement for the paraphrase pairs; clustering thresholds (0.6 / 0.5) were chosen by inspecting validation-period behaviour during development rather than by a formal grid.

## 6. Usability
Time-to-triage was not measured with real analysts. The dashboard shows rationale, baseline, chart and raw evidence on one screen with review actions ([screenshot](screenshots/alert.png)).
