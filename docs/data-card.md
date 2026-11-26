# Data card

## 1. `data/sample_synthetic.csv` (primary evaluation stream): **SYNTHETIC**
| Field | Value |
|---|---|
| Generator | `experiments/generate_synthetic.py` (seed 7, deterministic) |
| Size | 6,808 messages, 150 days (2026-01-05 to 2026-06-03 UTC) |
| Domain | English e-commerce / shopping-app feedback (guide 1.3: software product and e-commerce first) |
| Columns | `message_id, text, timestamp (ISO-8601 with mixed offsets Z/+05:30/-05:00), source, product, issue_label, incident_id` |
| Labels | `issue_label` (19 themes) for clustering metrics; `incident_id` on messages produced by an injected incident |
| Onset labels | `data/incidents.csv`: `incident_start_time` / `incident_end_time` known exactly because they were injected |
| License | Created for this project; free to reuse |
| Personal data | None. All text comes from templates. |

**Why synthetic.** The guide (7.1, 11.4) requires trustworthy incident-onset labels before detection delay can be reported. Public review and issue datasets do not provide them: issue creation time is not incident onset. A synthetic stream allows a controlled, reproducible onset experiment. **It is not evidence of real-world performance** (guide 7.2).

**Construction**
* 11 background themes with Poisson daily counts (2–6 per day each): delivery delay, refunds, login, app slowness, search, notification spam, product quality, customer support, positive feedback, UI feedback and account settings.
* Realistic confounders: delivery complaints rise ×1.6 on weekends (seasonality); a one-day ×1.8 "sale" surge on day 95 (a non-incident volume spike); 8 random small blips (+4 messages) in background themes.
* 10 incidents, each ramping up over 4–5 days with peaks of 8–16 messages per day. Eight are *new* issue types (payment debited but no order, crash after update, OTP not received, coupon failure, double charge, cart items disappearing, tracking page error, wrong item delivered). Two are *surges* of existing themes (delivery delay, refunds).
* Text variety: 5–10 paraphrased templates per theme, slot fillers (items, amounts, payment methods, devices, app versions), random prefixes and suffixes, and capitalisation changes.

**Chronological splits** (by day, never random)
| Split | Days | Incidents | Use |
|---|---|---|---|
| history | 0–59 | INC-01, INC-02 | Initial clustering + baseline history only |
| validation | 60–104 | INC-03 … INC-06 | Detector parameter tuning |
| test | 105–149 | INC-07 … INC-10 | Scored once with the tuned parameters |

**Known biases and limitations.** The same author wrote the generator, the keyword dictionary and the paraphrase pairs, which may favour any method. Template text is cleaner and more repetitive than real feedback, which makes HDBSCAN over-split into template-level groups. English only. The test split has just 4 incidents.

## 2. `data/paraphrase_pairs.csv`
40 sentence pairs written and labelled by the project author: 20 paraphrases, 15 hard negatives (same product area or shared words but a different failure or the opposite polarity) and 5 unrelated pairs. Used only for the embedding sanity check (guide 9.2 step 15). No second annotator was available, so inter-annotator agreement was **not** measured (guide 7.4 recommends it).

## 3. Using your own data
Any CSV with `text` and timezone-aware `timestamp` columns can be uploaded. Check its license, collection method and privacy before use, and document it here. Without reliable onset labels, limit claims to cluster discovery and do not report detection delay.
