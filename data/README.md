# Data

| File | What | Source |
|---|---|---|
| `sample_synthetic.csv` | 6,808 **synthetic** feedback messages over 150 days with 10 injected incidents | `python experiments/generate_synthetic.py` (deterministic, seed 7) |
| `incidents.csv` | Incident id, theme, type (new/surge), exact start/end time, split | Same generator |
| `paraphrase_pairs.csv` | 40 hand-labelled sentence pairs for the embedding sanity check | Written by the project author |

Full documentation: [docs/data-card.md](../docs/data-card.md). Put private or downloaded raw data in `data/raw/` (git-ignored).

Upload format for the app: CSV with required `text` and `timestamp` (ISO-8601 **with timezone**, e.g. `2026-03-01T14:05:00+05:30`). Optional columns: `message_id`, `source`, `product`, `language`, `issue_label`, `incident_id`.
