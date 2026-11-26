"""Copy the test-period results table from results/evaluation.json into README.md
(between the RESULTS markers) so the README never contains hand-typed numbers."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
r = json.loads((ROOT / "results" / "evaluation.json").read_text(encoding="utf-8"))
rows = ["| Method | Incident recall | Precision | False alerts/day | Median delay (days) | Runtime (tuning, s) | Notes |",
        "|---|---|---|---|---|---|---|"]
for m in r["detection"]:
    t = m["test"]
    delay = "n/a" if t["median_delay_days"] is None else f"{t['median_delay_days']:g}"
    rows.append(f"| {m['method']} | {t['incident_recall']} | {t['precision']} | {t['false_alerts_per_day']} | {delay} | {m['tuning_s']} | {m['note']} |")
table = "\n".join(rows)
readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
text = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", f"<!-- RESULTS:START -->\n{table}\n<!-- RESULTS:END -->", text, flags=re.S)
readme.write_text(text, encoding="utf-8")
print("README results table updated")
