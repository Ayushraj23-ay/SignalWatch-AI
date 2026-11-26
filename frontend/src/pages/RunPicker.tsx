import { useEffect } from "react";
import { api } from "../api/client";
import { useAsync } from "../components/common";

export function RunPicker({ runId, onPick }: { runId?: number; onPick: (id: number) => void }) {
  const runs = useAsync(api.runs, []);
  const done = (runs.data ?? []).filter((r) => r.status === "completed");
  // Default to the most recent completed run.
  useEffect(() => { if (!runId && done.length) onPick(done[0].id); }, [runId, done.length]); // eslint-disable-line
  return (
    <div className="card picker">
      <label>Analysis run{" "}
        <select value={runId ?? ""} onChange={(e) => onPick(Number(e.target.value))}>
          {!runId && <option value="">{runs.loading ? "Loading…" : "No completed runs"}</option>}
          {done.map((r) => <option key={r.id} value={r.id}>#{r.id} · dataset {r.dataset_id} · {r.config_json.embedding_model.split("/").pop()} · {r.config_json.detector.name}</option>)}
        </select>
      </label>
      {runs.error && <span className="error">{runs.error}</span>}
    </div>
  );
}
