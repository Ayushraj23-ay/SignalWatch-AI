import { useEffect, useState } from "react";
import { api } from "../api/client";
import { AsyncView, StatusBadge, fmtTime, useAsync } from "../components/common";
import type { ClusteringConfig, DetectorConfig, RunConfig } from "../types/api";

const DEFAULTS: RunConfig = {
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
  window: "day",
  clustering: { method: "threshold", min_cluster_size: 15, min_samples: 5, pca_components: 32, distance_threshold: 0.6, n_representatives: 5, seed: 42 },
  detector: { name: "robust_mad", threshold: 10, window: 14, k: 5, min_count: 3, min_history: 7, min_spread: 1, seasonal_period: null, persistence: 1 },
};

function Num({ label, value, onChange, step = 1, min }: { label: string; value: number | null; onChange: (v: number | null) => void; step?: number; min?: number }) {
  return (
    <label>{label}
      <input type="number" step={step} min={min} value={value ?? ""} onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} />
    </label>
  );
}

export function RunsPage({ datasetId, go }: { datasetId?: number; go: (h: string) => void }) {
  const datasets = useAsync(api.datasets, []);
  const runs = useAsync(api.runs, []);
  const [ds, setDs] = useState<number | undefined>(datasetId);
  const [cfg, setCfg] = useState<RunConfig>(DEFAULTS);
  const [msg, setMsg] = useState<string | null>(null);
  const setC = (p: Partial<ClusteringConfig>) => setCfg({ ...cfg, clustering: { ...cfg.clustering, ...p } });
  const setD = (p: Partial<DetectorConfig>) => setCfg({ ...cfg, detector: { ...cfg.detector, ...p } });

  useEffect(() => { if (!ds && datasets.data?.length) setDs(datasets.data[0].id); }, [datasets.data, ds]);
  // Poll while any run is queued/running (status is visible, API never blocks).
  useEffect(() => {
    if (!runs.data?.some((r) => r.status === "queued" || r.status === "running")) return;
    const t = setTimeout(runs.reload, 1500);
    return () => clearTimeout(t);
  }, [runs.data]);

  async function start(force: boolean) {
    if (!ds) return;
    setMsg(null);
    try {
      const r = await api.createRun(ds, cfg, force);
      setMsg(`Run #${r.id} is ${r.status}${r.status === "completed" ? " (identical configuration already analysed — reused)" : ""}.`);
      runs.reload();
    } catch (e) {
      setMsg("Could not start run: " + (e as Error).message);
    }
  }

  const d = cfg.detector;
  return (
    <>
      <section className="card">
        <h2>Run configuration</h2>
        <div className="grid-form">
          <label>Dataset
            <select value={ds ?? ""} onChange={(e) => setDs(Number(e.target.value))}>
              {(datasets.data ?? []).map((x) => <option key={x.id} value={x.id}>#{x.id} {x.name}</option>)}
            </select>
          </label>
          <label>Embedding model
            <select value={cfg.embedding_model} onChange={(e) => setCfg({ ...cfg, embedding_model: e.target.value })}>
              <option value="sentence-transformers/all-MiniLM-L6-v2">all-MiniLM-L6-v2 (semantic)</option>
              <option value="tfidf">TF-IDF + SVD (lexical baseline)</option>
            </select>
          </label>
          <label>Time window
            <select value={cfg.window} onChange={(e) => setCfg({ ...cfg, window: e.target.value as RunConfig["window"] })}>
              <option value="hour">hour</option><option value="day">day</option><option value="week">week</option>
            </select>
          </label>
          <label>Clustering
            <select value={cfg.clustering.method} onChange={(e) => setC({ method: e.target.value as ClusteringConfig["method"] })}>
              <option value="threshold">Agglomerative (cosine threshold)</option><option value="hdbscan">HDBSCAN</option>
            </select>
          </label>
          <Num label="Min cluster size" value={cfg.clustering.min_cluster_size} min={2} onChange={(v) => setC({ min_cluster_size: v ?? 2 })} />
          {cfg.clustering.method === "threshold"
            ? <Num label="Cosine distance threshold" step={0.05} value={cfg.clustering.distance_threshold} onChange={(v) => setC({ distance_threshold: v ?? 0.6 })} />
            : <Num label="HDBSCAN min samples" value={cfg.clustering.min_samples} onChange={(v) => setC({ min_samples: v })} />}
          <label>Detector
            <select value={d.name} onChange={(e) => setD({ name: e.target.value as DetectorConfig["name"] })}>
              <option value="robust_mad">Rolling median / MAD (robust)</option>
              <option value="mean_std">Rolling mean / std</option>
              <option value="fixed_threshold">Fixed threshold</option>
            </select>
          </label>
          {d.name === "fixed_threshold" ? <Num label="Threshold (count)" value={d.threshold} min={1} onChange={(v) => setD({ threshold: v ?? 10 })} /> : <>
            <Num label="Baseline window" value={d.window} min={2} onChange={(v) => setD({ window: v ?? 14 })} />
            <Num label="k (spread multiplier)" step={0.5} value={d.k} onChange={(v) => setD({ k: v ?? 3 })} />
            <Num label="Min history windows" value={d.min_history} min={1} onChange={(v) => setD({ min_history: v ?? 7 })} />
            <Num label="Seasonal period (blank = off)" value={d.seasonal_period} onChange={(v) => setD({ seasonal_period: v })} />
          </>}
          <Num label="Min count (low-volume guard)" value={d.min_count} min={1} onChange={(v) => setD({ min_count: v ?? 1 })} />
          <Num label="Persistence (consecutive windows)" value={d.persistence} min={1} onChange={(v) => setD({ persistence: v ?? 1 })} />
        </div>
        <div className="form-row">
          <button disabled={!ds} onClick={() => start(false)}>Start analysis</button>
          <button className="secondary" disabled={!ds} onClick={() => start(true)}>Force new run</button>
          <button className="secondary" onClick={() => setCfg(DEFAULTS)}>Reset defaults</button>
        </div>
        {msg && <p role="status">{msg}</p>}
        <p className="muted small">Defaults are the detector parameters selected on the validation period in experiments/evaluate.py. The first semantic run downloads the model (~90 MB).</p>
      </section>
      <section className="card">
        <h2>Run history</h2>
        <AsyncView state={runs} isEmpty={(r) => r.length === 0} empty="No runs yet.">
          {(rows) => (
            <table>
              <thead><tr><th>Run</th><th>Dataset</th><th>Status</th><th>Model</th><th>Detector</th><th>Clusters / alerts</th><th>Created</th><th></th></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id}>
                    <td>#{r.id}</td>
                    <td>{r.dataset_id}</td>
                    <td><StatusBadge status={r.status} />{r.status === "running" && <span className="small"> {r.stage}</span>}
                      {r.error && <div className="error small">{r.error}</div>}{r.retry_count > 0 && <div className="small">retries: {r.retry_count}</div>}</td>
                    <td className="small">{r.model_id ?? r.config_json.embedding_model}</td>
                    <td className="small">{r.config_json.detector.name} v{r.config_json.detector.version}</td>
                    <td>{r.status === "completed" ? `${r.metrics.n_clusters} / ${r.metrics.n_alerts}` : "—"}</td>
                    <td className="small">{fmtTime(r.created_at)}</td>
                    <td className="actions">{r.status === "completed" && <>
                      <button onClick={() => go(`#/clusters?run=${r.id}`)}>Clusters</button>
                      <button onClick={() => go(`#/alerts?run=${r.id}`)}>Alerts</button>
                      <a href={api.exportUrl(r.id)} download={`signalwatch-run-${r.id}.json`}>Export</a>
                    </>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </AsyncView>
      </section>
    </>
  );
}
