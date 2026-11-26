import { useState } from "react";
import { api } from "../api/client";
import { AsyncView, fmtTime, useAsync } from "../components/common";
import type { Dataset } from "../types/api";

export function QualityReportView({ ds }: { ds: Dataset }) {
  const q = ds.quality_report;
  return (
    <div className="report">
      <div className="stats">
        <div><b>{q.total_rows}</b><span>rows</span></div>
        <div><b>{q.accepted}</b><span>accepted</span></div>
        <div><b>{q.rejected}</b><span>rejected</span></div>
        <div><b>{q.duplicates}</b><span>duplicates</span></div>
      </div>
      <p>Time coverage: {fmtTime(q.time_coverage.start)} → {fmtTime(q.time_coverage.end)}</p>
      <p className="muted">Columns: {q.columns.join(", ")}</p>
      {Object.keys(q.reasons).length > 0 && (
        <table>
          <caption>Rejection reasons</caption>
          <thead><tr><th>Reason code</th><th>Rows</th></tr></thead>
          <tbody>{Object.entries(q.reasons).map(([k, v]) => <tr key={k}><td><code>{k}</code></td><td>{v}</td></tr>)}</tbody>
        </table>
      )}
    </div>
  );
}

export function DatasetsPage({ go }: { go: (hash: string) => void }) {
  const list = useAsync(api.datasets, []);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [assumeUtc, setAssumeUtc] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploaded, setUploaded] = useState<Dataset | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true); setError(null); setUploaded(null);
    try {
      const ds = await api.upload(file, name, assumeUtc);
      setUploaded(ds);
      list.reload();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: number) {
    if (!confirm("Delete this dataset and all its runs, alerts and reviews?")) return;
    await api.deleteDataset(id);
    list.reload();
  }

  return (
    <>
      <section className="card">
        <h2>Upload feedback (CSV)</h2>
        <p className="muted">Required columns: <code>text</code>, <code>timestamp</code> (ISO-8601 with timezone). Optional: <code>message_id</code>, <code>source</code>, <code>product</code>, <code>issue_label</code>.</p>
        <form onSubmit={submit} className="form-row">
          <label>File <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} required /></label>
          <label>Name <input value={name} onChange={(e) => setName(e.target.value)} placeholder="optional" maxLength={200} /></label>
          <label className="check"><input type="checkbox" checked={assumeUtc} onChange={(e) => setAssumeUtc(e.target.checked)} /> Treat timestamps without timezone as UTC</label>
          <button disabled={!file || busy}>{busy ? "Validating…" : "Upload & validate"}</button>
        </form>
        {error && <div className="error" role="alert">Upload rejected: {error}</div>}
        {uploaded && (
          <div className="ok">
            <h3>Validation report — {uploaded.name}</h3>
            <QualityReportView ds={uploaded} />
            <button onClick={() => go(`#/runs?dataset=${uploaded.id}`)}>Configure analysis run →</button>
          </div>
        )}
      </section>
      <section className="card">
        <h2>Datasets</h2>
        <AsyncView state={list} isEmpty={(d) => d.length === 0} empty="No datasets yet. Upload data/sample_synthetic.csv to try the demo (synthetic data).">
          {(rows) => (
            <table>
              <thead><tr><th>ID</th><th>Name</th><th>Accepted rows</th><th>Rejected</th><th>Coverage</th><th>Uploaded</th><th></th></tr></thead>
              <tbody>
                {rows.map((d) => (
                  <tr key={d.id}>
                    <td>{d.id}</td>
                    <td>{d.name}{d.name.includes("synthetic") && <span className="tag">synthetic</span>}</td>
                    <td>{d.row_count}</td>
                    <td>{d.quality_report.rejected}</td>
                    <td className="small">{fmtTime(d.quality_report.time_coverage.start)}<br />{fmtTime(d.quality_report.time_coverage.end)}</td>
                    <td className="small">{fmtTime(d.created_at)}</td>
                    <td className="actions">
                      <button onClick={() => go(`#/runs?dataset=${d.id}`)}>Analyse</button>
                      <button className="danger" onClick={() => remove(d.id)}>Delete</button>
                    </td>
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
