import { api } from "../api/client";
import { AsyncView, fmtTime, useAsync } from "../components/common";

/** Renders results/evaluation.json produced by experiments/evaluate.py (no hardcoded numbers). */
export function EvaluationPage() {
  const ev = useAsync(api.evaluation, []);
  return (
    <AsyncView state={ev} empty="No evaluation results. Run: python experiments/evaluate.py">
      {(r) => (
        <>
          <section className="card">
            <h2>Evaluation <span className="tag">synthetic data</span></h2>
            <p className="muted">Generated {fmtTime(r.generated_at)} on {r.dataset.messages} synthetic messages over {r.dataset.days} days.
              Detector parameters were tuned on the validation period; the test period was scored once. Synthetic results do not prove real-world performance.</p>
          </section>
          <section className="card">
            <h3>Detection — test period (chronological replay)</h3>
            <table>
              <thead><tr><th>Method</th><th>Incident recall</th><th>Precision</th><th>F1</th><th>False alerts/day</th><th>Median delay (days)</th><th>Missed</th><th>Notes</th></tr></thead>
              <tbody>{r.detection.map((m: any) => (
                <tr key={m.method}><td>{m.method}</td><td>{m.test.incident_recall}</td><td>{m.test.precision}</td><td>{m.test.f1}</td>
                  <td>{m.test.false_alerts_per_day}</td><td>{m.test.median_delay_days ?? "n/a"}</td><td className="small">{m.test.missed.join(", ") || "—"}</td><td className="small">{m.note}</td></tr>
              ))}</tbody>
            </table>
          </section>
          <section className="card">
            <h3>Clustering quality</h3>
            <table>
              <thead><tr><th>Split</th><th>Method</th><th>Clusters</th><th>Pairwise F1</th><th>ARI</th><th>NMI</th><th>Noise</th></tr></thead>
              <tbody>{Object.entries(r.clustering).flatMap(([split, d]: [string, any]) => Object.entries(d).map(([name, s]: [string, any]) => (
                <tr key={split + name}><td>{split}</td><td>{name}</td><td>{s.n_clusters}</td><td>{s.pairwise_f1}</td><td>{s.ari}</td><td>{s.nmi}</td><td>{s.noise_fraction}</td></tr>
              )))}</tbody>
            </table>
            <h3>Embedding similarity (hand-labelled pairs)</h3>
            <table>
              <thead><tr><th>Model</th><th>ROC-AUC</th><th>ROC-AUC (hard negatives)</th><th>Mean sim (paraphrase / not)</th></tr></thead>
              <tbody>{r.similarity.map((s: any) => (
                <tr key={s.model}><td>{s.model}</td><td>{s.roc_auc}</td><td>{s.roc_auc_hard_negatives_only}</td><td>{s.mean_sim_paraphrase} / {s.mean_sim_non_paraphrase}</td></tr>
              ))}</tbody>
            </table>
          </section>
          <section className="card">
            <h3>Error analysis — candidate method</h3>
            {(() => {
              const e = r.error_analysis["Embeddings + robust MAD"];
              return <>
                <p>Missed incidents: {e.missed_incidents.join(", ") || "none"}</p>
                <ul>{e.false_alerts.map((a: any, i: number) => <li key={i}>False alert {a.date}: “{a.group}” observed {a.observed} (baseline {a.baseline}) — e.g. “{a.examples[0]}”</li>)}</ul>
              </>;
            })()}
            <p className="small muted">Runtime: {JSON.stringify(r.runtime)}</p>
          </section>
        </>
      )}
    </AsyncView>
  );
}
