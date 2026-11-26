import { useState } from "react";
import { api } from "../api/client";
import { TimelineChart } from "../charts/TimelineChart";
import { AsyncView, Pager, StatusBadge, fmtNum, fmtTime, useAsync } from "../components/common";
import type { ReviewDecision } from "../types/api";
import { MessageList } from "./ClustersPage";
import { RunPicker } from "./RunPicker";

const DECISIONS: { value: ReviewDecision; label: string }[] = [
  { value: "confirmed", label: "Confirmed" },
  { value: "false_alarm", label: "False alarm" },
  { value: "duplicate", label: "Duplicate" },
  { value: "needs_review", label: "Needs review" },
];

function AlertDetailView({ id, onReviewed }: { id: number; onReviewed: () => void }) {
  const alert = useAsync(() => api.alert(id), [id]);
  const [decision, setDecision] = useState<ReviewDecision>("confirmed");
  const [note, setNote] = useState("");
  const [reviewer, setReviewer] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const timeline = useAsync(() => (alert.data ? api.timeline(alert.data.run_id, alert.data.cluster_id) : Promise.resolve([])), [alert.data?.id]);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    try {
      await api.review(id, decision, note, reviewer);
      setNote("");
      alert.reload();
      onReviewed();
    } catch (x) {
      setErr((x as Error).message);
    }
  }

  return (
    <AsyncView state={alert}>
      {(a) => {
        const ev = a.evidence;
        return (
          <>
            <h2>Alert #{a.id} <StatusBadge status={a.status} /></h2>
            <p className="lead">Group <b>“{ev.cluster_label}”</b> (cluster {a.cluster_id}, run #{a.run_id})</p>
            <div className="stats">
              <div><b>{a.observed}</b><span>observed</span></div>
              <div><b>{fmtNum(a.baseline)}</b><span>baseline</span></div>
              <div><b>{fmtNum(a.threshold)}</b><span>threshold</span></div>
              <div><b>{ev.peak}</b><span>episode peak</span></div>
            </div>
            <h3>Why this alert fired</h3>
            <p>{ev.reason}.</p>
            <ul className="small">
              <li>Window: {fmtTime(a.window_start)} → {fmtTime(a.window_end)}</li>
              <li>Baseline period: {ev.baseline_period ? `${fmtTime(ev.baseline_period[0])} → ${fmtTime(ev.baseline_period[1])}` : "n/a (fixed threshold)"}</li>
              <li>Detector: <code>{ev.detector.name} v{ev.detector.version}</code> — window {ev.detector.window}, k={ev.detector.k}, min count {ev.detector.min_count}, persistence {ev.detector.persistence}{ev.detector.seasonal_period ? `, seasonal period ${ev.detector.seasonal_period}` : ""}</li>
            </ul>
            <AsyncView state={timeline} isEmpty={(t) => t.length === 0}>
              {(t) => <TimelineChart points={t} highlight={{ start: a.window_start, end: a.window_end }} threshold={a.threshold} />}
            </AsyncView>
            <p className="small muted">Red bars = alert episode; dashed line = threshold at the time the alert fired (computed from prior windows only).</p>
            <h3>Summary <span className="small muted">({a.summary.method} {a.summary.version})</span></h3>
            <blockquote>{a.summary.text}</blockquote>
            {a.summary.grounding_problems.length > 0 && <div className="error">Grounding check flagged: {a.summary.grounding_problems.join(", ")}</div>}
            <h3>Evidence — {ev.messages_in_window} messages in window; most representative:</h3>
            <table>
              <thead><tr><th>Message ID</th><th>Time</th><th>Source</th><th>Text</th></tr></thead>
              <tbody>{ev.representative_messages.map((m) => (
                <tr key={m.message_id}><td className="small">{m.message_id}</td><td className="small">{fmtTime(m.timestamp)}</td><td className="small">{m.source ?? "—"}</td><td>{m.text}</td></tr>
              ))}</tbody>
            </table>
            <button className="secondary" onClick={() => setShowAll(!showAll)}>{showAll ? "Hide" : "Show"} all cluster messages</button>
            {showAll && <MessageList runId={a.run_id} clusterId={a.cluster_id} />}
            <h3>Triage</h3>
            <form onSubmit={save} className="form-row">
              <label>Decision
                <select value={decision} onChange={(e) => setDecision(e.target.value as ReviewDecision)}>
                  {DECISIONS.map((d) => <option key={d.value} value={d.value}>{d.label}</option>)}
                </select>
              </label>
              <label>Reviewer <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} maxLength={100} /></label>
              <label className="grow">Note <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={2000} placeholder="e.g. checked payment logs" /></label>
              <button>Save review</button>
            </form>
            {err && <div className="error">{err}</div>}
            {a.reviews.length > 0 && (
              <table>
                <caption>Review history</caption>
                <thead><tr><th>When</th><th>Decision</th><th>Reviewer</th><th>Note</th></tr></thead>
                <tbody>{a.reviews.map((r) => <tr key={r.id}><td className="small">{fmtTime(r.created_at)}</td><td><StatusBadge status={r.decision} /></td><td>{r.reviewer ?? "—"}</td><td>{r.note ?? ""}</td></tr>)}</tbody>
              </table>
            )}
          </>
        );
      }}
    </AsyncView>
  );
}

export function AlertsPage({ runId, alertId, go }: { runId?: number; alertId?: number; go: (h: string) => void }) {
  const [status, setStatus] = useState("");
  const [page, setPage] = useState(1);
  const alerts = useAsync(() => (runId ? api.alerts({ run_id: runId, status: status || undefined, page, page_size: 20 }) : Promise.resolve(null)), [runId, status, page]);
  return (
    <>
      <RunPicker runId={runId} onPick={(id) => go(`#/alerts?run=${id}`)} />
      {runId && (
        <div className="split">
          <section className="card">
            <h2>Candidate alerts</h2>
            <label>Status{" "}
              <select value={status} onChange={(e) => { setStatus(e.target.value); setPage(1); }}>
                <option value="">all</option><option value="open">open</option>
                {DECISIONS.map((d) => <option key={d.value} value={d.value}>{d.label}</option>)}
              </select>
            </label>
            <AsyncView state={alerts} isEmpty={(d) => !d || d.total === 0} empty="No alerts for this run and filter.">
              {(d) => (
                <>
                  <table className="clickable">
                    <thead><tr><th>#</th><th>Window</th><th>Cluster</th><th>Obs / base</th><th>Status</th></tr></thead>
                    <tbody>{d!.items.map((a) => (
                      <tr key={a.id} className={alertId === a.id ? "selected" : ""} tabIndex={0}
                        onClick={() => go(`#/alerts?run=${runId}&alert=${a.id}`)} onKeyDown={(e) => e.key === "Enter" && go(`#/alerts?run=${runId}&alert=${a.id}`)}>
                        <td>{a.id}</td><td className="small">{fmtTime(a.window_start)}</td><td>{a.cluster_id}</td>
                        <td>{a.observed} / {fmtNum(a.baseline)}</td><td><StatusBadge status={a.status} /></td>
                      </tr>
                    ))}</tbody>
                  </table>
                  <Pager page={page} pageSize={20} total={d!.total} onPage={setPage} />
                </>
              )}
            </AsyncView>
            <p className="small muted">Alerts are candidates for investigation, not confirmed incidents or root causes.</p>
          </section>
          <section className="card">
            {alertId ? <AlertDetailView id={alertId} onReviewed={alerts.reload} /> : <p className="muted">Select an alert to see its rationale and evidence.</p>}
          </section>
        </div>
      )}
    </>
  );
}
