import { useState } from "react";
import { api } from "../api/client";
import { TimelineChart } from "../charts/TimelineChart";
import { AsyncView, Pager, fmtTime, useAsync } from "../components/common";
import { RunPicker } from "./RunPicker";

export function MessageList({ runId, clusterId }: { runId: number; clusterId: number }) {
  const [page, setPage] = useState(1);
  const msgs = useAsync(() => api.clusterMessages(runId, clusterId, page, 15), [runId, clusterId, page]);
  return (
    <AsyncView state={msgs} isEmpty={(d) => d.total === 0} empty="No messages.">
      {(d) => (
        <>
          <ul className="messages">
            {d.items.map((m) => (
              <li key={m.message_id}><span className="small muted">{fmtTime(m.timestamp)} · {m.source ?? "—"} · {m.message_id}</span><br />{m.text}</li>
            ))}
          </ul>
          <Pager page={page} pageSize={15} total={d.total} onPage={setPage} />
        </>
      )}
    </AsyncView>
  );
}

export function ClustersPage({ runId, go }: { runId?: number; go: (h: string) => void }) {
  const [page, setPage] = useState(1);
  const [sel, setSel] = useState<number | null>(null);
  const clusters = useAsync(() => (runId ? api.clusters(runId, page, 25) : Promise.resolve(null)), [runId, page]);
  const timeline = useAsync(() => (runId && sel !== null && sel >= 0 ? api.timeline(runId, sel) : Promise.resolve([])), [runId, sel]);

  return (
    <>
      <RunPicker runId={runId} onPick={(id) => { setSel(null); go(`#/clusters?run=${id}`); }} />
      {runId && (
        <div className="split">
          <section className="card">
            <h2>Clusters (run #{runId})</h2>
            <p className="muted small">Cluster IDs are specific to this run. Labels are provisional keywords.</p>
            <AsyncView state={clusters} isEmpty={(d) => !d || d.total === 0} empty="This run produced no clusters.">
              {(d) => (
                <>
                  <table className="clickable">
                    <thead><tr><th>ID</th><th>Label (top keywords)</th><th>Size</th></tr></thead>
                    <tbody>
                      {d!.items.map((c) => (
                        <tr key={c.cluster_id} className={sel === c.cluster_id ? "selected" : ""} onClick={() => setSel(c.cluster_id)} tabIndex={0}
                          onKeyDown={(e) => e.key === "Enter" && setSel(c.cluster_id)}>
                          <td>{c.cluster_id}</td><td>{c.label}</td><td>{c.size}</td>
                        </tr>
                      ))}
                      <tr className={sel === -1 ? "selected" : ""} onClick={() => setSel(-1)} tabIndex={0}><td>—</td><td><i>Noise / unassigned messages</i></td><td></td></tr>
                    </tbody>
                  </table>
                  <Pager page={page} pageSize={25} total={d!.total} onPage={setPage} />
                </>
              )}
            </AsyncView>
          </section>
          <section className="card">
            {sel === null ? <p className="muted">Select a cluster to see its timeline and messages.</p> : <>
              <h2>{sel === -1 ? "Noise / unassigned" : `Cluster ${sel}`}</h2>
              {sel >= 0 && (
                <AsyncView state={timeline} isEmpty={(t) => t.length === 0}>
                  {(t) => <>
                    <TimelineChart points={t} />
                    <p className="small muted">Counts per window (UTC), {fmtTime(t[0].start)} – {fmtTime(t[t.length - 1].end)}.</p>
                  </>}
                </AsyncView>
              )}
              <h3>Messages</h3>
              <MessageList runId={runId} clusterId={sel} />
            </>}
          </section>
        </div>
      )}
    </>
  );
}
