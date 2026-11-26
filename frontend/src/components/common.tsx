import { useCallback, useEffect, useState, type ReactNode } from "react";

/** Generic async loader with loading / error / retry state. */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    fn().then(setData).catch((e: Error) => setError(e.message)).finally(() => setLoading(false));
  }, deps);
  useEffect(load, [load]);
  return { data, error, loading, reload: load, setData };
}

export function AsyncView<T>({ state, empty, isEmpty, children }: {
  state: { data: T | null; error: string | null; loading: boolean; reload: () => void };
  empty?: ReactNode; isEmpty?: (d: T) => boolean; children: (d: T) => ReactNode;
}) {
  if (state.loading && state.data === null) return <p className="muted" role="status">Loading…</p>;
  if (state.error)
    return (
      <div className="error" role="alert">
        Error: {state.error} <button onClick={state.reload}>Retry</button>
      </div>
    );
  if (state.data === null || (isEmpty && isEmpty(state.data))) return <p className="muted">{empty ?? "Nothing here yet."}</p>;
  return <>{children(state.data)}</>;
}

export function StatusBadge({ status }: { status: string }) {
  return <span className={`badge badge-${status}`}>{status.replace("_", " ")}</span>;
}

export function Pager({ page, pageSize, total, onPage }: { page: number; pageSize: number; total: number; onPage: (p: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  if (pages <= 1) return null;
  return (
    <div className="pager">
      <button disabled={page <= 1} onClick={() => onPage(page - 1)}>‹ Prev</button>
      <span>Page {page} / {pages} ({total})</span>
      <button disabled={page >= pages} onClick={() => onPage(page + 1)}>Next ›</button>
    </div>
  );
}

export const fmtTime = (iso: string | null | undefined) =>
  iso ? new Date(iso).toLocaleString(undefined, { timeZone: "UTC", dateStyle: "medium", timeStyle: "short" }) + " UTC" : "—";
export const fmtDate = (iso: string) => new Date(iso).toLocaleDateString(undefined, { timeZone: "UTC", month: "short", day: "numeric" });
export const fmtNum = (x: number | null | undefined, d = 1) => (x === null || x === undefined ? "—" : Number(x.toFixed(d)).toString());
