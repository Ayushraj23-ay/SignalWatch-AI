import type { Alert, AlertDetail, Cluster, Dataset, Message, Page, Review, ReviewDecision, Run, RunConfig, TimelinePoint } from "../types/api";

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) { super(message); }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let code = "HTTP_" + res.status, message = res.statusText;
    try {
      const body = await res.json();
      code = body?.detail?.code ?? code;
      message = body?.detail?.message ?? message;
    } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, code, message);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

const json = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const qs = (p: Record<string, string | number | undefined>) =>
  "?" + Object.entries(p).filter(([, v]) => v !== undefined).map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`).join("&");

export const api = {
  health: () => request<{ status: string }>("/api/health"),
  datasets: () => request<Dataset[]>("/api/datasets"),
  upload: (file: File, name: string, assumeUtc: boolean) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name || file.name);
    fd.append("assume_utc", String(assumeUtc));
    return request<Dataset>("/api/datasets/upload", { method: "POST", body: fd });
  },
  deleteDataset: (id: number) => request<void>(`/api/datasets/${id}`, { method: "DELETE" }),
  runs: () => request<Run[]>("/api/runs"),
  run: (id: number) => request<Run>(`/api/runs/${id}`),
  createRun: (dataset_id: number, config: Partial<RunConfig>, force = false) => request<Run>("/api/runs", json({ dataset_id, config, force })),
  clusters: (runId: number, page = 1, page_size = 50) => request<Page<Cluster>>(`/api/runs/${runId}/clusters${qs({ page, page_size })}`),
  clusterMessages: (runId: number, clusterId: number, page = 1, page_size = 20) =>
    request<Page<Message>>(`/api/runs/${runId}/clusters/${clusterId}/messages${qs({ page, page_size })}`),
  timeline: (runId: number, clusterId?: number) => request<TimelinePoint[]>(`/api/runs/${runId}/timeline${qs({ cluster_id: clusterId })}`),
  alerts: (p: { run_id?: number; status?: string; page?: number; page_size?: number }) => request<Page<Alert>>(`/api/alerts${qs(p)}`),
  alert: (id: number) => request<AlertDetail>(`/api/alerts/${id}`),
  review: (id: number, decision: ReviewDecision, note: string, reviewer: string) =>
    request<Review>(`/api/alerts/${id}/review`, json({ decision, note: note || null, reviewer: reviewer || null })),
  exportUrl: (runId: number) => `/api/runs/${runId}/export`,
  evaluation: () => request<Record<string, any>>("/api/evaluation"),
};
