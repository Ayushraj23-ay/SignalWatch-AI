// Mirrors backend/app/schemas (keep in sync).
export interface Page<T> { items: T[]; total: number; page: number; page_size: number }

export interface QualityReport {
  total_rows: number; accepted: number; rejected: number; duplicates: number;
  reasons: Record<string, number>;
  rejected_examples: { row: number; reason: string }[];
  time_coverage: { start: string | null; end: string | null };
  columns: string[];
}
export interface Dataset { id: number; name: string; source: string | null; row_count: number; quality_report: QualityReport; created_at: string }

export interface DetectorConfig {
  name: "fixed_threshold" | "mean_std" | "robust_mad"; threshold: number; window: number; k: number;
  min_count: number; min_history: number; min_spread: number; seasonal_period: number | null; persistence: number; version?: string;
}
export interface ClusteringConfig {
  method: "threshold" | "hdbscan"; min_cluster_size: number; min_samples: number | null;
  pca_components: number | null; distance_threshold: number; n_representatives: number; seed: number;
}
export interface RunConfig { embedding_model: string; clustering: ClusteringConfig; detector: DetectorConfig; window: "hour" | "day" | "week" }

export type RunStatus = "queued" | "running" | "completed" | "failed";
export interface Run {
  id: number; dataset_id: number; model_id: string | null; config_json: RunConfig & { pipeline_version?: string };
  status: RunStatus; stage: string | null; error: string | null; retry_count: number;
  metrics: Record<string, unknown>; created_at: string; started_at: string | null; finished_at: string | null;
}
export interface Cluster { cluster_id: number; label: string; keywords: string[]; size: number; representative_ids: string[] }
export interface Message { message_id: string; text: string; timestamp: string; source: string | null }
export interface TimelinePoint { cluster_id: number; start: string; end: string; count: number }

export interface Alert {
  id: number; run_id: number; cluster_id: number; detector: string; window_start: string; window_end: string;
  observed: number; baseline: number | null; threshold: number | null; status: string;
}
export interface Evidence {
  run_id: number; cluster_id: number; cluster_label: string; reason: string; window_start: string; window_end: string;
  observed: number; peak: number; baseline: number | null; threshold: number | null; baseline_period: string[] | null;
  detector: DetectorConfig; messages_in_window: number; representative_messages: (Message & { text: string })[];
}
export interface Review { id: number; decision: string; note: string | null; reviewer: string | null; created_at: string }
export interface AlertDetail extends Alert {
  detector_config: DetectorConfig; evidence: Evidence;
  summary: { text: string; method: string; version: string; grounding_problems: string[] }; reviews: Review[];
}
export type ReviewDecision = "confirmed" | "false_alarm" | "duplicate" | "needs_review";
