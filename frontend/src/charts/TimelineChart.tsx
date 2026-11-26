import type { TimelinePoint } from "../types/api";
import { fmtDate } from "../components/common";

/** Dependency-free SVG bar chart of one cluster's counts, with optional alert
 *  highlight and threshold line. A table alternative is rendered by callers. */
export function TimelineChart({ points, highlight, threshold, height = 160 }: {
  points: TimelinePoint[]; highlight?: { start: string; end: string }; threshold?: number | null; height?: number;
}) {
  if (points.length === 0) return <p className="muted">No time-series data.</p>;
  const W = 720, H = height, pad = { l: 34, r: 8, t: 10, b: 22 };
  const max = Math.max(1, ...points.map((p) => p.count), threshold ?? 0);
  const bw = (W - pad.l - pad.r) / points.length;
  const y = (v: number) => H - pad.b - (v / max) * (H - pad.t - pad.b);
  const hs = highlight ? new Date(highlight.start).getTime() : NaN;
  const he = highlight ? new Date(highlight.end).getTime() : NaN;
  const ticks = [0, Math.round(max / 2), max];
  const every = Math.ceil(points.length / 8);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
      aria-label={`Message counts per window from ${fmtDate(points[0].start)} to ${fmtDate(points[points.length - 1].start)}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="grid" />
          <text x={pad.l - 4} y={y(t) + 4} textAnchor="end" className="axis">{t}</text>
        </g>
      ))}
      {points.map((p, i) => {
        const t = new Date(p.start).getTime();
        const hot = t >= hs && t < he;
        return (
          <rect key={p.start} x={pad.l + i * bw + 0.5} y={y(p.count)} width={Math.max(1, bw - 1)} height={H - pad.b - y(p.count)}
            className={hot ? "bar bar-hot" : "bar"}>
            <title>{`${fmtDate(p.start)}: ${p.count}`}</title>
          </rect>
        );
      })}
      {threshold != null && <line x1={pad.l} x2={W - pad.r} y1={y(threshold)} y2={y(threshold)} className="thr" />}
      {points.map((p, i) => i % every === 0 && (
        <text key={"l" + p.start} x={pad.l + i * bw} y={H - 6} className="axis">{fmtDate(p.start)}</text>
      ))}
    </svg>
  );
}
