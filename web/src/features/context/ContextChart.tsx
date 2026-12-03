import { useState } from "react";
import type { Study } from "../../shared/data/report";
import { us } from "../../shared/format";
import s from "./ContextChart.module.css";

const W = 560;
const H = 240;
const M = { l: 56, r: 92, t: 12, b: 36 };

export function ContextChart({ sweep }: { sweep: NonNullable<Study["context_sweep"]> }) {
  const [hover, setHover] = useState<number | null>(null);
  const xs = sweep.map((_, i) => M.l + (i * (W - M.l - M.r)) / (sweep.length - 1));
  const max = Math.max(...sweep.map((r) => r.recompute_us));
  const top = Math.ceil(max / 200) * 200;
  const y = (v: number) => M.t + (H - M.t - M.b) * (1 - v / top);
  const ticks = Array.from({ length: top / 200 + 1 }, (_, i) => i * 200);
  const series = [
    { key: "recompute_us" as const, name: "Recompute the window", color: "var(--series-1)" },
    { key: "kv_cache_us" as const, name: "KV cache", color: "var(--series-2)" },
  ];
  const last = sweep.length - 1;
  const lastRow = sweep[last];
  return (
    <div className={s.wrap}>
      <div className={s.legend}>
        {series.map((se) => (
          <span key={se.key} className={s.key}>
            <span className={s.swatch} style={{ background: se.color }} />
            {se.name}
          </span>
        ))}
      </div>
      <svg
        className={s.svg}
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Median microseconds per call against context length, recompute against KV cache"
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const px = ((e.clientX - box.left) / box.width) * W;
          let best = 0;
          xs.forEach((x, i) => {
            if (Math.abs(x - px) < Math.abs((xs[best] ?? 0) - px)) best = i;
          });
          setHover(best);
        }}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line className={s.grid} x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} />
            <text className={s.axis} x={M.l - 8} y={y(t) + 4} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {sweep.map((r, i) => (
          <text key={r.context} className={s.axis} x={xs[i]} y={H - M.b + 18} textAnchor="middle">
            {r.context}
          </text>
        ))}
        <text className={s.axis} x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle">
          context (ticks)
        </text>
        <text className={s.axis} x={12} y={M.t + 4} textAnchor="start">
          µs
        </text>
        {hover !== null && <line x1={xs[hover]} x2={xs[hover]} y1={M.t} y2={H - M.b} stroke="var(--ink-muted)" strokeDasharray="3 3" />}
        {series.map((se) => (
          <g key={se.key}>
            <polyline fill="none" stroke={se.color} strokeWidth={2} points={sweep.map((r, i) => `${xs[i]},${y(r[se.key])}`).join(" ")} />
            {sweep.map((r, i) => (
              <circle key={i} cx={xs[i]} cy={y(r[se.key])} r={hover === i ? 5 : 4} fill={se.color} stroke="var(--panel)" strokeWidth={2} />
            ))}
            {lastRow && (
              <text x={(xs[last] ?? 0) + 10} y={y(lastRow[se.key]) + 4} fontSize={12} fill="var(--ink)">
                {se.key === "recompute_us" ? "Recompute" : "KV cache"}
              </text>
            )}
          </g>
        ))}
      </svg>
      {hover !== null && sweep[hover] && (
        <div className={s.tip} style={{ left: `${((xs[hover] ?? 0) / W) * 100}%`, top: `${(y(sweep[hover].recompute_us) / H) * 100}%` }}>
          {sweep[hover].context} ticks: recompute {us(sweep[hover].recompute_us)}, KV cache {us(sweep[hover].kv_cache_us)}
        </div>
      )}
    </div>
  );
}
