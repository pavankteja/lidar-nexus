import { useEffect, useRef, useState } from 'react';

const STAGES = [
  ['preproc', 'Preprocess'],
  ['detect', 'Inference'],
  ['track', 'Tracking'],
  ['risk', 'Risk'],
  ['serialize', 'Serialize'],
];
const STAGE_COLORS = {
  preproc: '#4fc3f7', detect: '#ce93d8', track: '#81c784',
  risk: '#ffb74d', serialize: '#f06292',
};
const BUDGET_MS = 100;
const WINDOW = 60;

export default function LatencyPanel({ latencyRef, visible }) {
  const [avg, setAvg] = useState(null);
  const canvasRef = useRef(null);

  useEffect(() => {
    const t = setInterval(() => {
      const hist = latencyRef.current;
      if (!hist?.length) return;
      const recent = hist.slice(-WINDOW);
      const sums = {};
      for (const h of recent) {
        for (const [k, v] of Object.entries(h.stages ?? {})) {
          sums[k] = (sums[k] ?? 0) + v;
        }
      }
      const a = {};
      for (const [k] of STAGES) a[k] = (sums[k] ?? 0) / recent.length;
      setAvg(a);
      drawSparkline(canvasRef.current, recent);
    }, 250);
    return () => clearInterval(t);
  }, [latencyRef]);

  if (!visible) return null;
  const total = avg ? STAGES.reduce((s, [k]) => s + (avg[k] ?? 0), 0) : 0;
  const over = total > BUDGET_MS;

  return (
    <div className="latency-panel glass">
      <div className="side-title">PIPELINE LATENCY</div>
      {STAGES.map(([k, label]) => {
        const ms = avg?.[k] ?? 0;
        const pct = Math.min(100, (ms / BUDGET_MS) * 100);
        return (
          <div className="lp-row" key={k}>
            <span className="lp-label" style={{ color: STAGE_COLORS[k] }}>{label}</span>
            <span className="lp-ms">{ms.toFixed(1)} ms</span>
            <span className="lp-bar">
              <i style={{ width: `${pct}%`, background: STAGE_COLORS[k] }} />
            </span>
          </div>
        );
      })}
      <div className="lp-sep" />
      <div className="lp-row lp-total">
        <span className="lp-label">Total</span>
        <span className="lp-ms">{total.toFixed(1)} ms</span>
      </div>
      <canvas ref={canvasRef} width={214} height={40} className="lp-spark" />
    </div>
  );
}

function drawSparkline(canvas, hist) {
  if (!canvas || !hist?.length) return;
  const ctx = canvas.getContext('2d');
  const { width: W, height: H } = canvas;
  ctx.clearRect(0, 0, W, H);
  const maxMs = Math.max(BUDGET_MS, ...hist.map((h) => h.total));
  const xStep = W / Math.max(hist.length - 1, 1);
  const yOf = (ms) => H - 2 - (ms / maxMs) * (H - 4);

  ctx.strokeStyle = 'rgba(255,59,78,0.35)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(0, yOf(BUDGET_MS));
  ctx.lineTo(W, yOf(BUDGET_MS));
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.beginPath();
  hist.forEach((h, i) => {
    const x = i * xStep;
    i === 0 ? ctx.moveTo(x, yOf(h.total)) : ctx.lineTo(x, yOf(h.total));
  });
  ctx.strokeStyle = '#00e5ff';
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.lineTo((hist.length - 1) * xStep, H);
  ctx.lineTo(0, H);
  ctx.closePath();
  ctx.fillStyle = 'rgba(0,229,255,0.08)';
  ctx.fill();
}
