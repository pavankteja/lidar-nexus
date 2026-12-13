import { useEffect, useRef, useState } from 'react';

function ttcBand(ttc) {
  if (ttc == null || !isFinite(ttc)) return { label: 'CLEAR', cls: 'low', mark: '✓' };
  if (ttc < 1.5) return { label: 'CRITICAL', cls: 'critical', mark: '⚠' };
  if (ttc < 3.5) return { label: 'HIGH', cls: 'high', mark: '⚠' };
  if (ttc < 8) return { label: 'MEDIUM', cls: 'medium', mark: '•' };
  return { label: 'LOW', cls: 'low', mark: '✓' };
}

function summarise(meta) {
  const objects = meta?.objects ?? [];
  const counts = { car: 0, pedestrian: 0, cyclist: 0 };
  const ttcs = [];
  for (const o of objects) {
    if (counts[o.cls] != null) counts[o.cls] += 1;
    if (o.ttc != null && isFinite(o.ttc)) ttcs.push(o.ttc);
  }
  const minTtc = ttcs.length ? Math.min(...ttcs) : null;
  const avgTtc = ttcs.length ? ttcs.reduce((a, b) => a + b, 0) / ttcs.length : null;
  return { counts, minTtc, avgTtc, seq: meta?.seq, frame: objects.length };
}

export default function ScenePanel({ frameRef, fpsRef }) {
  const [s, setS] = useState(null);
  const fpsSmooth = useRef(0);

  useEffect(() => {
    const t = setInterval(() => {
      const frame = frameRef.current;
      if (!frame) return;
      const fps = fpsRef.current ?? 0;
      fpsSmooth.current = fpsSmooth.current ? fpsSmooth.current * 0.7 + fps * 0.3 : fps;
      setS({ ...summarise(frame.meta), seq: frame.seq, fps: fpsSmooth.current });
    }, 250);
    return () => clearInterval(t);
  }, [frameRef, fpsRef]);

  if (!s) return null;
  const minBand = ttcBand(s.minTtc);
  const avgBand = ttcBand(s.avgTtc);

  return (
    <div className="scene-panel glass side-card">
      <div className="scene-body">
        <div className="side-title">SCENE</div>
        <div className="scene-counts">
          <div className="scene-row">
            <span className="dot dot-car" />Vehicles
            <span className="scene-num">{s.counts.car}</span>
          </div>
          <div className="scene-row">
            <span className="dot dot-pedestrian" />Pedestrians
            <span className="scene-num">{s.counts.pedestrian}</span>
          </div>
          <div className="scene-row">
            <span className="dot dot-cyclist" />Cyclists
            <span className="scene-num">{s.counts.cyclist}</span>
          </div>
        </div>
        <div className="scene-ttc">
          <div className="scene-row">
            Nearest contact
            <span className="scene-num">{s.minTtc != null ? `${s.minTtc.toFixed(1)} s` : ''}</span>
            <span className={`scene-band band-${minBand.cls}`}>{minBand.mark} {minBand.label}</span>
          </div>
          <div className="scene-row">
            Average contact
            <span className="scene-num">{s.avgTtc != null ? `${s.avgTtc.toFixed(1)} s` : ''}</span>
            <span className={`scene-band band-${avgBand.cls}`}>{avgBand.mark} {avgBand.label}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
