import { useEffect, useRef, useState } from 'react';

function summarise(meta) {
  const objects = meta?.objects ?? [];
  const counts = { car: 0, pedestrian: 0, cyclist: 0 };
  for (const o of objects) {
    if (counts[o.cls] != null) counts[o.cls] += 1;
  }
  return { counts, seq: meta?.seq };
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
      </div>
    </div>
  );
}
