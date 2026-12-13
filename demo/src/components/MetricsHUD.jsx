const DETECTORS = { tensorrt: 'TensorRT', 'onnx-cuda': 'ONNX (CUDA)', 'onnx-cpu': 'ONNX (CPU)', cluster: 'Clustering', mock: 'Mock' };
const PREPROCESS = { cpp: 'C++', numpy: 'NumPy' };

function detectorName(raw = '') {
  const [main, rear] = raw.split('+');
  const name = DETECTORS[main] ?? main;
  return rear ? `${name} + rear` : name;
}

export default function MetricsHUD({ hud, status }) {
  if (!hud) {
    return <div className="hud glass">{status === 'streaming' ? 'Waiting for frames' : status}</div>;
  }
  const stats = [
    [(hud.pipelineFps ?? 0).toFixed(1), 'FPS'],
    [hud.nObjects, 'Objects'],
    [`${(hud.nPoints / 1000).toFixed(0)}k`, 'Points'],
  ];
  return (
    <div className="hud glass">
      <div className="hud-stats">
        {stats.map(([v, l]) => (
          <div className="hud-stat" key={l}><span className="hud-val">{v}</span><span className="hud-lbl">{l}</span></div>
        ))}
      </div>
      <div className="hud-kv"><span>Detector</span><b>{detectorName(hud.backend?.detector)}</b></div>
      <div className="hud-kv"><span>Preprocess</span><b>{PREPROCESS[hud.backend?.preprocess] ?? hud.backend?.preprocess}</b></div>
    </div>
  );
}
