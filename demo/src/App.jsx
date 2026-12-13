import { useCallback, useEffect, useRef, useState } from 'react';
import { SceneManager } from './scene/SceneManager';
import { useDemoData } from './hooks/useDemoData';
import ControlPanel from './components/ControlPanel';
import ScenePanel from './components/ScenePanel';
import ObjectTable from './components/ObjectTable';
import RiskGauge from './components/RiskGauge';
import LatencyPanel from './components/LatencyPanel';
import MetricsHUD from './components/MetricsHUD';

const LATENCY_HISTORY = 120;

export default function App() {
  const containerRef = useRef(null);
  const managerRef = useRef(null);
  const frameRef = useRef(null);
  const clientFpsRef = useRef(0);
  const arrivalsRef = useRef([]);
  const latencyRef = useRef([]);
  const [hud, setHud] = useState(null);

  const [lod, setLodState] = useState(0);
  const [classVisible, setClassVisible] = useState({ car: true, pedestrian: true, cyclist: true });
  const [showGt, setShowGt] = useState(false);
  const [showLabels, setShowLabels] = useState(true);
  const [showPred, setShowPred] = useState(true);

  const [panel, setPanel] = useState({ objects: [], risk: null });
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    const mgr = new SceneManager(containerRef.current);
    managerRef.current = mgr;
    return () => { mgr.dispose(); };
  }, []);

  useEffect(() => {
    const t = setInterval(() => {
      const meta = frameRef.current?.meta;
      if (meta) setPanel({ objects: meta.objects ?? [], risk: meta.risk ?? null });
      const f = frameRef.current;
      if (f) setHud({ pipelineFps: 1000 / Math.max(Object.values(f.meta?.latency_ms ?? {}).reduce((a, b) => a + b, 0), 1), nObjects: f.nObjects, nPoints: f.nPoints, backend: f.meta?.backend });
    }, 250);
    return () => clearInterval(t);
  }, []);

  const onFrame = useCallback((frame) => {
    frameRef.current = frame;
    managerRef.current?.applyFrame(frame);

    const arr = arrivalsRef.current;
    arr.push(performance.now());
    if (arr.length > 10) arr.shift();
    if (arr.length > 1) {
      const span = arr[arr.length - 1] - arr[0];
      clientFpsRef.current = span > 0 ? ((arr.length - 1) * 1000) / span : 0;
    }
    const lat = frame.meta?.latency_ms;
    if (lat) {
      const hist = latencyRef.current;
      hist.push({ stages: lat, total: Object.values(lat).reduce((a, b) => a + b, 0) });
      if (hist.length > LATENCY_HISTORY) hist.shift();
    }
  }, []);

  const stream = useDemoData({ onFrame, paused });

  const setLod = (level) => {
    setLodState(level);
    managerRef.current?.setOptions({ lod: level });
  };
  const onClassToggle = (cls) => {
    const next = { ...classVisible, [cls]: !classVisible[cls] };
    setClassVisible(next);
    managerRef.current?.setOptions({ classVisible: next });
  };
  const onGtToggle = () => {
    setShowGt(!showGt);
    managerRef.current?.setOptions({ showGt: !showGt });
  };
  const onLabelsToggle = () => {
    setShowLabels(!showLabels);
    managerRef.current?.setOptions({ showLabels: !showLabels });
  };
  const onPredToggle = () => {
    setShowPred(!showPred);
    managerRef.current?.setOptions({ showPred: !showPred });
  };
  const onTogglePause = () => {
    if (paused) stream.goLive();
    setPaused(!paused);
  };

  return (
    <div className="app">
      <div ref={containerRef} className="viewport" />
      <div className="col-left">
        <ControlPanel
          lod={lod} onLod={setLod}
          classVisible={classVisible} onClassToggle={onClassToggle}
          showGt={showGt} onGtToggle={onGtToggle}
          showLabels={showLabels} onLabelsToggle={onLabelsToggle}
          showPred={showPred} onPredToggle={onPredToggle}
          onView={(v) => managerRef.current?.setView(v)}
          paused={paused} onTogglePause={onTogglePause}
        />
      </div>

      <div className="sidebar">
        <ScenePanel frameRef={frameRef} fpsRef={clientFpsRef} />
        <RiskGauge risk={panel.risk} />
        <ObjectTable objects={panel.objects} />
        <LatencyPanel latencyRef={latencyRef} visible />
      </div>
      <MetricsHUD hud={hud} status="streaming" />
    </div>
  );
}
