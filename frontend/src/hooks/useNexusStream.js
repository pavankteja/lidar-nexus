import { useCallback, useEffect, useRef, useState } from 'react';
import { parseFrame } from '../protocol';

export function useNexusStream({ lod = 0, onFrame, paused = false }) {
  const wsRef = useRef(null);
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;
  const lodRef = useRef(lod);
  lodRef.current = lod;
  const pausedRef = useRef(paused);
  pausedRef.current = paused;
  const latestRef = useRef(null);

  const [status, setStatus] = useState('connecting');
  const [hud, setHud] = useState(null);
  const lastHudUpdate = useRef(0);
  const wsLatency = useRef(0);
  const lastFrameAt = useRef(0);

  useEffect(() => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    ws.binaryType = 'arraybuffer';
    wsRef.current = ws;
    setStatus('connecting');

    ws.onopen = () => {
      setStatus('streaming');
      ws.send(JSON.stringify({ type: 'lod', level: lodRef.current }));
    };
    ws.onclose = () => setStatus('disconnected');
    ws.onerror = () => setStatus('error');

    ws.onmessage = (ev) => {
      if (typeof ev.data === 'string') return;
      const t = performance.now();
      if (lastFrameAt.current) wsLatency.current = t - lastFrameAt.current;
      lastFrameAt.current = t;

      const frame = parseFrame(ev.data);
      latestRef.current = frame;
      if (pausedRef.current) return;
      onFrameRef.current?.(frame);

      if (t - lastHudUpdate.current > 200) {
        lastHudUpdate.current = t;
        setHud({
          seq: frame.seq,
          pipelineFps: frame.meta.fps,
          nPoints: frame.nPoints,
          nObjects: frame.nObjects,
          latency: frame.meta.latency_ms,
          backend: frame.meta.backend,
          interFrameMs: wsLatency.current,
          lodLevel: frame.lodLevel,
        });
      }
    };

    return () => ws.close();
  }, []);

  const send = useCallback((obj) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(obj));
    }
  }, []);

  return {
    status,
    hud,
    setLod: (level) => send({ type: 'lod', level }),
    goLive: () => { if (latestRef.current) onFrameRef.current?.(latestRef.current); },
  };
}
