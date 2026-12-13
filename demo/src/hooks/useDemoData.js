import { useEffect, useRef } from 'react';
import { inflate, parseFrame } from '../protocol';

const FALLBACK_FRAMES = 150;
const FETCH_CONCURRENCY = 6;
const START_BUFFER = 10;
const DECODE_AHEAD = 6;

export function useDemoData({ onFrame, paused = false }) {
  const pausedRef = useRef(paused);
  pausedRef.current = paused;
  const latestRef = useRef(null);
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;

  useEffect(() => {
    let alive = true;
    let timer = null;
    let numFrames = FALLBACK_FRAMES;
    let frameMs = 100;
    let backend = null;
    const raw = [];
    const decoded = new Map();
    const decoding = new Set();
    let loaded = 0;
    let cursor = 0;
    let nextAt = 0;

    const fetchFrame = (i) =>
      fetch(`frames/${String(i).padStart(3, '0')}.bin`)
        .then((res) => (res.ok ? res.arrayBuffer() : Promise.reject(new Error(res.status))))
        .then((buf) => { raw[i] = buf; loaded += 1; })
        .catch(() => new Promise((r) => setTimeout(r, 1000)).then(() => alive && fetchFrame(i)));

    const fetchAll = async () => {
      let next = 0;
      const worker = async () => {
        while (alive && next < numFrames) await fetchFrame(next++);
      };
      await Promise.all(Array.from({ length: FETCH_CONCURRENCY }, worker));
    };

    const decodeAhead = () => {
      for (let k = 0; k < DECODE_AHEAD; k++) {
        const i = (cursor + k) % numFrames;
        if (decoded.has(i) || decoding.has(i) || !raw[i]) continue;
        decoding.add(i);
        inflate(raw[i]).then((buf) => {
          const frame = parseFrame(buf);
          frame.seq = i;
          if (backend) frame.meta.backend = backend;
          decoded.set(i, frame);
          decoding.delete(i);
        });
      }
    };

    const tick = () => {
      if (!alive) return;
      decodeAhead();
      const frame = decoded.get(cursor);
      if (frame) {
        decoded.delete(cursor);
        latestRef.current = frame;
        if (!pausedRef.current) onFrameRef.current?.(frame);
        cursor = (cursor + 1) % numFrames;
      }
      nextAt = Math.max(nextAt + frameMs, performance.now() + 5);
      timer = setTimeout(tick, nextAt - performance.now());
    };

    fetch('frames/manifest.json')
      .then((res) => (res.ok ? res.json() : null))
      .catch(() => null)
      .then((manifest) => {
        if (manifest?.n_frames) numFrames = manifest.n_frames;
        if (manifest?.fps) frameMs = 1000 / manifest.fps;
        backend = manifest?.backend ?? null;
        const t0 = performance.now();
        fetchAll();
        let shownFirst = false;
        const waitForBuffer = () => {
          if (!alive) return;
          if (!shownFirst && raw[0]) {
            shownFirst = true;
            inflate(raw[0]).then((buf) => {
              const frame = parseFrame(buf);
              frame.seq = 0;
              onFrameRef.current?.(frame);
            });
          }
          const rate = loaded / Math.max((performance.now() - t0) / 1000, 0.001);
          const playRate = 1000 / frameMs;
          const needed = Math.max(START_BUFFER, Math.ceil((1 - rate / playRate) * numFrames));
          if (loaded >= Math.min(needed, numFrames)) {
            nextAt = performance.now();
            tick();
          } else {
            setTimeout(waitForBuffer, 100);
          }
        };
        waitForBuffer();
      });

    return () => { alive = false; clearTimeout(timer); };
  }, []);

  return {
    status: 'streaming',
    goLive: () => { if (latestRef.current) onFrameRef.current?.(latestRef.current); },
  };
}
