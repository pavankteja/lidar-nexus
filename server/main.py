"""NEXUS streaming server."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from pipeline.detector import detector_config_for_scene
from pipeline.loader import list_scenes, open_scene
from pipeline.pipeline import FrameResult, PerceptionPipeline, PipelineConfig
from pipeline.serializer import encode_frame

from .frame_buffer import create_frame_buffer
from .lod import apply_lod

logger = logging.getLogger("nexus.server")

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
LIVE_SCENE = os.environ.get("NEXUS_LIVE_SCENE", "synth_000")
LIVE_FPS = float(os.environ.get("NEXUS_LIVE_FPS", "20"))

app = FastAPI(title="NEXUS", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def make_pipeline(scene_id: str) -> PerceptionPipeline:
    """Build a pipeline with the detector backend chosen per data source."""
    cfg = PipelineConfig()
    cfg.detector = detector_config_for_scene(scene_id)
    return PerceptionPipeline(cfg)


def encode_for_lod(result: FrameResult, level: int, cache: dict[int, bytes]) -> bytes:
    """Encode a frame at the requested LOD, caching per level per frame."""
    if level not in cache:
        pts = apply_lod(result.points, result.objects, level)
        cache[level] = encode_frame(result.seq, result.timestamp_ms, pts,
                                    result.objects, result.meta, lod_level=level)
    return cache[level]


class Client:
    """One connected viewer: its LOD level and a single-slot send mailbox."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.lod = 0
        self.pending: bytes | None = None
        self.wake = asyncio.Event()
        self.alive = True
        self.task: asyncio.Task | None = None

    def offer(self, payload: bytes) -> None:
        """Queue the latest frame for this client, dropping any unsent older one."""
        self.pending = payload
        self.wake.set()

    async def pump(self) -> None:
        try:
            while self.alive:
                await self.wake.wait()
                self.wake.clear()
                payload, self.pending = self.pending, None
                if payload is not None:
                    await self.ws.send_bytes(payload)
        except Exception:
            self.alive = False


class LiveHub:
    """Runs ONE pipeline and fans frames out to every connected client."""

    def __init__(self) -> None:
        self.clients: dict[WebSocket, Client] = {}
        self.buffer = create_frame_buffer()
        self.metrics: dict = {}
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    async def attach(self, ws: WebSocket) -> None:
        async with self._lock:
            client = Client(ws)
            self.clients[ws] = client
            client.task = asyncio.create_task(client.pump())
            latest = self.buffer.latest()
            if latest:
                client.offer(latest)
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._run())

    async def detach(self, ws: WebSocket) -> None:
        async with self._lock:
            client = self.clients.pop(ws, None)
        if client:
            client.alive = False
            client.wake.set()
            if client.task:
                client.task.cancel()

    def set_lod(self, ws: WebSocket, level: int) -> None:
        client = self.clients.get(ws)
        if client:
            client.lod = max(0, min(3, level))

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        pipe = make_pipeline(LIVE_SCENE)
        scene = open_scene(LIVE_SCENE)
        scene_fps = getattr(scene, "fps", LIVE_FPS)
        interval = 1.0 / scene_fps
        prev_serialize_ms = 0.0
        start = time.perf_counter()
        logger.info("live pipeline started: scene=%s fps=%.1f", LIVE_SCENE, scene_fps)
        while self.clients:
            i = int((time.perf_counter() - start) * scene_fps)
            frame = scene.frame_at(i) if hasattr(scene, "frame_at") else None
            if frame is None:
                break
            result = await loop.run_in_executor(None, pipe.process_frame, frame)
            result.meta.setdefault("latency_ms", {})["serialize"] = round(prev_serialize_ms, 2)
            cache: dict[int, bytes] = {}
            t_ser = time.perf_counter()
            payload0 = encode_for_lod(result, 0, cache)
            prev_serialize_ms = (time.perf_counter() - t_ser) * 1000.0
            self.metrics = pipe.last_metrics
            self.buffer.push(payload0)
            for client in list(self.clients.values()):
                client.offer(encode_for_lod(result, client.lod, cache))
            next_tick = start + (i + 1) * interval
            await asyncio.sleep(max(0.0, next_tick - time.perf_counter()))
        logger.info("live pipeline stopped (no clients)")


hub = LiveHub()


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await ws.accept()
    await hub.attach(ws)
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            if msg.get("type") == "lod":
                hub.set_lod(ws, int(msg.get("level", 0)))
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        await hub.detach(ws)


@app.get("/api/scenes")
def api_scenes() -> list[dict]:
    return list_scenes()


@app.get("/api/metrics")
def api_metrics() -> dict:
    return {"live": hub.metrics, "clients": len(hub.clients)}


@app.get("/api/benchmarks")
def api_benchmarks() -> dict:
    out = {}
    if BENCHMARKS_DIR.is_dir():
        for f in BENCHMARKS_DIR.glob("*.json"):
            try:
                out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return out


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

