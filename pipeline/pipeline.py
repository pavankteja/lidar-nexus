"""Pipeline orchestration: load -> preprocess -> detect -> track -> serialize."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .detector import Detector, DetectorConfig
from .loader import Dataset, PointCloudFrame
from .preprocess import PreprocessConfig, get_backend, preprocess
from .risk import annotate as annotate_risk
from .serializer import encode_frame
from .tracker import ByteTracker, TrackerConfig

logger = logging.getLogger("nexus.pipeline")

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "pipeline.jsonl"


@dataclass
class PipelineConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    include_ground_in_stream: bool = True
    log_to_file: bool = False


class StageTimer:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._t0 = 0.0

    def start(self) -> None:
        self._t0 = time.perf_counter()

    def lap(self, stage: str) -> None:
        t = time.perf_counter()
        self.timings[stage] = (t - self._t0) * 1000.0
        self._t0 = t

    @property
    def total_ms(self) -> float:
        return sum(self.timings.values())


@dataclass
class FrameResult:
    """Un-encoded pipeline output; the server encodes per-client LOD from this."""

    seq: int
    timestamp_ms: float
    points: np.ndarray
    objects: list[dict]
    meta: dict


class PerceptionPipeline:
    """Stateful per-scene pipeline."""

    LOG_FLUSH_EVERY = 50

    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg or PipelineConfig()
        self.detector = Detector(self.cfg.detector)
        self.tracker = ByteTracker(self.cfg.tracker)
        self._fps_window: deque[float] = deque(maxlen=30)
        self._last_frame_t: float | None = None
        self._last_ts: float | None = None
        self._last_scene_frame: int | None = None
        self.last_metrics: dict = {}
        self._log_buffer: list[str] = []

    def process(self, frame: PointCloudFrame) -> bytes:
        """Run one frame through the full pipeline; returns the wire packet."""
        r = self.process_frame(frame)
        t0 = time.perf_counter()
        packet = encode_frame(r.seq, r.timestamp_ms, r.points, r.objects, r.meta)
        self.last_metrics["latency_ms"]["serialize"] = round((time.perf_counter() - t0) * 1000, 2)
        return packet

    def process_frame(self, frame: PointCloudFrame) -> FrameResult:
        """Run all stages except serialization."""
        timer = StageTimer()
        timer.start()

        try:
            pre = preprocess(frame.points, self.cfg.preprocess)
        except Exception:
            logger.warning("preprocess failed on frame %s, skipping", frame.seq, exc_info=True)
            pre = {"points": np.empty((0, 4), np.float32), "ground": np.empty((0, 4), np.float32)}
        timer.lap("preproc")

        detections = self.detector.detect(frame, pre["points"])
        timer.lap("detect")

        if (self._last_scene_frame is not None
                and frame.scene_frame < self._last_scene_frame):
            logger.info("scene %s wrapped (frame %d -> %d): resetting tracker",
                        frame.scene_id, self._last_scene_frame, frame.scene_frame)
            self.tracker = ByteTracker(self.cfg.tracker)
        self._last_scene_frame = frame.scene_frame

        dt = 0.1
        if self._last_ts is not None:
            d = frame.timestamp - self._last_ts
            if 0.0 < d <= 0.5:
                dt = d
        self._last_ts = frame.timestamp

        ego = frame.ego
        active_tracks = self.tracker.update(detections, ego=ego, dt=dt)
        timer.lap("track")

        evx = ego.vx if ego else 0.0
        evy = ego.vy if ego else 0.0
        ewz = ego.wz if ego else 0.0
        objects = []
        for trk in active_tracks:
            o = trk.to_dict()
            px, py = o["pos"][0], o["pos"][1]
            rel = (o["vel"][0] - evx + ewz * py, o["vel"][1] - evy - ewz * px)
            objects.append(annotate_risk(o, rel_vel=rel))
        min_ttc = min((o["ttc"] for o in objects if o["ttc"] is not None), default=None)
        n_risk = sum(1 for o in objects if o["risk"] in ("critical", "warning"))
        timer.lap("risk")

        if self.cfg.include_ground_in_stream and len(pre["ground"]):
            stream_points = np.vstack([pre["points"], pre["ground"]])
        else:
            stream_points = pre["points"]

        now = time.perf_counter()
        if self._last_frame_t is not None:
            self._fps_window.append(now - self._last_frame_t)
        self._last_frame_t = now
        fps = (len(self._fps_window) / sum(self._fps_window)) if self._fps_window else 0.0
        gt = [
            {
                "cls": g.cls,
                "pos": [round(float(v), 3) for v in g.center],
                "dim": [round(float(v), 3) for v in g.dims],
                "yaw": round(float(g.yaw), 4),
            }
            for g in frame.gt_boxes
        ]
        ground_z = round(float(np.median(pre["ground"][:, 2])), 3) if len(pre["ground"]) else 0.0
        meta = {
            "fps": round(fps, 1),
            "scene": frame.scene_id,
            "ground_z": ground_z,
            "n_detections": len(detections),
            "backend": {"preprocess": get_backend(), "detector": self.detector.backend_name},
            "latency_ms": {k: round(v, 2) for k, v in timer.timings.items()},
            "gt_boxes": gt,
            "risk": {"min_ttc": min_ttc, "n_threats": n_risk},
            "ego": {"vx": round(evx, 3), "vy": round(evy, 3), "wz": round(ewz, 4)},
        }

        self.last_metrics = {
            "seq": frame.seq,
            "fps": round(fps, 1),
            "backend": meta["backend"],
            "n_points_in": frame.n_points,
            "n_points_out": int(stream_points.shape[0]),
            "n_detections": len(detections),
            "n_tracks": len(active_tracks),
            "latency_ms": {k: round(v, 2) for k, v in timer.timings.items()},
            "total_ms": round(timer.total_ms, 2),
        }
        if self.cfg.log_to_file:
            self._log_jsonl(self.last_metrics)
        return FrameResult(seq=frame.seq, timestamp_ms=frame.timestamp * 1000.0,
                           points=stream_points, objects=objects, meta=meta)

    def _log_jsonl(self, record: dict) -> None:
        """Buffer metric records and write them in batches."""
        self._log_buffer.append(json.dumps(record))
        if len(self._log_buffer) >= self.LOG_FLUSH_EVERY:
            self.flush_logs()

    def flush_logs(self) -> None:
        if not self._log_buffer:
            return
        lines, self._log_buffer = self._log_buffer, []
        try:
            LOG_PATH.parent.mkdir(exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            logger.warning("failed to append %d records to %s",
                           len(lines), LOG_PATH, exc_info=True)


def run_scene(dataset: Dataset, cfg: PipelineConfig | None = None):
    """Generator: yields (packet, metrics) for every frame in a scene."""
    pipe = PerceptionPipeline(cfg)
    try:
        for frame in dataset.frames():
            packet = pipe.process(frame)
            yield packet, pipe.last_metrics
    finally:
        pipe.flush_logs()

