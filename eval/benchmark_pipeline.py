"""Per-stage latency benchmark over N frames."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date
from pathlib import Path

import numpy as np

from pipeline.detector import detector_config_for_scene
from pipeline.loader import open_scene
from pipeline.pipeline import PerceptionPipeline, PipelineConfig
from pipeline.preprocess import get_backend


def percentiles(values: list[float]) -> dict:
    arr = np.array(values)
    return {
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "mean": round(float(arr.mean()), 3),
    }


def run(scene_id: str, n_frames: int, backend: str | None = None) -> dict:
    scene = open_scene(scene_id)
    cfg = PipelineConfig()
    cfg.detector = detector_config_for_scene(scene_id)
    if backend:
        cfg.detector.backend = backend
    pipe = PerceptionPipeline(cfg)
    stages: dict[str, list[float]] = {}
    totals: list[float] = []
    n = min(n_frames, len(scene))

    for i in range(n):
        frame = scene.frame_at(i % len(scene))
        t0 = time.perf_counter()
        pipe.process(frame)
        totals.append((time.perf_counter() - t0) * 1000)
        for stage, ms in pipe.last_metrics["latency_ms"].items():
            stages.setdefault(stage, []).append(ms)

    return {
        "date": date.today().isoformat(),
        "scene": scene_id,
        "n_frames": n,
        "backends": {"preprocess": get_backend(), "detector": pipe.detector.backend_name},
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "stages_ms": {k: percentiles(v) for k, v in stages.items()},
        "end_to_end_ms": percentiles(totals),
        "throughput_fps": round(1000.0 / float(np.mean(totals)), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="kitti_0005")
    ap.add_argument("--frames", type=int, default=154)
    ap.add_argument("--out", default="benchmarks/latency_kitti_v1.json")
    ap.add_argument("--backend", default=None,
                    help="force a detector backend (cluster|onnx|tensorrt); "
                         "default: the scene's normal auto resolution")
    args = ap.parse_args()

    result = run(args.scene, args.frames, backend=args.backend)
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

