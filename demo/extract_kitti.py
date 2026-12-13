"""Bake a KITTI scene into static demo frames."""

import gzip
import json
import os
import struct
import sys
from pathlib import Path

MAIN_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MAIN_REPO))

os.environ.setdefault("NEXUS_SURROUND", "0")

import numpy as np  # noqa: E402

from pipeline.detector import detector_config_for_scene  # noqa: E402
from pipeline.loader import open_scene  # noqa: E402
from pipeline.pipeline import PerceptionPipeline, PipelineConfig  # noqa: E402
from pipeline.preprocess import voxel_downsample  # noqa: E402

MAGIC = 0x4E455851
HEADER_FMT = "<IIdIIII"
Q_SCALE = 200.0
VOXEL = 0.12
OUT_DIR = Path(__file__).resolve().parent / "public" / "frames"


def encode_nexq(seq: int, timestamp_ms: float, points: np.ndarray,
                objects: list, meta: dict) -> bytes:
    xyz = np.clip(points[:, :3] * Q_SCALE, -32767, 32767).astype("<i2")
    intensity = np.clip(points[:, 3] * 255.0, 0, 255).astype(np.uint8)
    meta_bytes = json.dumps({"objects": objects, **meta},
                            separators=(",", ":")).encode("utf-8")
    header = struct.pack(HEADER_FMT, MAGIC, seq & 0xFFFFFFFF, timestamp_ms,
                         len(points), len(objects), len(meta_bytes), 0)
    return header + xyz.tobytes() + intensity.tobytes() + meta_bytes


def extract(scene_id: str = "kitti_0009", start: int = 220, count: int = 150) -> None:
    scene = open_scene(scene_id)
    pipe = PerceptionPipeline(PipelineConfig(
        detector=detector_config_for_scene(scene_id)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n_frames, total_bytes = 0, 0
    print(f"Extracting {len(scene)} frames from {scene_id} "
          f"(detector: {pipe.detector.backend_name})...")
    for old in OUT_DIR.glob("*.bin"):
        old.unlink()
    for k, frame in enumerate(scene.frames()):
        r = pipe.process_frame(frame)
        if k < start:
            continue
        if k >= start + count:
            break
        i = k - start
        pts = voxel_downsample(r.points, VOXEL)
        meta = dict(r.meta)
        packet = encode_nexq(i, r.timestamp_ms, pts, r.objects, meta)
        data = gzip.compress(packet, 9)
        (OUT_DIR / f"{i:03d}.bin").write_bytes(data)
        n_frames += 1
        total_bytes += len(data)
        if n_frames % 20 == 0:
            print(f"  {n_frames}/{count} frames "
                  f"({total_bytes / 1e6:.1f} MB so far)")

    (OUT_DIR / "manifest.json").write_text(json.dumps({
        "scene": scene_id, "start": start, "n_frames": n_frames, "fps": 10,
        "backend": pipe.last_metrics.get("backend"),
    }))
    print(f"Done: {n_frames} frames, {total_bytes / 1e6:.1f} MB total "
          f"({total_bytes / max(n_frames, 1) / 1e3:.0f} KB/frame avg) -> {OUT_DIR}")


if __name__ == "__main__":
    args = sys.argv[1:]
    extract(*(args[:1] + [int(a) for a in args[1:3]]))

