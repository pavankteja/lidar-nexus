"""Tracking evaluation: MOTA / MOTP / ID switches against ground truth."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from pipeline.detector import detector_config_for_scene
from pipeline.kitti_labels import in_camera_fov
from pipeline.loader import open_scene
from pipeline.pipeline import PerceptionPipeline, PipelineConfig

MATCH_GATE_M = 2.0


def evaluate_scene(scene_id: str, n_frames: int, backend: str | None = None) -> dict:
    scene = open_scene(scene_id)
    cfg = PipelineConfig()
    cfg.detector = detector_config_for_scene(scene_id)
    if backend:
        cfg.detector.backend = backend
    pipe = PerceptionPipeline(cfg)

    n_gt = 0
    false_pos = 0
    false_neg = 0
    id_switches = 0
    dist_sum = 0.0
    n_matches = 0
    gt_to_track: dict[int, int] = {}
    gt_last_pos: dict[int, np.ndarray] = {}
    TELEPORT_M = 10.0

    fov_only = scene_id.startswith("kitti_")
    n = min(n_frames, len(scene))
    for i in range(n):
        frame = scene.frame_at(i)
        pipe.process_frame(frame)
        tracks = [t for t in pipe.tracker.tracks if t.state == "active"]

        gt_centers = [(g.track_id, g.center[:2]) for g in frame.gt_boxes
                      if not fov_only or in_camera_fov(g.center[0], g.center[1])]
        trk_centers = {t.id: t.kf.x[0:2] for t in tracks
                       if not fov_only or in_camera_fov(t.kf.x[0], t.kf.x[1])}
        n_gt += len(gt_centers)

        unmatched_tracks = dict(trk_centers)
        for gid, gc in gt_centers:
            if gid in gt_last_pos and np.linalg.norm(gc - gt_last_pos[gid]) > TELEPORT_M:
                gt_to_track.pop(gid, None)
            gt_last_pos[gid] = gc
            best_id, best_d = None, MATCH_GATE_M
            for tid, tc in unmatched_tracks.items():
                d = float(np.linalg.norm(gc - tc))
                if d < best_d:
                    best_id, best_d = tid, d
            if best_id is None:
                false_neg += 1
                continue
            del unmatched_tracks[best_id]
            dist_sum += best_d
            n_matches += 1
            if gid in gt_to_track and gt_to_track[gid] != best_id:
                id_switches += 1
            gt_to_track[gid] = best_id
        false_pos += len(unmatched_tracks)

    mota = 1.0 - (false_neg + false_pos + id_switches) / max(n_gt, 1)
    motp = dist_sum / max(n_matches, 1)
    return {
        "scene": scene_id,
        "detector_backend": pipe.detector.backend_name,
        "n_frames": n,
        "n_gt": n_gt,
        "MOTA": round(mota, 4),
        "MOTP_m": round(motp, 4),
        "ID_switches": id_switches,
        "FP": false_pos,
        "FN": false_neg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="kitti_0005",
                    help="comma-separated scene ids (real KITTI drives)")
    ap.add_argument("--frames", type=int, default=154, help="max frames per scene")
    ap.add_argument("--out", default="benchmarks/tracking_kitti_v1.json")
    ap.add_argument("--backend", default=None,
                    help="force a detector backend (cluster|onnx|tensorrt)")
    args = ap.parse_args()

    scene_ids = [s.strip() for s in args.scenes.split(",") if s.strip()]
    per_scene = [evaluate_scene(s, args.frames, backend=args.backend)
                 for s in scene_ids]
    is_real = any(not s.startswith("synth_") for s in scene_ids)
    summary = {
        "date": date.today().isoformat(),
        "ground_truth": ("KITTI raw tracklet annotations with persistent "
                         "tracklet ids") if is_real
                        else "synthetic scripted actors (actor index as id)",
        "note": ("real sensor data" if is_real
                 else "synthetic harness validation: mock detector = GT + noise "
                      "(sigma=0.12m, dropout=6%, FP rate=0.35/frame); numbers "
                      "characterise the tracker under controlled noise, not a "
                      "learned detector"),
        "scenes": per_scene,
        "overall": {
            "MOTA": round(float(np.mean([s["MOTA"] for s in per_scene])), 4),
            "MOTP_m": round(float(np.mean([s["MOTP_m"] for s in per_scene])), 4),
            "ID_switches_avg": round(float(np.mean([s["ID_switches"] for s in per_scene])), 1),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

