"""Detection evaluation: per-class Average Precision at BEV IoU thresholds."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from pipeline.detector import (
    CLASS_NAMES,
    Detector,
    bev_iou,
    detector_config_for_scene,
)
from pipeline.kitti_labels import in_camera_fov
from pipeline.loader import open_scene
from pipeline.preprocess import preprocess


def average_precision(scored: list[tuple[float, bool]], n_gt: int) -> float:
    """11-point interpolated AP from (confidence, is_true_positive) pairs."""
    if n_gt == 0 or not scored:
        return 0.0
    scored.sort(key=lambda x: -x[0])
    tp_cum = np.cumsum([1 if tp else 0 for _, tp in scored])
    fp_cum = np.cumsum([0 if tp else 1 for _, tp in scored])
    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        mask = recall >= r
        ap += float(precision[mask].max()) if mask.any() else 0.0
    return ap / 11


def _iou_matcher(threshold: float):
    """Match on BEV IoU >= threshold; higher IoU is a better match."""
    def score(det, g) -> float | None:
        iou = bev_iou(det.to_box7(), np.array([*g.center, *g.dims, g.yaw]))
        return iou if iou >= threshold else None
    return score


def _dist_matcher(threshold_m: float):
    """Match on BEV centre distance <= threshold (metres)."""
    def score(det, g) -> float | None:
        d = float(np.linalg.norm(det.center[:2] - g.center[:2]))
        return -d if d <= threshold_m else None
    return score


METRICS = {
    "AP@IoU=0.5": _iou_matcher(0.5),
    "AP@IoU=0.7": _iou_matcher(0.7),
    "AP@dist=1m": _dist_matcher(1.0),
    "AP@dist=2m": _dist_matcher(2.0),
}


def evaluate(scene_ids: list[str], n_frames: int) -> tuple[dict, dict]:
    results: dict[str, dict[str, float]] = {c: {} for c in CLASS_NAMES}
    backends: dict[str, str] = {}

    for metric_name, matcher in METRICS.items():
        scored: dict[str, list[tuple[float, bool]]] = {c: [] for c in CLASS_NAMES}
        n_gt: dict[str, int] = {c: 0 for c in CLASS_NAMES}

        for scene_id in scene_ids:
            scene = open_scene(scene_id)
            detector = Detector(detector_config_for_scene(scene_id))
            backends[scene_id] = detector.backend_name
            fov_only = scene_id.startswith("kitti_")
            for i in range(min(n_frames, len(scene))):
                frame = scene.frame_at(i)
                pre = preprocess(frame.points)
                dets = detector.detect(frame, pre["points"])
                gt_boxes = [g for g in frame.gt_boxes
                            if not fov_only or in_camera_fov(g.center[0], g.center[1])]
                if fov_only:
                    dets = [d for d in dets if in_camera_fov(d.center[0], d.center[1])]

                for g in gt_boxes:
                    n_gt[g.cls] += 1
                matched_gt: set[int] = set()
                for det in sorted(dets, key=lambda d: -d.confidence):
                    best_j, best_score = None, None
                    for j, g in enumerate(gt_boxes):
                        if g.cls != det.cls or j in matched_gt:
                            continue
                        s = matcher(det, g)
                        if s is not None and (best_score is None or s > best_score):
                            best_j, best_score = j, s
                    if best_j is not None:
                        matched_gt.add(best_j)
                        scored[det.cls].append((det.confidence, True))
                    else:
                        scored[det.cls].append((det.confidence, False))

        for cls in CLASS_NAMES:
            results[cls][metric_name] = round(average_precision(scored[cls], n_gt[cls]), 4)
            results[cls]["n_gt"] = n_gt[cls]

    return results, backends


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="kitti_0005",
                    help="comma-separated scene ids (real KITTI drives)")
    ap.add_argument("--frames", type=int, default=154, help="max frames per scene")
    ap.add_argument("--out", default="benchmarks/detection_kitti_v1.json")
    args = ap.parse_args()

    scene_ids = [s.strip() for s in args.scenes.split(",") if s.strip()]
    results, backends = evaluate(scene_ids, args.frames)
    is_real = any(not s.startswith("synth_") for s in scene_ids)
    payload = {
        "date": date.today().isoformat(),
        "scenes": scene_ids,
        "detector_backends": backends,
        "ground_truth": ("KITTI raw tracklet annotations (velodyne frame, "
                         "Van counted as car)") if is_real
                        else "synthetic scripted actors",
        "metric": ("BEV AP, 11-point interpolation; IoU-matched (KITTI-style) "
                   "and centre-distance-matched (nuScenes-style)"),
        "note": ("real sensor data" if is_real
                 else "synthetic harness validation: mock detector = GT + noise, "
                      "numbers characterise the eval harness, not a learned model"),
        "per_class": results,
    }
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

