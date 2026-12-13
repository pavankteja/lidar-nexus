"""Per-class Average Precision on a KITTI drive (rotated BEV IoU)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from pipeline.detector import CLASS_NAMES, Detector, detector_config_for_scene
from pipeline.kitti_labels import in_camera_fov
from pipeline.loader import open_scene
from pipeline.preprocess import preprocess

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "eval_output"
IOU_THRESHOLDS = (0.5, 0.7)
PR_REPORT_IOU = 0.5


def _bev_corners(box: np.ndarray) -> np.ndarray:
    """Four BEV corners (CCW) of a [x,y,z,l,w,h,yaw] box."""
    x, y = float(box[0]), float(box[1])
    length, width = float(box[3]), float(box[4])
    c, s = math.cos(float(box[6])), math.sin(float(box[6]))
    hl, hw = length / 2.0, width / 2.0
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def _polygon_area(poly: np.ndarray) -> float:
    """Shoelace area of a polygon given as (N, 2) ordered vertices."""
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _inside(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """True if p is on the inside (left) of the directed edge a->b (CCW)."""
    edge = b - a
    return (edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])) >= -1e-12


def _clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: clip convex ``subject`` against convex ``clip``."""
    output = list(subject)
    n = len(clip)
    for i in range(n):
        a = clip[i]
        b = clip[(i + 1) % n]
        inputs, output = output, []
        if not inputs:
            break
        for j in range(len(inputs)):
            cur = inputs[j]
            prev = inputs[j - 1]
            cur_in, prev_in = _inside(cur, a, b), _inside(prev, a, b)
            if cur_in:
                if not prev_in:
                    output.append(_intersect(prev, cur, a, b))
                output.append(cur)
            elif prev_in:
                output.append(_intersect(prev, cur, a, b))
    return np.array(output) if output else np.empty((0, 2))


def _intersect(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection of segment p1->p2 with the infinite line a->b."""
    r = p2 - p1
    s = b - a
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-12:
        return p1
    t = ((a[0] - p1[0]) * s[1] - (a[1] - p1[1]) * s[0]) / denom
    return p1 + t * r


def rotated_bev_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Exact BEV IoU between two yaw-rotated [x,y,z,l,w,h,yaw] boxes."""
    ca, cb = _bev_corners(box_a), _bev_corners(box_b)
    area_a, area_b = _polygon_area(ca), _polygon_area(cb)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter = _polygon_area(_clip_polygon(ca, cb))
    union = area_a + area_b - inter
    return inter / union if union > 1e-12 else 0.0


def average_precision_11(
    scored: list[tuple[float, bool]], n_gt: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """11-point interpolated AP (KITTI standard) from (confidence, is_TP) pairs."""
    if n_gt == 0 or not scored:
        return 0.0, np.array([0.0]), np.array([0.0])
    scored = sorted(scored, key=lambda x: -x[0])
    tp = np.array([1 if is_tp else 0 for _, is_tp in scored])
    fp = 1 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)

    ap = 0.0
    for r in np.linspace(0, 1, 11):
        mask = recall >= r
        ap += float(precision[mask].max()) if mask.any() else 0.0
    return ap / 11.0, recall, precision


def pr_at_operating_point(
    scored: list[tuple[float, bool]], n_gt: int, n_frames: int,
    gate: float = 0.0,
) -> tuple[float, float, float]:
    """Precision, recall, and FP-per-frame at the deployment score gate."""
    at_gate = [(c, tp) for c, tp in scored if c >= gate]
    if not at_gate:
        return 0.0, 0.0, 0.0
    tp = sum(1 for _, is_tp in at_gate if is_tp)
    fp = len(at_gate) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(n_gt, 1)
    fp_rate = fp / max(n_frames, 1)
    return precision, recall, fp_rate


def _gt_box7(g) -> np.ndarray:
    return np.array([*g.center, *g.dims, g.yaw])


def evaluate(scene_id: str, n_frames: int, backend: str | None = None) -> dict:
    """Run the detector over a scene and score per class at every IoU threshold."""
    scene = open_scene(scene_id)
    det_cfg = detector_config_for_scene(scene_id)
    if backend:
        det_cfg.backend = backend
    detector = Detector(det_cfg)
    fov_only = scene_id.startswith("kitti_")
    n = min(n_frames, len(scene))  # type: ignore[arg-type]

    scored: dict[tuple[str, float], list[tuple[float, bool]]] = {
        (c, thr): [] for c in CLASS_NAMES for thr in IOU_THRESHOLDS
    }
    n_gt: dict[str, int] = {c: 0 for c in CLASS_NAMES}

    for i in range(n):
        frame = scene.frame_at(i)  # type: ignore[attr-defined]
        pre = preprocess(frame.points)
        dets = detector.detect(frame, pre["points"])

        gt_boxes = [g for g in frame.gt_boxes
                    if not fov_only or in_camera_fov(g.center[0], g.center[1])]
        if fov_only:
            dets = [d for d in dets if in_camera_fov(d.center[0], d.center[1])]
        for g in gt_boxes:
            n_gt[g.cls] += 1

        for thr in IOU_THRESHOLDS:
            matched: set[int] = set()
            for det in sorted(dets, key=lambda d: -d.confidence):
                best_j, best_iou = None, thr
                dbox = det.to_box7()
                for j, g in enumerate(gt_boxes):
                    if g.cls != det.cls or j in matched:
                        continue
                    iou = rotated_bev_iou(dbox, _gt_box7(g))
                    if iou >= best_iou:
                        best_j, best_iou = j, iou
                if best_j is not None:
                    matched.add(best_j)
                    scored[(det.cls, thr)].append((det.confidence, True))
                else:
                    scored[(det.cls, thr)].append((det.confidence, False))

    per_class: dict[str, dict] = {}
    curves: dict[str, dict] = {}
    for cls in CLASS_NAMES:
        ap = {}
        curves[cls] = {}
        for thr in IOU_THRESHOLDS:
            a, rec, prec = average_precision_11(scored[(cls, thr)], n_gt[cls])
            ap[thr] = a
            curves[cls][thr] = (rec, prec)
        prec, rec, fp_rate = pr_at_operating_point(
            scored[(cls, PR_REPORT_IOU)], n_gt[cls], n,
            gate=det_cfg.score_threshold)
        per_class[cls] = {
            "AP@0.5": round(ap[0.5], 4),
            "AP@0.7": round(ap[0.7], 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "fp_per_frame": round(fp_rate, 4),
            "n_gt": n_gt[cls],
            "n_pred": len(scored[(cls, PR_REPORT_IOU)]),
        }

    return {
        "scene": scene_id,
        "n_frames": n,
        "detector_backend": detector.backend_name,
        "iou": "exact rotated BEV (convex polygon clipping)",
        "ap_interp": "11-point",
        "pr_operating_point": f"IoU>={PR_REPORT_IOU} at detector score gate",
        "ground_truth": "KITTI raw tracklet annotations (velodyne frame, Van=car), camera-FOV crop",
        "per_class": per_class,
        "_curves": curves,
    }


def print_table(result: dict) -> None:
    print()
    print(f"  KITTI detection AP - scene={result['scene']} "
          f"frames={result['n_frames']} backend={result['detector_backend']}")
    print(f"  GT: {result['ground_truth']}")
    print()
    header = (f"  {'Class':<12}{'AP@0.5':>9}{'AP@0.7':>9}"
              f"{'Precision':>11}{'Recall':>9}{'FP/frame':>10}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cls in CLASS_NAMES:
        m = result["per_class"][cls]
        print(f"  {cls:<12}{m['AP@0.5']:>9.3f}{m['AP@0.7']:>9.3f}"
              f"{m['precision']:>11.3f}{m['recall']:>9.3f}{m['fp_per_frame']:>10.3f}")
    print()


def save_pr_curves(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = result["_curves"]
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(4 * len(CLASS_NAMES), 4),
                             squeeze=False)
    colors = {0.5: "#1f77b4", 0.7: "#d62728"}
    for ax, cls in zip(axes[0], CLASS_NAMES, strict=True):
        for thr in IOU_THRESHOLDS:
            rec, prec = curves[cls][thr]
            ap = result["per_class"][cls][f"AP@{thr}"]
            ax.plot(rec, prec, color=colors[thr], lw=1.6,
                    label=f"IoU={thr}  AP={ap:.3f}")
        ax.set_title(f"{cls}  (n_gt={result['per_class'][cls]['n_gt']})")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"NEXUS detector PR curves — {result['scene']} "
                 f"({result['detector_backend']} backend)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="kitti_0005", help="scene id (kitti_* or synth_*)")
    ap.add_argument("--frames", type=int, default=154, help="max frames to score")
    ap.add_argument("--out-dir", default=str(OUTPUT_DIR))
    ap.add_argument("--backend", default=None,
                    help="force a detector backend (cluster|onnx|tensorrt)")
    args = ap.parse_args()

    result = evaluate(args.scene, args.frames, backend=args.backend)
    print_table(result)

    out_dir = Path(args.out_dir)
    save_pr_curves(result, out_dir / "pr_curves.png")
    result.pop("_curves")
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"  PR curves -> {out_dir / 'pr_curves.png'}")
    print(f"  raw results -> {out_dir / 'results.json'}")
    print()


if __name__ == "__main__":
    main()

