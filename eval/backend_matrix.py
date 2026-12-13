"""Three-way detector backend comparison on one KITTI drive."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import date
from pathlib import Path

from eval.benchmark_pipeline import run as run_latency
from eval.tracking_eval import evaluate_scene as run_tracking
from scripts.evaluate_kitti import evaluate as run_detection


def collect(scene: str, frames: int, backend: str) -> dict:
    print(f"\n=== [{backend}] latency ({frames} frames) ===")
    lat = run_latency(scene, frames, backend=backend)
    print(f"    detect p50 {lat['stages_ms']['detect']['p50']}ms · "
          f"end-to-end p50 {lat['end_to_end_ms']['p50']}ms · "
          f"{lat['throughput_fps']} fps")
    print(f"=== [{backend}] detection AP ===")
    det = run_detection(scene, frames, backend=backend)
    det.pop("_curves", None)
    print(f"=== [{backend}] tracking (CLEAR-MOT) ===")
    trk = run_tracking(scene, frames, backend=backend)
    return {
        "resolved_backend": lat["backends"]["detector"],
        "latency_ms": {
            "detect_p50": lat["stages_ms"]["detect"]["p50"],
            "detect_p95": lat["stages_ms"]["detect"]["p95"],
            "end_to_end_p50": lat["end_to_end_ms"]["p50"],
            "throughput_fps": lat["throughput_fps"],
        },
        "detection": det["per_class"],
        "tracking": {k: trk[k] for k in ("MOTA", "MOTP_m", "ID_switches", "FP", "FN")},
    }


def print_table(result: dict) -> None:
    cols = (f"{'backend':<12}{'detect p50':>11}{'e2e p50':>9}{'fps':>7}"
            f"{'car AP@.5':>11}{'ped AP@.5':>11}{'cyc AP@.5':>11}"
            f"{'MOTA':>8}{'MOTP':>7}")
    print()
    print(f"  Backend matrix — scene={result['scene']} frames={result['n_frames']}")
    print()
    print("  " + cols)
    print("  " + "-" * len(cols))
    for b, m in result["backends"].items():
        lat, det, trk = m["latency_ms"], m["detection"], m["tracking"]
        print(f"  {b:<12}{lat['detect_p50']:>9.1f}ms{lat['end_to_end_p50']:>7.1f}ms"
              f"{lat['throughput_fps']:>7.1f}"
              f"{det['car']['AP@0.5']:>11.3f}{det['pedestrian']['AP@0.5']:>11.3f}"
              f"{det['cyclist']['AP@0.5']:>11.3f}"
              f"{trk['MOTA']:>8.2f}{trk['MOTP_m']:>6.2f}m")
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="kitti_0009")
    ap.add_argument("--frames", type=int, default=447)
    ap.add_argument("--backends", default="cluster,onnx,tensorrt",
                    help="comma-separated: cluster|onnx|tensorrt")
    ap.add_argument("--out", default="benchmarks/backend_matrix_v1.json")
    args = ap.parse_args()

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    result = {
        "date": date.today().isoformat(),
        "scene": args.scene,
        "n_frames": args.frames,
        "machine": {"platform": platform.platform(),
                    "processor": platform.processor(),
                    "python": platform.python_version()},
        "ground_truth": "KITTI raw tracklet annotations, camera-FOV crop",
        "note": ("all three backends share preprocessing, tracking, risk and "
                 "serialization; only the detection stage differs. Learned "
                 "backends run with the 360 cluster rear-fill enabled, "
                 "exactly as served."),
        "backends": {b: collect(args.scene, args.frames, b) for b in backends},
    }

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print_table(result)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()

