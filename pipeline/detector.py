"""3D object detection with an explicit backend chain."""

from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .loader import PointCloudFrame

logger = logging.getLogger("nexus.detector")

MODELS_DIR = Path(os.environ.get("NEXUS_MODELS_DIR",
                                 Path(__file__).resolve().parent.parent / "models"))

CLASS_NAMES = ["car", "pedestrian", "cyclist"]


def find_engine() -> Path | None:
    """Locate a TensorRT engine built for this platform."""
    for name in (f"pointpillars_fp16.{sys.platform}.engine",
                 "pointpillars_fp16.engine"):
        p = MODELS_DIR / name
        if p.is_file():
            return p
    return None


@dataclass
class Detection:
    cls: str
    center: np.ndarray
    dims: np.ndarray
    yaw: float
    confidence: float

    def to_box7(self) -> np.ndarray:
        return np.array([*self.center, *self.dims, self.yaw])


@dataclass
class DetectorConfig:
    score_threshold: float = 0.25
    nms_iou_threshold: float = 0.5
    track_score_floor: float = 0.2
    backend: str = "auto"
    surround: bool = True
    mock_pos_sigma: float = 0.12
    mock_dim_sigma: float = 0.05
    mock_yaw_sigma: float = 0.03
    mock_dropout: float = 0.06
    mock_fp_rate: float = 0.35
    seed: int = 0


def bev_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Axis-aligned BEV IoU approximation between two [x,y,z,l,w,h,yaw] boxes."""
    def aabb(box: np.ndarray) -> tuple[float, float, float, float]:
        c, s = abs(math.cos(box[6])), abs(math.sin(box[6]))
        half_x = (box[3] * c + box[4] * s) / 2
        half_y = (box[3] * s + box[4] * c) / 2
        return box[0] - half_x, box[0] + half_x, box[1] - half_y, box[1] + half_y

    ax0, ax1, ay0, ay1 = aabb(a)
    bx0, bx1, by0, by1 = aabb(b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 1e-9 else 0.0


def nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """Greedy class-wise NMS on BEV IoU."""
    kept: list[Detection] = []
    for cls in {d.cls for d in detections}:
        cand = sorted((d for d in detections if d.cls == cls),
                      key=lambda d: d.confidence, reverse=True)
        while cand:
            best = cand.pop(0)
            kept.append(best)
            cand = [d for d in cand if bev_iou(best.to_box7(), d.to_box7()) < iou_threshold]
    return kept


class MockDetector:
    """Emits noisy detections derived from synthetic-scene ground truth."""

    name = "mock"

    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.seed)

    def detect(self, frame: PointCloudFrame, processed_points: np.ndarray) -> list[Detection]:
        rng = self._rng
        cfg = self.cfg
        dets: list[Detection] = []

        for gt in frame.gt_boxes:
            if rng.random() < cfg.mock_dropout:
                continue
            dist = float(np.linalg.norm(gt.center[:2]))
            base_conf = max(0.3, 0.97 - dist * 0.006)
            dets.append(Detection(
                cls=gt.cls,
                center=gt.center + rng.normal(0, cfg.mock_pos_sigma, 3),
                dims=gt.dims * (1 + rng.normal(0, cfg.mock_dim_sigma, 3)),
                yaw=gt.yaw + rng.normal(0, cfg.mock_yaw_sigma),
                confidence=float(np.clip(base_conf + rng.normal(0, 0.05), 0.05, 0.99)),
            ))

        n_fp = rng.poisson(cfg.mock_fp_rate)
        for _ in range(n_fp):
            cls = rng.choice(CLASS_NAMES)
            dims = {"car": [4.2, 1.8, 1.6], "pedestrian": [0.6, 0.6, 1.7],
                    "cyclist": [1.8, 0.7, 1.7]}[cls]
            dets.append(Detection(
                cls=cls,
                center=np.array([rng.uniform(-50, 50), rng.uniform(-15, 15), dims[2] / 2]),
                dims=np.array(dims),
                yaw=rng.uniform(0, 2 * math.pi),
                confidence=float(rng.uniform(0.05, 0.35)),
            ))
        return dets


class ClusterDetector:
    """Classical geometric detection: BEV connected-component clustering."""

    name = "cluster"

    CELL = 0.2
    X_RANGE = (-50.0, 60.0)
    Y_RANGE = (-25.0, 25.0)
    MIN_POINTS = 16
    MAX_Z = 2.5

    PRIORS = {
        "pedestrian": (0.2, 1.0, 0.9, 1.2, 2.1),
        "cyclist": (1.3, 2.4, 1.1, 1.2, 2.1),
        "car": (2.6, 5.8, 2.4, 0.9, 2.2),
    }

    REF_POINTS = {"car": 90.0, "cyclist": 70.0, "pedestrian": 80.0}
    CONF_CAP = {"car": 0.95, "cyclist": 0.78, "pedestrian": 0.6}

    def __init__(self, cfg: DetectorConfig,
                 x_range: tuple[float, float] | None = None,
                 y_range: tuple[float, float] | None = None):
        self.cfg = cfg
        self.x_range = x_range or self.X_RANGE
        self.y_range = y_range or self.Y_RANGE

    def detect(self, frame: PointCloudFrame, processed_points: np.ndarray) -> list[Detection]:
        from scipy import ndimage

        pts = processed_points
        if pts.shape[0] == 0:
            return []
        m = (
            (pts[:, 0] >= self.x_range[0]) & (pts[:, 0] < self.x_range[1])
            & (pts[:, 1] >= self.y_range[0]) & (pts[:, 1] < self.y_range[1])
            & (pts[:, 2] < self.MAX_Z)
        )
        pts = pts[m]
        if pts.shape[0] < self.MIN_POINTS:
            return []

        nx = int((self.x_range[1] - self.x_range[0]) / self.CELL)
        ny = int((self.y_range[1] - self.y_range[0]) / self.CELL)
        ix = ((pts[:, 0] - self.x_range[0]) / self.CELL).astype(np.int32)
        iy = ((pts[:, 1] - self.y_range[0]) / self.CELL).astype(np.int32)

        grid = np.zeros((nx, ny), dtype=bool)
        grid[ix, iy] = True
        labels, n_labels = ndimage.label(grid)
        if n_labels == 0:
            return []
        point_labels = labels[ix, iy]

        max_cells = int(6.5 / self.CELL)
        slices = ndimage.find_objects(labels)
        plausible = np.zeros(n_labels + 1, dtype=bool)
        for li, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            dx, dy = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if dx <= max_cells and dy <= max_cells:
                plausible[li] = True
        keep = plausible[point_labels]
        pts, point_labels = pts[keep], point_labels[keep]

        dets: list[Detection] = []
        order = np.argsort(point_labels)
        sorted_labels = point_labels[order]
        boundaries = np.searchsorted(sorted_labels, np.arange(1, n_labels + 1))
        boundaries = np.append(boundaries, len(sorted_labels))
        for li in range(n_labels):
            idx = order[boundaries[li]:boundaries[li + 1]]
            if idx.size < self.MIN_POINTS:
                continue
            cpts = pts[idx]
            det = self._classify(cpts)
            if det is not None:
                dets.append(det)
        return dets

    NOMINAL_LW = {"car": (3.9, 1.6)}
    _COARSE = np.deg2rad(np.arange(0.0, 90.0, 6.0))
    _FINE = np.deg2rad(np.arange(-5.0, 6.0, 1.0))
    _FIT_MAX_POINTS = 256

    @staticmethod
    def _closeness(xy: np.ndarray, angles: np.ndarray):
        c, s = np.cos(angles), np.sin(angles)
        p1 = xy @ np.stack([c, s])
        p2 = xy @ np.stack([-s, c])
        d1 = np.minimum(p1 - p1.min(axis=0), p1.max(axis=0) - p1)
        d2 = np.minimum(p2 - p2.min(axis=0), p2.max(axis=0) - p2)
        return (1.0 / np.maximum(np.minimum(d1, d2), 0.01)).sum(axis=0)

    @classmethod
    def _fit_rectangle(cls, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """L-shape rectangle fit by the closeness criterion (Zhang et al. 2017)."""
        sample = xy if len(xy) <= cls._FIT_MAX_POINTS else xy[
            np.linspace(0, len(xy) - 1, cls._FIT_MAX_POINTS).astype(np.int64)]
        coarse = cls._COARSE[int(np.argmax(cls._closeness(sample, cls._COARSE)))]
        fine = coarse + cls._FINE
        th = float(fine[int(np.argmax(cls._closeness(sample, fine)))])
        a1 = np.array([math.cos(th), math.sin(th)])
        a2 = np.array([-a1[1], a1[0]])
        q1, q2 = xy @ a1, xy @ a2
        return np.array([q1.min(), q1.max(), *a1]), np.array([q2.min(), q2.max(), *a2])

    @staticmethod
    def _extend_away(lo: float, hi: float, target: float) -> tuple[float, float]:
        if hi - lo >= target:
            return lo, hi
        if abs(lo) <= abs(hi):
            return lo, lo + target
        return hi - target, hi

    def _classify(self, cpts: np.ndarray) -> Detection | None:
        z0, z1 = float(cpts[:, 2].min()), float(cpts[:, 2].max())
        h = z1 - z0
        if not any(p[3] <= h <= p[4] for p in self.PRIORS.values()):
            return None
        xy = cpts[:, :2].astype(np.float64)
        ax1, ax2 = self._fit_rectangle(xy)
        if ax1[1] - ax1[0] < ax2[1] - ax2[0]:
            ax1, ax2 = ax2, ax1
        l = float(ax1[1] - ax1[0])
        w = float(ax2[1] - ax2[0])
        yaw = float(math.atan2(ax1[3], ax1[2]))

        n_pts = cpts.shape[0]
        for cls, (l_min, l_max, w_max, h_min, h_max) in self.PRIORS.items():
            if l_min <= l <= l_max and w <= w_max and h_min <= h <= h_max:
                quality = min(1.0, n_pts / self.REF_POINTS[cls])
                conf = min(self.CONF_CAP[cls], 0.05 + 0.85 * quality)
                lo1, hi1, lo2, hi2 = ax1[0], ax1[1], ax2[0], ax2[1]
                if cls in self.NOMINAL_LW:
                    nl, nw = self.NOMINAL_LW[cls]
                    lo1, hi1 = self._extend_away(lo1, hi1, nl)
                    lo2, hi2 = self._extend_away(lo2, hi2, nw)
                    l, w = hi1 - lo1, hi2 - lo2
                m1, m2 = (lo1 + hi1) / 2, (lo2 + hi2) / 2
                cx, cy = m1 * ax1[2:] + m2 * ax2[2:]
                return Detection(
                    cls=cls,
                    center=np.array([cx, cy, z0 + h / 2]),
                    dims=np.array([max(l, 0.4), max(w, 0.4), h]),
                    yaw=yaw,
                    confidence=conf,
                )
        return None


class OnnxDetector:
    """PointPillars via ONNX Runtime."""

    name = "onnx"

    def __init__(self, cfg: DetectorConfig):
        import onnxruntime as ort  # noqa: F811

        self.cfg = cfg
        self._preload_cuda(ort)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in available]
        self.session = ort.InferenceSession(
            str(MODELS_DIR / "pointpillars.onnx"), sess_options=so, providers=providers)

        active = self.session.get_providers()
        self.on_gpu = bool(active) and active[0] == "CUDAExecutionProvider"
        self.device = "cuda" if self.on_gpu else "cpu"
        self.name = f"onnx-{self.device}"
        if self.on_gpu:
            logger.info("onnx detector: CUDAExecutionProvider active (GPU)")
        else:
            logger.warning(
                "onnx detector is running on CPU — CUDAExecutionProvider is not "
                "active (available providers: %s). Inference will be several "
                "times slower than the GPU budget. Install onnxruntime-gpu plus "
                "matching CUDA 12 / cuDNN 9 runtime to use the GPU.", available)

    @staticmethod
    def _preload_cuda(ort) -> None:
        """Make the CUDA/cuDNN DLLs discoverable before the provider loads."""
        if hasattr(os, "add_dll_directory"):
            try:
                import importlib.util
                spec = importlib.util.find_spec("nvidia")
                if spec and spec.submodule_search_locations:
                    nv = Path(spec.submodule_search_locations[0])
                    for bindir in nv.glob("*/bin"):
                        os.add_dll_directory(str(bindir))
                        os.environ["PATH"] = str(bindir) + os.pathsep + os.environ["PATH"]
            except Exception:
                logger.debug("registering nvidia DLL directories failed", exc_info=True)
        try:
            import torch  # noqa: F401 — a CUDA torch build also exposes the DLLs
        except Exception:
            pass
        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            try:
                preload(cuda=True, cudnn=True)
            except Exception:
                logger.debug("ort.preload_dlls failed", exc_info=True)

    def detect(self, frame: PointCloudFrame, processed_points: np.ndarray) -> list[Detection]:
        from .pillars import build_pillars, decode_boxes

        encoded = build_pillars(frame.points)
        wanted = {i.name for i in self.session.get_inputs()}
        inputs = {k: v for k, v in encoded.items() if k in wanted}
        raw = self.session.run(None, inputs)
        return decode_boxes(raw, min(self.cfg.score_threshold,
                                     self.cfg.track_score_floor))


class TensorRTDetector:
    """PointPillars via a compiled TensorRT engine."""

    name = "tensorrt"

    def __init__(self, cfg: DetectorConfig):
        import tensorrt as trt  # noqa: F811

        self.cfg = cfg
        engine_path = find_engine()
        if engine_path is None:
            raise FileNotFoundError("no TensorRT engine in models/")
        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"{engine_path.name} was built for a different "
                               "platform/TensorRT — rebuild with scripts.build_engine")
        self.context = self.engine.create_execution_context()

    def detect(self, frame: PointCloudFrame, processed_points: np.ndarray) -> list[Detection]:
        from .pillars import build_pillars, decode_boxes, run_trt

        inputs = build_pillars(frame.points)
        raw = run_trt(self.context, inputs)
        return decode_boxes(raw, min(self.cfg.score_threshold,
                                     self.cfg.track_score_floor))


def default_backend_for_scene(scene_id: str) -> str:
    """Mock detector for synthetic scenes, auto chain for real sensor data."""
    return "mock" if scene_id.startswith("synth_") else os.environ.get("NEXUS_DETECTOR", "auto")


def detector_config_for_scene(scene_id: str) -> DetectorConfig:
    """Per-dataset detector tuning."""
    backend = default_backend_for_scene(scene_id)
    surround = os.environ.get("NEXUS_SURROUND", "1") != "0"
    if scene_id.startswith("kitti_"):
        return DetectorConfig(backend=backend, score_threshold=0.45,
                              nms_iou_threshold=0.2, surround=surround)
    return DetectorConfig(backend=backend, surround=surround)


def create_detector(cfg: DetectorConfig | None = None):
    """Build the configured backend; auto falls back with a logged reason."""
    cfg = cfg or DetectorConfig()
    order = {
        "auto": ["tensorrt", "onnx", "cluster"],
        "tensorrt": ["tensorrt"],
        "onnx": ["onnx"],
        "cluster": ["cluster"],
        "mock": ["mock"],
    }[cfg.backend]

    for name in order:
        try:
            if name == "tensorrt":
                if find_engine() is None:
                    logger.info("tensorrt backend skipped: no engine in %s "
                                "(run `make build-engine`)", MODELS_DIR)
                    continue
                return TensorRTDetector(cfg)
            if name == "onnx":
                model = MODELS_DIR / "pointpillars.onnx"
                if not model.exists():
                    logger.info("onnx backend skipped: %s not found", model)
                    continue
                return OnnxDetector(cfg)
            if name == "cluster":
                return ClusterDetector(cfg)
            if name == "mock":
                return MockDetector(cfg)
        except Exception:
            logger.warning("detector backend %r failed to initialise, "
                           "trying next in chain", name, exc_info=True)
            continue
    raise RuntimeError(f"no detector backend available for {cfg.backend!r}")


LEARNED_BACKENDS = ("onnx", "tensorrt")
REAR_FILL_X = 0.0
NEAR_REAR_X = -8.0


class Detector:
    """Public facade: backend + NMS + score filtering."""

    def __init__(self, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig()
        self.backend = create_detector(self.cfg)
        self._warned_no_gt = False
        base = self.backend.name.split("-")[0]
        self.rear = None
        if base in LEARNED_BACKENDS:
            rear_lo = ClusterDetector.X_RANGE[0] if self.cfg.surround else NEAR_REAR_X
            self.rear = ClusterDetector(self.cfg, x_range=(rear_lo, 4.0))

    @property
    def backend_name(self) -> str:
        return f"{self.backend.name}+cluster-rear" if self.rear else self.backend.name

    def detect(self, frame: PointCloudFrame, processed_points: np.ndarray) -> list[Detection]:
        if self.backend.name == "mock" and not frame.gt_boxes and not self._warned_no_gt:
            self._warned_no_gt = True
            logger.warning(
                "mock detector received a frame without ground truth "
                "(scene=%s); its detections are GT-derived, so unlabeled data "
                "yields nothing useful — configure backend='cluster' or "
                "'auto' for real sensor input", frame.scene_id)
        dets = self.backend.detect(frame, processed_points)
        if self.rear is not None:
            dets += [d for d in self.rear.detect(frame, processed_points)
                     if d.center[0] < REAR_FILL_X]
        dets = [d for d in dets if d.confidence >= self.cfg.score_threshold * 0.2]
        return nms(dets, self.cfg.nms_iou_threshold)

