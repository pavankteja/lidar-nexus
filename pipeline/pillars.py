"""PointPillars input encoding and output decoding (OpenPCDet contract)."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .detector import CLASS_NAMES, Detection

VOXEL_SIZE = (0.16, 0.16, 4.0)
PC_RANGE = (0.0, -39.68, -3.0, 69.12, 39.68, 1.0)
MAX_POINTS_PER_PILLAR = 32
MAX_PILLARS = 16000
N_PILLAR_CHANNELS = 10

MODELS_DIR = Path(os.environ.get(
    "NEXUS_MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))

NMS_PRE_TOP_K = 512


def _grid_size() -> tuple[int, int]:
    x0, y0, _, x1, y1, _ = PC_RANGE
    nx = int(round((x1 - x0) / VOXEL_SIZE[0]))
    ny = int(round((y1 - y0) / VOXEL_SIZE[1]))
    return nx, ny


def build_pillars(points: np.ndarray) -> dict[str, np.ndarray]:
    """Scatter raw points into pillars and build the 10-channel feature tensor."""
    x0, y0, z0, x1, y1, z1 = PC_RANGE
    mask = (
        (points[:, 0] >= x0) & (points[:, 0] < x1)
        & (points[:, 1] >= y0) & (points[:, 1] < y1)
        & (points[:, 2] >= z0) & (points[:, 2] < z1)
    )
    pts = points[mask]

    ix = ((pts[:, 0] - x0) / VOXEL_SIZE[0]).astype(np.int32)
    iy = ((pts[:, 1] - y0) / VOXEL_SIZE[1]).astype(np.int32)
    keys = ix.astype(np.int64) * 100000 + iy

    n_pts = keys.shape[0]
    if n_pts:
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        is_new = np.ones(n_pts, dtype=bool)
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=is_new[1:])
        pillar_of_sorted = np.cumsum(is_new) - 1
        uniq = sorted_keys[is_new]
    else:
        order = np.empty(0, dtype=np.intp)
        is_new = np.empty(0, dtype=bool)
        pillar_of_sorted = np.empty(0, dtype=np.int64)
        uniq = np.empty(0, dtype=np.int64)
    n_pillars = min(len(uniq), MAX_PILLARS)

    features = np.zeros((1, n_pillars, MAX_POINTS_PER_PILLAR, N_PILLAR_CHANNELS),
                        dtype=np.float32)
    coords = np.zeros((n_pillars, 4), dtype=np.int32)
    num_points = np.zeros((1, n_pillars), dtype=np.int32)

    if n_pillars == 0:
        return {"pillar_features": features, "coords": coords,
                "voxel_num_points": num_points,
                "n_pillars": np.array([0], dtype=np.int32)}

    pillar_start = np.flatnonzero(is_new)
    rank = np.arange(n_pts) - pillar_start[pillar_of_sorted]
    keep = (pillar_of_sorted < n_pillars) & (rank < MAX_POINTS_PER_PILLAR)

    pid = pillar_of_sorted[keep]
    slot = rank[keep]
    kept = pts[order[keep]]
    features[0, pid, slot, :4] = kept

    counts = np.bincount(pid, minlength=n_pillars)
    sums = np.zeros((n_pillars, 3), dtype=np.float64)
    np.add.at(sums, pid, kept[:, :3])
    centroids = (sums / counts[:, None]).astype(np.float32)
    features[0, pid, slot, 4:7] = kept[:, :3] - centroids[pid]

    pillar_ix = (uniq[:n_pillars] // 100000).astype(np.int32)
    pillar_iy = (uniq[:n_pillars] % 100000).astype(np.int32)
    px = pillar_ix * VOXEL_SIZE[0] + x0 + VOXEL_SIZE[0] / 2
    py = pillar_iy * VOXEL_SIZE[1] + y0 + VOXEL_SIZE[1] / 2
    pz = z0 + VOXEL_SIZE[2] / 2
    features[0, pid, slot, 7] = kept[:, 0] - px[pid].astype(np.float32)
    features[0, pid, slot, 8] = kept[:, 1] - py[pid].astype(np.float32)
    features[0, pid, slot, 9] = kept[:, 2] - np.float32(pz)

    coords[:, 2] = pillar_iy
    coords[:, 3] = pillar_ix
    num_points[0, :] = counts

    return {"pillar_features": features, "coords": coords,
            "voxel_num_points": num_points,
            "n_pillars": np.array([n_pillars], dtype=np.int32)}


@dataclass
class HeadConfig:
    """Dense anchor-head configuration (OpenPCDet KITTI pointpillar.yaml)."""

    class_names: list[str] = field(default_factory=lambda: list(CLASS_NAMES))
    anchor_sizes: list[list[float]] = field(default_factory=lambda: [
        [3.9, 1.6, 1.56],
        [0.8, 0.6, 1.73],
        [1.76, 0.6, 1.73],
    ])
    anchor_bottom_heights: list[float] = field(
        default_factory=lambda: [-1.78, -0.6, -0.6])
    anchor_rotations: list[float] = field(
        default_factory=lambda: [0.0, math.pi / 2])
    feature_map_stride: int = 2
    dir_offset: float = 0.78539
    dir_limit_offset: float = 0.0
    num_dir_bins: int = 2
    nms_iou_threshold: float = 0.01

    @property
    def anchors_per_location(self) -> int:
        return len(self.class_names) * len(self.anchor_rotations)


def _load_head_config() -> HeadConfig:
    sidecar = MODELS_DIR / "pointpillars.json"
    if not sidecar.is_file():
        return HeadConfig()
    data = json.loads(sidecar.read_text())
    head = data.get("head", {})
    cfg = HeadConfig()
    for key, value in head.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


@lru_cache(maxsize=4)
def _generate_anchors(cfg_key: tuple) -> np.ndarray:
    """Build [Hf, Wf, A, 7] anchors flattened to [N, 7] = x,y,z,dx,dy,dz,yaw."""
    cfg = HeadConfig(**dict(cfg_key))
    x0, y0, _, x1, y1, _ = PC_RANGE
    nx, ny = _grid_size()
    wf = nx // cfg.feature_map_stride
    hf = ny // cfg.feature_map_stride

    xs = np.linspace(x0, x1, wf, dtype=np.float32)
    ys = np.linspace(y0, y1, hf, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    anchors = np.zeros((hf, wf, cfg.anchors_per_location, 7), dtype=np.float32)
    a = 0
    for ci in range(len(cfg.class_names)):
        dx, dy, dz = cfg.anchor_sizes[ci]
        zc = cfg.anchor_bottom_heights[ci] + dz / 2
        for rot in cfg.anchor_rotations:
            anchors[:, :, a, 0] = xx
            anchors[:, :, a, 1] = yy
            anchors[:, :, a, 2] = zc
            anchors[:, :, a, 3] = dx
            anchors[:, :, a, 4] = dy
            anchors[:, :, a, 5] = dz
            anchors[:, :, a, 6] = rot
            a += 1
    return anchors.reshape(-1, 7)


def _cfg_key(cfg: HeadConfig) -> tuple:
    return (
        ("class_names", tuple(cfg.class_names)),
        ("anchor_sizes", tuple(tuple(s) for s in cfg.anchor_sizes)),
        ("anchor_bottom_heights", tuple(cfg.anchor_bottom_heights)),
        ("anchor_rotations", tuple(cfg.anchor_rotations)),
        ("feature_map_stride", cfg.feature_map_stride),
        ("dir_offset", cfg.dir_offset),
        ("dir_limit_offset", cfg.dir_limit_offset),
        ("num_dir_bins", cfg.num_dir_bins),
        ("nms_iou_threshold", cfg.nms_iou_threshold),
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _limit_period(val: np.ndarray, offset: float, period: float) -> np.ndarray:
    return val - np.floor(val / period + offset) * period


def _decode_residuals(box_preds: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """OpenPCDet ResidualCoder.decode_torch in numpy."""
    xa, ya, za, dxa, dya, dza, ra = (anchors[:, i] for i in range(7))
    xt, yt, zt, dxt, dyt, dzt, rt = (box_preds[:, i] for i in range(7))
    diagonal = np.sqrt(dxa ** 2 + dya ** 2)
    xg = xt * diagonal + xa
    yg = yt * diagonal + ya
    zg = zt * dza + za
    dxg = np.exp(dxt) * dxa
    dyg = np.exp(dyt) * dya
    dzg = np.exp(dzt) * dza
    rg = rt + ra
    return np.stack([xg, yg, zg, dxg, dyg, dzg, rg], axis=1)


def decode_boxes(raw_outputs: list[np.ndarray], score_threshold: float) -> list[Detection]:
    """Decode raw anchor-head outputs to Detections."""
    cfg = _load_head_config()
    n_cls = len(cfg.class_names)
    cls_preds = np.asarray(raw_outputs[0], dtype=np.float32).reshape(-1, n_cls)
    box_preds = np.asarray(raw_outputs[1], dtype=np.float32).reshape(-1, 7)
    dir_preds = (np.asarray(raw_outputs[2], dtype=np.float32).reshape(-1, cfg.num_dir_bins)
                 if len(raw_outputs) > 2 and raw_outputs[2] is not None else None)

    anchors = _generate_anchors(_cfg_key(cfg))
    if anchors.shape[0] != cls_preds.shape[0]:
        raise ValueError(
            f"anchor/prediction count mismatch: {anchors.shape[0]} anchors vs "
            f"{cls_preds.shape[0]} predictions — head config and exported graph "
            "disagree (check models/pointpillars.json)")

    top_logit = cls_preds.max(axis=1)
    logit_thr = math.log(score_threshold / (1.0 - score_threshold))
    keep = top_logit >= logit_thr
    if not np.any(keep):
        return []
    kept_logits = cls_preds[keep]
    cls_id = kept_logits.argmax(axis=1)
    conf = _sigmoid(kept_logits[np.arange(len(cls_id)), cls_id])
    boxes = _decode_residuals(box_preds[keep], anchors[keep])

    if dir_preds is not None:
        dir_labels = dir_preds[keep].argmax(axis=1)
        period = 2 * math.pi / cfg.num_dir_bins
        dir_rot = _limit_period(boxes[:, 6] - cfg.dir_offset, cfg.dir_limit_offset, period)
        boxes[:, 6] = dir_rot + cfg.dir_offset + period * dir_labels

    if conf.shape[0] > NMS_PRE_TOP_K:
        top = np.argpartition(-conf, NMS_PRE_TOP_K)[:NMS_PRE_TOP_K]
        cls_id, conf, boxes = cls_id[top], conf[top], boxes[top]

    dets: list[Detection] = []
    for ci in range(n_cls):
        m = cls_id == ci
        if not np.any(m):
            continue
        kept = _rotated_nms(boxes[m], conf[m], cfg.nms_iou_threshold)
        for j in kept:
            b = boxes[m][j]
            dets.append(Detection(
                cls=cfg.class_names[ci],
                center=b[0:3].copy(),
                dims=b[3:6].copy(),
                yaw=float(b[6]),
                confidence=float(conf[m][j]),
            ))
    return dets


def _box_corners(box: np.ndarray) -> np.ndarray:
    """Four BEV corners (4, 2) of an oriented box [x, y, _, dx, dy, _, yaw]."""
    x, y, dx, dy, yaw = box[0], box[1], box[3], box[4], box[6]
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = dx / 2, dy / 2
    local = np.array([[hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def _shoelace2(poly: np.ndarray) -> float:
    """Twice the signed polygon area (shoelace)."""
    x, y = poly[:, 0], poly[:, 1]
    return float(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])
                 + x[-1] * y[0] - y[-1] * x[0])


def _poly_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    return 0.5 * abs(_shoelace2(poly))


def _clip(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland–Hodgman: clip convex ``subject`` by convex ``clip`` polygon."""
    if _signed_area(clip) < 0:
        clip = clip[::-1]
    output = subject
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        edge = b - a
        if len(output) == 0:
            break
        inp = output
        verts: list[np.ndarray] = []
        for j in range(len(inp)):
            cur, prv = inp[j], inp[j - 1]
            cur_in = _cross2d(edge, cur - a) >= 0
            prv_in = _cross2d(edge, prv - a) >= 0
            if cur_in:
                if not prv_in:
                    verts.append(_intersect(prv, cur, a, b))
                verts.append(cur)
            elif prv_in:
                verts.append(_intersect(prv, cur, a, b))
        output = np.array(verts) if verts else np.empty((0, 2))
    return output


def _cross2d(u: np.ndarray, v: np.ndarray) -> float:
    """Scalar z-component of the 2D cross product (numpy 2.0 dropped 2-vec cross)."""
    return float(u[0] * v[1] - u[1] * v[0])


def _signed_area(poly: np.ndarray) -> float:
    return 0.5 * _shoelace2(poly)


def _intersect(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d1, d2 = p2 - p1, b - a
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-12:
        return p1
    t = ((a[0] - p1[0]) * d2[1] - (a[1] - p1[1]) * d2[0]) / denom
    return p1 + t * d1


def _rotated_iou(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = _box_corners(a), _box_corners(b)
    inter = _poly_area(_clip(ca, cb))
    if inter <= 0:
        return 0.0
    area_a, area_b = a[3] * a[4], b[3] * b[4]
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _rotated_nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy rotated-BEV NMS."""
    order = np.argsort(scores)[::-1]
    centers = boxes[:, :2]
    radii = 0.5 * np.hypot(boxes[:, 3], boxes[:, 4])
    r_in = 0.5 * np.minimum(boxes[:, 3], boxes[:, 4])
    areas = boxes[:, 3] * boxes[:, 4]
    corners: list[np.ndarray | None] = [None] * len(boxes)

    def corn(k: int) -> np.ndarray:
        c = corners[k]
        if c is None:
            c = _box_corners(boxes[k])
            corners[k] = c
        return c

    kept: list[int] = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in order:
        if suppressed[i]:
            continue
        kept.append(int(i))
        ci = corn(i)
        d = centers - centers[i]
        reach = radii + radii[i]
        within = (d[:, 0] ** 2 + d[:, 1] ** 2) <= reach * reach
        d2 = d[:, 0] ** 2 + d[:, 1] ** 2
        for j in np.flatnonzero(within & ~suppressed):
            if j == i:
                continue
            rr = r_in[i] + r_in[j]
            if iou_threshold <= 0.05 and d2[j] <= rr * rr:
                suppressed[j] = True
                continue
            inter = _poly_area(_clip(corn(j), ci))
            if inter > 0:
                union = areas[i] + areas[j] - inter
                if union > 1e-9 and inter / union > iou_threshold:
                    suppressed[j] = True
    return kept


_TRT_STATE: dict[int, dict] = {}


def _cuda_runtime():
    """cuda-python's runtime module across its package layouts."""
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart
    return cudart


def _ok(res):
    """Unwrap cuda-python's (err, value...) return convention."""
    err, *rest = res if isinstance(res, tuple) else (res,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA runtime error {err}")
    return rest[0] if len(rest) == 1 else (rest or None)


def run_trt(context, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Execute a TensorRT context with numpy I/O via cuda-python."""
    import tensorrt as trt

    cudart = _cuda_runtime()
    engine = context.engine
    state = _TRT_STATE.get(id(context))
    if state is None:
        state = {"stream": _ok(cudart.cudaStreamCreate()), "buf": {}}
        _TRT_STATE[id(context)] = state
    stream = state["stream"]

    def buffer(name: str, nbytes: int) -> int:
        cur = state["buf"].get(name)
        if cur is None or cur[1] < nbytes:
            if cur is not None:
                _ok(cudart.cudaFree(cur[0]))
            state["buf"][name] = (_ok(cudart.cudaMalloc(nbytes)), nbytes)
        return state["buf"][name][0]

    outputs: list[tuple[np.ndarray, int]] = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            arr = np.ascontiguousarray(
                inputs[name], dtype=trt.nptype(engine.get_tensor_dtype(name)))
            context.set_input_shape(name, arr.shape)
            dptr = buffer(name, arr.nbytes)
            _ok(cudart.cudaMemcpyAsync(
                dptr, arr.ctypes.data, arr.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream))
            context.set_tensor_address(name, dptr)
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(context.get_tensor_shape(name))
            host = np.empty(shape, dtype=trt.nptype(engine.get_tensor_dtype(name)))
            dptr = buffer(name, host.nbytes)
            context.set_tensor_address(name, dptr)
            outputs.append((host, dptr))

    if not context.execute_async_v3(stream):
        raise RuntimeError("TensorRT execution failed")
    for host, dptr in outputs:
        _ok(cudart.cudaMemcpyAsync(
            host.ctypes.data, dptr, host.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream))
    _ok(cudart.cudaStreamSynchronize(stream))
    return [host for host, _ in outputs]

