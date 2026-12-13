"""PointPillars host contract: pillar encoding, anchor decode, rotated NMS."""

import time

import numpy as np

from pipeline.detector import CLASS_NAMES
from pipeline.pillars import (
    MAX_PILLARS,
    MAX_POINTS_PER_PILLAR,
    N_PILLAR_CHANNELS,
    PC_RANGE,
    VOXEL_SIZE,
    HeadConfig,
    _cfg_key,
    _generate_anchors,
    _rotated_iou,
    _rotated_nms,
    build_pillars,
    decode_boxes,
)


def reference_build_pillars(points: np.ndarray) -> dict[str, np.ndarray]:
    """Per-point loop oracle for the 10-channel OpenPCDet pillar layout."""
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
    uniq, inverse = np.unique(keys, return_inverse=True)
    n_pillars = min(len(uniq), MAX_PILLARS)

    features = np.zeros((1, n_pillars, MAX_POINTS_PER_PILLAR, N_PILLAR_CHANNELS),
                        dtype=np.float32)
    coords = np.zeros((n_pillars, 4), dtype=np.int32)
    counts = np.zeros(n_pillars, dtype=np.int32)
    pz = z0 + VOXEL_SIZE[2] / 2

    order = np.argsort(inverse, kind="stable")
    for idx in order:
        pid = inverse[idx]
        if pid >= n_pillars or counts[pid] >= MAX_POINTS_PER_PILLAR:
            continue
        features[0, pid, counts[pid], :4] = pts[idx]
        counts[pid] += 1

    for pid in range(n_pillars):
        n = counts[pid]
        if n == 0:
            continue
        block = features[0, pid, :n, :3]
        centroid = block.mean(axis=0)
        features[0, pid, :n, 4:7] = block - centroid
        key = uniq[pid]
        px = (key // 100000) * VOXEL_SIZE[0] + x0 + VOXEL_SIZE[0] / 2
        py = (key % 100000) * VOXEL_SIZE[1] + y0 + VOXEL_SIZE[1] / 2
        features[0, pid, :n, 7] = features[0, pid, :n, 0] - px
        features[0, pid, :n, 8] = features[0, pid, :n, 1] - py
        features[0, pid, :n, 9] = features[0, pid, :n, 2] - pz
        coords[pid] = [0, 0, key % 100000, key // 100000]

    return {"pillar_features": features, "coords": coords,
            "voxel_num_points": counts[None, :].astype(np.int32),
            "n_pillars": np.array([n_pillars], dtype=np.int32)}


def _cloud(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(-5, 75, n),
        rng.uniform(-45, 45, n),
        rng.uniform(-4, 2, n),
        rng.uniform(0, 1, n),
    ]).astype(np.float32)


def test_vectorised_matches_reference():
    pts = _cloud(20000)
    got = build_pillars(pts)
    want = reference_build_pillars(pts)
    assert got["n_pillars"][0] == want["n_pillars"][0]
    np.testing.assert_array_equal(got["coords"], want["coords"])
    np.testing.assert_array_equal(got["voxel_num_points"], want["voxel_num_points"])
    np.testing.assert_allclose(got["pillar_features"], want["pillar_features"],
                               rtol=1e-5, atol=1e-5)


def test_feature_tensor_shape_and_channels():
    got = build_pillars(_cloud(5000))
    feat = got["pillar_features"]
    assert feat.shape[0] == 1 and feat.shape[2] == MAX_POINTS_PER_PILLAR
    assert feat.shape[3] == N_PILLAR_CHANNELS == 10
    assert np.any(feat[..., 9] != 0)


def test_dense_pillars_respect_point_cap():
    rng = np.random.default_rng(1)
    pts = np.column_stack([
        rng.uniform(10.0, 10.32, 5000),
        rng.uniform(0.0, 0.32, 5000),
        rng.uniform(-1, 0, 5000),
        rng.uniform(0, 1, 5000),
    ]).astype(np.float32)
    got = build_pillars(pts)
    want = reference_build_pillars(pts)
    np.testing.assert_allclose(got["pillar_features"], want["pillar_features"],
                               rtol=1e-5, atol=1e-5)


def test_empty_cloud():
    out = build_pillars(np.empty((0, 4), dtype=np.float32))
    assert out["n_pillars"][0] == 0
    assert out["pillar_features"].shape[1] == 0


def test_encoding_is_real_time_capable():
    pts = _cloud(120000, seed=2)
    build_pillars(pts)
    t0 = time.perf_counter()
    build_pillars(pts)
    ms = (time.perf_counter() - t0) * 1000
    assert ms < 100, f"build_pillars took {ms:.1f}ms on 120k points"


def test_rotated_iou_identical_boxes():
    box = np.array([1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.3])
    assert _rotated_iou(box, box) > 0.999


def test_rotated_iou_disjoint_boxes():
    a = np.array([0.0, 0.0, 0, 2.0, 2.0, 1, 0.0])
    b = np.array([10.0, 0.0, 0, 2.0, 2.0, 1, 0.0])
    assert _rotated_iou(a, b) == 0.0


def test_rotated_iou_axis_aligned_half_overlap():
    a = np.array([0.0, 0.0, 0, 2.0, 2.0, 1, 0.0])
    b = np.array([1.0, 0.0, 0, 2.0, 2.0, 1, 0.0])
    assert abs(_rotated_iou(a, b) - 1.0 / 3.0) < 1e-6


def test_rotated_nms_dedupes_overlap():
    boxes = np.array([
        [0.0, 0.0, 0, 4.0, 2.0, 1.5, 0.0],
        [0.1, 0.05, 0, 4.0, 2.0, 1.5, 0.0],
        [20.0, 0.0, 0, 4.0, 2.0, 1.5, 0.0],
    ])
    scores = np.array([0.9, 0.8, 0.7])
    kept = _rotated_nms(boxes, scores, iou_threshold=0.5)
    assert sorted(kept) == [0, 2]


def _zero_head_maps(cfg: HeadConfig):
    """Build (cls, box, dir) maps full of background, shaped like the graph."""
    anchors = _generate_anchors(_cfg_key(cfg))
    n = anchors.shape[0]
    apl = cfg.anchors_per_location
    hf_wf = n // apl
    cls = np.full((1, hf_wf, apl * len(cfg.class_names)), -10.0, dtype=np.float32)
    box = np.zeros((1, hf_wf, apl * 7), dtype=np.float32)
    dirp = np.zeros((1, hf_wf, apl * cfg.num_dir_bins), dtype=np.float32)
    return anchors, cls, box, dirp


def test_decode_recovers_anchor_box():
    cfg = HeadConfig()
    anchors, cls, box, dirp = _zero_head_maps(cfg)
    n_cls = len(cfg.class_names)

    flat_loc = 5000
    a_in_loc = 0
    anchor_idx = flat_loc * cfg.anchors_per_location + a_in_loc
    cls.reshape(-1, n_cls)[anchor_idx, 0] = 10.0

    dets = decode_boxes([cls, box, dirp], score_threshold=0.3)
    assert len(dets) == 1
    d = dets[0]
    assert d.cls == "car"
    expected = anchors[anchor_idx]
    np.testing.assert_allclose(d.center, expected[0:3], atol=1e-4)
    np.testing.assert_allclose(d.dims, expected[3:6], atol=1e-4)


def test_decode_thresholds_low_scores():
    cfg = HeadConfig()
    _, cls, box, dirp = _zero_head_maps(cfg)
    assert decode_boxes([cls, box, dirp], score_threshold=0.3) == []


def test_decode_class_order_matches_class_names():
    assert HeadConfig().class_names == list(CLASS_NAMES)


class _FakeSession:
    """Mimics onnxruntime.InferenceSession enough for OnnxDetector.detect."""

    def __init__(self, cls, box, dirp):
        self._out = [cls, box, dirp]

    class _In:
        def __init__(self, name):
            self.name = name

    def get_inputs(self):
        return [self._In("pillar_features"), self._In("coords")]

    def run(self, _outputs, inputs):
        assert set(inputs) == {"pillar_features", "coords"}
        assert inputs["pillar_features"].shape[-1] == N_PILLAR_CHANNELS
        return self._out


def test_onnx_detector_encode_decode_roundtrip(monkeypatch):
    from pipeline import detector as det_mod

    cfg = HeadConfig()
    anchors, cls, box, dirp = _zero_head_maps(cfg)
    n_cls = len(cfg.class_names)
    anchor_idx = 5000 * cfg.anchors_per_location
    cls.reshape(-1, n_cls)[anchor_idx, 0] = 10.0

    d = det_mod.DetectorConfig(backend="onnx", score_threshold=0.3)
    onnx_det = det_mod.OnnxDetector.__new__(det_mod.OnnxDetector)
    onnx_det.cfg = d
    onnx_det.session = _FakeSession(cls, box, dirp)

    frame = type("F", (), {"points": _cloud(2000), "scene_id": "kitti_x", "gt_boxes": []})()
    dets = onnx_det.detect(frame, processed_points=np.empty((0, 4), dtype=np.float32))
    assert len(dets) == 1 and dets[0].cls == "car"

