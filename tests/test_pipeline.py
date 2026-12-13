"""Pipeline orchestration behaviour: scene wrap-around and frame dt handling."""

import numpy as np

from pipeline.detector import DetectorConfig
from pipeline.loader import GroundTruthBox, PointCloudFrame
from pipeline.pipeline import PerceptionPipeline, PipelineConfig


def make_frame(seq: int, scene_frame: int, x: float) -> PointCloudFrame:
    rng = np.random.default_rng(seq)
    pts = rng.uniform(-1.0, 1.0, (200, 4)).astype(np.float32)
    gt = [GroundTruthBox(cls="car", center=np.array([x, 0.0, 0.8]),
                         dims=np.array([4.2, 1.8, 1.6]), yaw=0.0)]
    return PointCloudFrame(timestamp=seq * 0.1, points=pts, seq=seq,
                           scene_id="synth_test", gt_boxes=gt,
                           scene_frame=scene_frame)


def make_pipeline() -> PerceptionPipeline:
    cfg = PipelineConfig()
    cfg.detector = DetectorConfig(backend="mock", mock_dropout=0.0,
                                  mock_fp_rate=0.0)
    return PerceptionPipeline(cfg)


def test_scene_wrap_resets_tracker():
    """A looping drive resets the tracker at the seam."""
    pipe = make_pipeline()
    for i in range(6):
        pipe.process_frame(make_frame(seq=i, scene_frame=i, x=20.0 + i))
    ids_before = {t.id for t in pipe.tracker.tracks}
    assert ids_before

    pipe.process_frame(make_frame(seq=6, scene_frame=0, x=20.0))
    ids_after = {t.id for t in pipe.tracker.tracks}
    assert ids_before.isdisjoint(ids_after)


def test_monotonic_scene_frames_keep_tracks():
    """A continuous scene (synthetic, or a drive mid-loop) never resets."""
    pipe = make_pipeline()
    for i in range(6):
        pipe.process_frame(make_frame(seq=i, scene_frame=i, x=20.0 + i))
    ids_before = {t.id for t in pipe.tracker.tracks}
    pipe.process_frame(make_frame(seq=6, scene_frame=6, x=26.0))
    ids_after = {t.id for t in pipe.tracker.tracks}
    assert ids_before & ids_after

