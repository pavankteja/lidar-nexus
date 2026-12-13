"""Tracker behaviour: Kalman predict/update, ID persistence, ByteTrack recovery."""

import numpy as np

from pipeline.detector import Detection
from pipeline.loader import EgoMotion
from pipeline.tracker import ByteTracker, KalmanBox3D, TrackerConfig


def det(x: float, y: float, conf: float = 0.9, cls: str = "car") -> Detection:
    return Detection(cls=cls, center=np.array([x, y, 0.8]),
                     dims=np.array([4.2, 1.8, 1.6]), yaw=0.0, confidence=conf)


def test_static_world_object_reads_apparent_velocity_without_ego():
    """Without ego data a static object drifting in the sensor frame reads as a mover."""
    cfg = TrackerConfig(min_hits_to_activate=1)
    trk = ByteTracker(cfg)
    for i in range(12):
        trk.update([det(20.0 - i * 1.0, 0.0)])
    assert trk.tracks[0].kf.velocity[0] < -8.0


def test_ego_motion_yields_ground_relative_velocity():
    """With ego motion supplied, the same world-static object reads ~0 m/s."""
    cfg = TrackerConfig(min_hits_to_activate=1)
    trk = ByteTracker(cfg)
    ego = EgoMotion(vx=10.0, vy=0.0, wz=0.0)
    for i in range(12):
        trk.update([det(20.0 - i * 1.0, 0.0)], ego=ego, dt=0.1)
    v = trk.tracks[0].kf.velocity
    assert abs(v[0]) < 1.5 and abs(v[1]) < 1.0


def test_heading_is_rate_limited():
    """A heading flip is rate-limited to yaw_max_step per frame."""
    cfg = TrackerConfig(min_hits_to_activate=1, yaw_max_step=0.1)
    trk = ByteTracker(cfg)
    [t] = trk.update([det(10.0, 0.0)])
    y0 = t.to_dict()["yaw"]
    flipped = Detection(cls="car", center=np.array([10.0, 0.0, 0.8]),
                        dims=np.array([4.2, 1.8, 1.6]), yaw=np.pi / 2, confidence=0.9)
    trk.update([flipped])
    y1 = t.to_dict()["yaw"]
    step = abs(((y1 - y0) + np.pi) % (2 * np.pi) - np.pi)
    assert step <= cfg.yaw_max_step + 1e-6


def test_kalman_learns_velocity():
    kf = KalmanBox3D(det(0, 0), TrackerConfig(), dt=0.1)
    for i in range(1, 12):
        kf.predict()
        kf.update(det(i * 1.0, 0))
    assert abs(kf.velocity[0] - 10.0) < 1.5
    kf.predict()
    assert abs(kf.x[0] - 12.0) < 0.5


def test_kalman_velocity_unbiased_when_frames_drop():
    """Predicting with the *actual* inter-frame gap keeps velocity honest."""
    kf = KalmanBox3D(det(0, 0), TrackerConfig(), dt=0.1)
    for i in range(1, 12):
        kf.predict(dt=0.2)
        kf.update(det(i * 2.0, 0))
    assert abs(kf.velocity[0] - 10.0) < 1.5


def test_tracker_ground_relative_velocity_with_dropped_frames():
    """A static object seen at 5 Hz from a 10 m/s ego still reads ~0 m/s."""
    cfg = TrackerConfig(min_hits_to_activate=1)
    trk = ByteTracker(cfg)
    ego = EgoMotion(vx=10.0, vy=0.0, wz=0.0)
    for i in range(12):
        trk.update([det(30.0 - i * 2.0, 0.0)], ego=ego, dt=0.2)
    v = trk.tracks[0].kf.velocity
    assert abs(v[0]) < 1.5 and abs(v[1]) < 1.0


def test_id_persists_across_frames():
    trk = ByteTracker()
    ids = set()
    for i in range(10):
        tracks = trk.update([det(i * 0.8, 0)])
        ids.update(t.id for t in tracks)
    assert len(ids) == 1


def test_track_requires_min_hits_to_activate():
    trk = ByteTracker(TrackerConfig(min_hits_to_activate=2))
    assert trk.update([det(0, 0)]) == []
    assert len(trk.update([det(0.5, 0)])) == 1


def test_bytetrack_recovers_via_low_confidence():
    """An occluded object keeps its ID through low-confidence detections."""
    cfg = TrackerConfig(min_hits_to_activate=1)
    trk = ByteTracker(cfg)
    [t0] = trk.update([det(0, 0, conf=0.9)])
    [t1] = trk.update([det(0.8, 0, conf=0.9)])
    for i in range(2, 5):
        tracks = trk.update([det(i * 0.8, 0, conf=0.2)])
        assert tracks and tracks[0].id == t0.id
    [t2] = trk.update([det(4.0, 0, conf=0.9)])
    assert t2.id == t0.id


def test_low_confidence_never_spawns_tracks():
    trk = ByteTracker()
    for _ in range(5):
        tracks = trk.update([det(20, 5, conf=0.2)])
        assert tracks == []


def test_lost_track_is_removed_after_max_age():
    cfg = TrackerConfig(min_hits_to_activate=1, max_age_lost=3)
    trk = ByteTracker(cfg)
    trk.update([det(0, 0)])
    for _ in range(6):
        trk.update([])
    assert trk.tracks == []


def test_zero_detection_frames_dont_crash():
    trk = ByteTracker()
    trk.update([det(0, 0)])
    for _ in range(5):
        trk.update([])
    trk.update([det(1, 0)])


def test_classes_never_cross_match():
    cfg = TrackerConfig(min_hits_to_activate=1)
    trk = ByteTracker(cfg)
    [car] = trk.update([det(0, 0, cls="car")])
    tracks = trk.update([det(0.2, 0, cls="pedestrian", conf=0.9)])
    new_ids = {t.id for t in tracks}
    assert car.id not in new_ids or any(t.cls == "car" for t in tracks if t.id == car.id)
    assert all(t.cls == "pedestrian" for t in tracks if t.id != car.id)

