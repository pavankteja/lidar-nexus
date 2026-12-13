"""TTC / collision-risk engine and trajectory prediction tests."""

import math

import numpy as np

from pipeline.detector import Detection
from pipeline.risk import (
    EGO_HALF_LENGTH_M,
    EGO_HALF_WIDTH_M,
    SAFETY_MARGIN_M,
    annotate,
    compute_ttc,
    risk_level,
)
from pipeline.tracker import ByteTracker, TrackerConfig

CAR_DIMS = [4.2, 1.8, 1.5]
EGO_FRONT = EGO_HALF_LENGTH_M + SAFETY_MARGIN_M
EGO_SIDE = EGO_HALF_WIDTH_M + SAFETY_MARGIN_M


def _det(center, cls="car", conf=0.9):
    return Detection(cls=cls, center=np.array(center, dtype=float),
                     dims=np.array([4.2, 1.8, 1.5]), yaw=0.0, confidence=conf)


def test_head_on_collision_ttc_is_contact_time():
    ttc = compute_ttc(pos=[20.0, 0.0, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS)
    assert ttc is not None
    assert abs(ttc - (20.0 - 2.1 - EGO_FRONT) / 10.0) < 1e-6


def test_receding_object_has_no_ttc():
    ttc = compute_ttc(pos=[20.0, 0.0, 0.0], vel=[10.0, 0.0], dims=CAR_DIMS)
    assert ttc is None


def test_passing_object_misses():
    ttc = compute_ttc(pos=[20.0, 10.0, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS)
    assert ttc is None


def test_adjacent_lane_pass_is_not_a_threat():
    ttc = compute_ttc(pos=[20.0, 3.5, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS, spread=0.0)
    assert ttc is None


def test_parked_car_beside_a_fixed_path_is_not_a_threat():
    gap = EGO_SIDE + 0.9 + 0.2
    for x in (15.0, 3.0, 0.0, -3.0):
        assert compute_ttc(pos=[x, gap, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS, spread=0.0) is None


def test_possible_swerve_flags_a_tight_pass():
    gap = EGO_SIDE + 0.9 + 0.2
    ttc = compute_ttc(pos=[8.0, gap, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS)
    assert ttc is not None and ttc < 1.5


def test_wide_pass_stays_clear_despite_swerve():
    ttc = compute_ttc(pos=[15.0, 4.5, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS)
    assert ttc is None


def test_parked_car_in_the_path_is_a_threat():
    ttc = compute_ttc(pos=[20.0, 0.5, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS)
    assert ttc is not None and ttc < 2.0


def test_rotated_box_corner_can_reach_the_path():
    straight = compute_ttc(pos=[15.0, 2.6, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS, spread=0.0)
    angled = compute_ttc(pos=[15.0, 2.6, 0.0], vel=[-10.0, 0.0], dims=CAR_DIMS,
                         yaw=math.radians(40), spread=0.0)
    assert straight is None and angled is not None


def test_cut_in_is_detected():
    ttc = compute_ttc(pos=[12.0, 3.5, 0.0], vel=[-4.0, -1.5], dims=CAR_DIMS)
    assert ttc is not None and ttc < 3.5


def test_overlapping_object_reports_zero_ttc():
    ttc = compute_ttc(pos=[1.0, 0.0, 0.0], vel=[-2.0, 0.0], dims=CAR_DIMS)
    assert ttc == 0.0
    assert risk_level(ttc) == "critical"


def test_stationary_object_has_no_ttc():
    ttc = compute_ttc(pos=[5.0, 0.0, 0.0], vel=[0.0, 0.0], dims=CAR_DIMS)
    assert ttc is None


def test_risk_bands():
    assert risk_level(None) == "none"
    assert risk_level(1.0) == "critical"
    assert risk_level(3.0) == "warning"
    assert risk_level(8.0) == "low"


def test_annotate_uses_ego_relative_velocity_for_ttc():
    """A ground-stationary object the moving ego is closing on must still warn."""
    obj = {"pos": [15.0, 0.0, 0.0], "vel": [0.0, 0.0], "dim": CAR_DIMS}
    assert annotate(dict(obj))["ttc"] is None
    out = annotate(dict(obj), rel_vel=(-10.0, 0.0))
    assert out["ttc"] is not None and out["risk"] == "critical"


def test_trajectory_prediction_follows_velocity():
    cfg = TrackerConfig(min_hits_to_activate=1)
    tracker = ByteTracker(cfg)
    for i in range(10):
        tracker.update([_det([float(i), 0.0, 0.8])])
    track = tracker.tracks[0]
    pred = track.predict_trajectory()
    assert len(pred) == int(cfg.predict_horizon_s / cfg.predict_dt_s)
    assert pred[-1][0] > track.kf.x[0] + 1.0
    sigmas = [p[3] for p in pred]
    assert all(b >= a for a, b in zip(sigmas, sigmas[1:], strict=False))


def test_prediction_only_for_movers():
    cfg = TrackerConfig(min_hits_to_activate=1)
    tracker = ByteTracker(cfg)
    for _ in range(8):
        tracker.update([_det([10.0, 2.0, 0.8])])
    d = tracker.tracks[0].to_dict()
    assert d["pred"] == []
    assert d["trajectory"] == {"positions": [], "sigmas": []}


def test_forecast_shape_and_monotonic_uncertainty():
    cfg = TrackerConfig(min_hits_to_activate=1)
    tracker = ByteTracker(cfg)
    for i in range(10):
        tracker.update([_det([float(i), 0.0, 0.8])])
    traj = tracker.tracks[0].forecast()
    assert len(traj["positions"]) == cfg.traj_steps == 15
    assert len(traj["sigmas"]) == 15
    assert all(len(p) == 3 for p in traj["positions"])
    assert traj["positions"][-1][0] > traj["positions"][0][0]
    sig = traj["sigmas"]
    assert all(b >= a for a, b in zip(sig, sig[1:], strict=False))


def test_trajectory_in_serialized_dict_for_mover():
    cfg = TrackerConfig(min_hits_to_activate=1)
    tracker = ByteTracker(cfg)
    for i in range(6):
        tracker.update([_det([float(i) * 1.2, 0.0, 0.8])])
    d = tracker.tracks[0].to_dict()
    assert len(d["trajectory"]["positions"]) == cfg.traj_steps
    assert len(d["trajectory"]["sigmas"]) == cfg.traj_steps

