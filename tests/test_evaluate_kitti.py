"""Rotated BEV IoU and 11-point AP used by the KITTI evaluator."""

import math

import numpy as np

from pipeline.detector import bev_iou as aabb_bev_iou
from scripts.evaluate_kitti import (
    average_precision_11,
    pr_at_operating_point,
    rotated_bev_iou,
)


def box(x, y, length, width, yaw):
    return np.array([x, y, 0.0, length, width, 1.5, yaw])


def test_identical_boxes_iou_is_one():
    b = box(3.0, -1.0, 4.2, 1.8, 0.7)
    assert abs(rotated_bev_iou(b, b) - 1.0) < 1e-9


def test_disjoint_boxes_iou_is_zero():
    a = box(0.0, 0.0, 2.0, 2.0, 0.0)
    b = box(10.0, 10.0, 2.0, 2.0, 0.0)
    assert rotated_bev_iou(a, b) == 0.0


def test_half_overlap_axis_aligned():
    a = box(0.0, 0.0, 1.0, 1.0, 0.0)
    b = box(0.5, 0.0, 1.0, 1.0, 0.0)
    assert abs(rotated_bev_iou(a, b) - (0.5 / 1.5)) < 1e-9


def test_square_rotation_invariant():
    a = box(0.0, 0.0, 2.0, 2.0, 0.0)
    b = box(0.0, 0.0, 2.0, 2.0, math.pi / 2)
    assert abs(rotated_bev_iou(a, b) - 1.0) < 1e-9


def test_rotated_is_tighter_than_aabb_approx():
    a = box(0.0, 0.0, 4.0, 1.5, 0.0)
    b = box(0.0, 0.0, 4.0, 1.5, math.pi / 4)
    exact = rotated_bev_iou(a, b)
    approx = aabb_bev_iou(a, b)
    assert 0.0 < exact < approx
    assert exact <= 1.0


def test_ap_perfect_detector_is_one():
    scored = [(0.9, True), (0.8, True), (0.7, True)]
    ap, rec, prec = average_precision_11(scored, n_gt=3)
    assert abs(ap - 1.0) < 1e-9
    assert rec[-1] == 1.0


def test_ap_all_false_positives_is_zero():
    scored = [(0.9, False), (0.8, False)]
    ap, _, _ = average_precision_11(scored, n_gt=5)
    assert ap == 0.0


def test_ap_no_ground_truth_is_zero():
    ap, _, _ = average_precision_11([(0.9, False)], n_gt=0)
    assert ap == 0.0


def test_pr_operating_point():
    scored = [(0.9, True), (0.8, True), (0.7, False)]
    prec, rec, fp_per_frame = pr_at_operating_point(scored, n_gt=4, n_frames=2)
    assert abs(prec - 2 / 3) < 1e-9
    assert abs(rec - 2 / 4) < 1e-9
    assert abs(fp_per_frame - 0.5) < 1e-9

