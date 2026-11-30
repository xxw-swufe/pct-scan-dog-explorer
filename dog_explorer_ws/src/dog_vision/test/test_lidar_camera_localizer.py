#!/usr/bin/env python3
"""Unit tests for LidarCameraLocalizer."""

import math
import numpy as np
import pytest

from dog_vision.lidar_camera_localizer import LidarCameraLocalizer
from dog_vision.target_filter import DetectionBox


def test_projection_center():
    localizer = LidarCameraLocalizer(
        fx=790.0, fy=790.0, cx=960.0, cy=540.0,
        delta_x=0.26, delta_y=0.00, delta_z=-0.12, pitch_deg=0.0
    )

    # Point directly in front of camera optical axis:
    # In LiDAR frame: X = 0.26 + 2.0 = 2.26, Y = 0.0, Z = -0.12
    pt = np.array([[2.26, 0.0, -0.12]], dtype=np.float32)
    u, v, z_opt, in_img = localizer.project_points(pt)

    assert in_img[0] is np.True_ or in_img[0] == True
    assert math.isclose(u[0], 960.0, abs_tol=0.1)
    assert math.isclose(v[0], 540.0, abs_tol=0.1)
    assert math.isclose(z_opt[0], 2.0, abs_tol=0.01)


def test_projection_off_center():
    localizer = LidarCameraLocalizer(
        fx=790.0, fy=790.0, cx=960.0, cy=540.0,
        delta_x=0.26, delta_y=0.00, delta_z=-0.12, pitch_deg=0.0
    )

    # Point to the left in LiDAR (Y = +0.50), distance 2.0m ahead of camera
    # Left in LiDAR corresponds to left in image (u < 960)
    pt = np.array([[2.26, 0.50, -0.12]], dtype=np.float32)
    u, v, z_opt, in_img = localizer.project_points(pt)

    assert in_img[0] == True
    # u = 960 + 790 * (-0.5 / 2.0) = 960 - 197.5 = 762.5
    assert math.isclose(u[0], 762.5, abs_tol=0.5)
    assert math.isclose(v[0], 540.0, abs_tol=0.5)


def test_localize_box_success():
    localizer = LidarCameraLocalizer(
        fx=790.0, fy=790.0, cx=960.0, cy=540.0,
        delta_x=0.26, delta_y=0.00, delta_z=-0.12, pitch_deg=0.0,
        box_half_depth=0.225, roi_ratio=0.80
    )

    # Synthesize a cluster of LiDAR points on a box at X=2.26, Y=0.0, Z=-0.12
    np.random.seed(42)
    num_pts = 50
    xs = np.random.uniform(2.20, 2.30, num_pts)
    ys = np.random.uniform(-0.15, 0.15, num_pts)
    zs = np.random.uniform(-0.25, 0.01, num_pts)
    cloud = np.stack([xs, ys, zs], axis=1).astype(np.float32)

    # Box centered at (960, 540), size 200x200
    box = DetectionBox(xmin=860, ymin=440, xmax=1060, ymax=640, confidence=0.85, class_name="orange_box")

    pose, cluster, z_dist, count = localizer.localize_box(box, cloud)

    assert pose is not None
    assert count >= 30
    assert math.isclose(z_dist, 2.0, abs_tol=0.1)

    # Geometric center should be slightly deeper than surface median
    assert pose.pose.position.x > 2.25
    assert math.isclose(pose.pose.position.y, 0.0, abs_tol=0.1)


def test_localize_box_too_few_points():
    localizer = LidarCameraLocalizer(min_points=10)
    cloud = np.array([[2.26, 0.0, -0.12]], dtype=np.float32)  # only 1 point
    box = DetectionBox(xmin=860, ymin=440, xmax=1060, ymax=640, confidence=0.85, class_name="orange_box")

    pose, cluster, z_dist, count = localizer.localize_box(box, cloud)
    assert pose is None
    assert count < 10
