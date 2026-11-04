import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import pytest
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from dog_vision.target_tracker import TargetTracker


def make_pose(x, y, z=0.225):
    p = PoseStamped()
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    p.pose.position.z = float(z)
    return p


def test_tracker_confirmation():
    tracker = TargetTracker(confirmation_frames=3, tracking_window_sec=2.0)
    p1 = make_pose(10.51, 1.81)
    p2 = make_pose(10.49, 1.79)
    p3 = make_pose(10.50, 1.80)

    assert not tracker.update(p1, 1.5, 200, 0.8)
    assert not tracker.update(p2, 1.5, 200, 0.8)
    # 3rd hit confirms
    assert tracker.update(p3, 1.5, 200, 0.8)
    assert tracker.is_confirmed

    ex, ey, err = tracker.get_ground_truth_error()
    assert err < 0.05  # Within 5cm of ground truth


def test_safe_approach_pose_generation():
    tracker = TargetTracker(box_half_size=0.35, approach_standoff=0.70)
    tracker.is_confirmed = True
    tracker.confirmed_pose = (10.50, 1.80, 0.225)

    grid = OccupancyGrid()
    grid.info.resolution = 0.05
    grid.info.width = 300
    grid.info.height = 100
    grid.info.origin.position.x = 0.0
    grid.info.origin.position.y = 0.0
    grid.data = [0] * (300 * 100)  # Free

    robot_pose = (9.0, 1.80, 0.0)  # Robot approaching from left
    approach = tracker.compute_safe_approach_pose(robot_pose, grid)
    assert approach is not None
    ax, ay, ayaw = approach

    dist_to_box = math.hypot(ax - 10.50, ay - 1.80)
    assert abs(dist_to_box - 1.05) < 0.10
    assert abs(ayaw) < 0.20
