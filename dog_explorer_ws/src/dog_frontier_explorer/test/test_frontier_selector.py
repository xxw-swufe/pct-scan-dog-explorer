import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import pytest
from nav_msgs.msg import OccupancyGrid
from dog_frontier_explorer.frontier_detector import FrontierCluster
from dog_frontier_explorer.frontier_selector import FrontierSelector


def make_grid(width=20, height=20, resolution=0.05):
    grid = OccupancyGrid()
    grid.info.resolution = resolution
    grid.info.width = width
    grid.info.height = height
    grid.info.origin.position.x = 0.0
    grid.info.origin.position.y = 0.0
    # Default all free (0)
    grid.data = [0] * (width * height)
    return grid


def test_select_observation_pose_in_free_space():
    grid = make_grid(width=20, height=20, resolution=0.05)
    # Frontier at x=0.8, y=0.5
    cluster = FrontierCluster(
        points=[(0.8, 0.5), (0.8, 0.55), (0.8, 0.6), (0.8, 0.65), (0.8, 0.7)],
        center_x=0.8,
        center_y=0.6,
    )

    selector = FrontierSelector(
        observation_distance=0.30,
        min_obstacle_distance=0.20,
    )
    robot_pose = (0.2, 0.6, 0.0)

    goal = selector.select_goal([cluster], robot_pose, grid, failed_goals=[])
    assert goal is not None
    # Goal must be set in free space
    # And standoff towards the robot (gx should be between 0.2 and 0.8)
    assert 0.3 <= goal.x < 0.8
    # Yaw should face towards the cluster centroid (facing right, yaw around 0.0)
    assert -0.5 <= goal.yaw <= 0.5
    ps = goal.to_pose_stamped()
    assert ps.header.frame_id == 'map'
    assert ps.pose.position.x == goal.x


def test_failed_goal_penalty():
    grid = make_grid(width=80, height=80, resolution=0.05)
    c1 = FrontierCluster([(2.5, 0.5)] * 5, 2.5, 0.5)
    c2 = FrontierCluster([(0.5, 2.5)] * 5, 0.5, 2.5)

    selector = FrontierSelector(failure_penalty=100.0)
    robot_pose = (0.5, 0.5, 0.0)

    # First without failures
    g1 = selector.select_goal([c1, c2], robot_pose, grid, failed_goals=[])
    assert g1 is not None

    # Now mark g1's approximate location as failed
    failed = [(g1.x, g1.y)]
    g2 = selector.select_goal([c1, c2], robot_pose, grid, failed_goals=failed)
    assert g2 is not None
    # Should choose the alternative cluster
    assert math.hypot(g2.x - g1.x, g2.y - g1.y) > 0.5
