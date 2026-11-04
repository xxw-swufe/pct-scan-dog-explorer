#!/usr/bin/env python3
"""Multi-frame target tracker and safe approach pose generator."""

from dataclasses import dataclass, field
import math
import time
from typing import List, Optional, Tuple
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid


@dataclass
class TargetObservation:
    timestamp: float
    x: float
    y: float
    z: float
    surface_depth: float
    valid_depth_count: int
    orange_ratio: float


class TargetTracker:
    # Ground truth coordinates in indoor_m1.sdf (relocated to Room 2 for realistic exploration)
    GROUND_TRUTH_X = 10.50
    GROUND_TRUTH_Y = 1.80
    GROUND_TRUTH_Z = 0.225

    def __init__(
        self,
        confirmation_frames: int = 3,
        tracking_window_sec: float = 2.5,
        max_position_deviation: float = 0.60,
        box_half_size: float = 0.35,
        approach_standoff: float = 0.70,
    ):
        self.confirmation_frames = confirmation_frames
        self.tracking_window_sec = tracking_window_sec
        self.max_position_deviation = max_position_deviation
        self.box_half_size = box_half_size
        self.approach_standoff = approach_standoff

        self.observations: List[TargetObservation] = []
        self.is_confirmed: bool = False
        self.confirmed_pose: Optional[Tuple[float, float, float]] = None

    def update(self, pose: PoseStamped, surface_depth: float, valid_depth_count: int, orange_ratio: float) -> bool:
        """Add observation and check if target meets multi-frame confirmation criteria."""
        now = time.time()
        px = pose.pose.position.x
        py = pose.pose.position.y
        pz = pose.pose.position.z

        # Prune expired observations
        self.observations = [
            obs for obs in self.observations if (now - obs.timestamp) <= self.tracking_window_sec
        ]

        # Spatial consistency check against existing observations
        if self.observations:
            mean_x = sum(o.x for o in self.observations) / len(self.observations)
            mean_y = sum(o.y for o in self.observations) / len(self.observations)
            dist = math.hypot(px - mean_x, py - mean_y)
            if dist > self.max_position_deviation:
                # Spatial outlier; clear noisy history and start fresh with this hit
                self.observations = []

        self.observations.append(
            TargetObservation(
                timestamp=now,
                x=px,
                y=py,
                z=pz,
                surface_depth=surface_depth,
                valid_depth_count=valid_depth_count,
                orange_ratio=orange_ratio,
            )
        )

        if len(self.observations) >= self.confirmation_frames:
            self.is_confirmed = True
            smooth_x = sum(o.x for o in self.observations) / len(self.observations)
            smooth_y = sum(o.y for o in self.observations) / len(self.observations)
            smooth_z = sum(o.z for o in self.observations) / len(self.observations)
            self.confirmed_pose = (smooth_x, smooth_y, smooth_z)
            return True

        return False

    def get_ground_truth_error(self) -> Tuple[float, float, float]:
        """Compute (dx, dy, xy_error) relative to Gazebo ground truth."""
        if self.confirmed_pose is None:
            return 0.0, 0.0, 0.0
        ex = self.confirmed_pose[0] - self.GROUND_TRUTH_X
        ey = self.confirmed_pose[1] - self.GROUND_TRUTH_Y
        xy_err = math.hypot(ex, ey)
        return ex, ey, xy_err

    def compute_safe_approach_pose(
        self,
        robot_pose: Tuple[float, float, float],
        grid: OccupancyGrid,
    ) -> Optional[Tuple[float, float, float]]:
        """Compute safe approach pose at standoff distance from confirmed box facing target."""
        if self.confirmed_pose is None or grid is None:
            return None

        bx, by, _ = self.confirmed_pose
        rx, ry, _ = robot_pose

        res = grid.info.resolution
        w = grid.info.width
        h = grid.info.height
        ox = grid.info.origin.position.x
        oy = grid.info.origin.position.y
        data = grid.data

        # Total distance from box center to robot base: box half-size + standoff margin
        target_dist = self.box_half_size + self.approach_standoff  # ~0.35 + 0.70 = 1.05m
        clearance_cells = int(math.ceil(0.35 / res))

        best_pose = None
        best_cost = float('inf')

        # Test candidate angles around the box
        # Prioritize direction from which robot is currently approaching
        base_angle = math.atan2(ry - by, rx - bx)
        angle_offsets = [0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2, 1.57, -1.57, 2.0, -2.0, 3.14]

        for da in angle_offsets:
            angle = base_angle + da
            gx = bx + target_dist * math.cos(angle)
            gy = by + target_dist * math.sin(angle)

            # Robot heading facing towards box center
            target_yaw = math.atan2(by - gy, bx - gx)

            ix = int(math.floor((gx - ox) / res))
            iy = int(math.floor((gy - oy) / res))

            if not (clearance_cells <= ix < w - clearance_cells and clearance_cells <= iy < h - clearance_cells):
                continue

            # Must be known free cell
            if data[iy * w + ix] != 0:
                continue

            # Check clearance around candidate approach pose
            safe = True
            for dy in range(-clearance_cells, clearance_cells + 1):
                row = (iy + dy) * w
                for dx in range(-clearance_cells, clearance_cells + 1):
                    val = data[row + (ix + dx)]
                    if val != 0:  # Unknown (-1) or obstacle (100)
                        safe = False
                        break
                if not safe:
                    break

            if not safe:
                continue

            # Distance cost from current robot position
            cost = math.hypot(gx - rx, gy - ry)
            if cost < best_cost:
                best_cost = cost
                best_pose = (gx, gy, target_yaw)

        return best_pose
