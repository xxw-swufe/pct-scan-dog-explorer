#!/usr/bin/env python3
"""Frontier selector module.

Selects the optimal, reachable observation pose in known free space
for a given list of frontier clusters using BFS reachability and path distance.
"""

from collections import deque
import math
from typing import Dict, List, Optional, Tuple
from nav_msgs.msg import OccupancyGrid
from dog_frontier_explorer.frontier_detector import FrontierCluster


class ExplorationGoal:
    def __init__(self, x: float, y: float, yaw: float, score: float, cluster: FrontierCluster, path_dist: float):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.score = score
        self.cluster = cluster
        self.path_dist = path_dist

    def to_pose_stamped(self, frame_id: str = 'map'):
        from geometry_msgs.msg import PoseStamped
        ps = PoseStamped()
        ps.header.frame_id = frame_id
        ps.pose.position.x = float(self.x)
        ps.pose.position.y = float(self.y)
        ps.pose.position.z = 0.0
        ps.pose.orientation.z = math.sin(self.yaw * 0.5)
        ps.pose.orientation.w = math.cos(self.yaw * 0.5)
        return ps


class FrontierSelector:
    def __init__(
        self,
        observation_distance: float = 0.45,
        min_obstacle_distance: float = 0.35,
        weight_info_gain: float = 1.0,
        weight_distance: float = 1.2,
        failure_penalty: float = 100.0,
    ):
        self.observation_distance = observation_distance
        self.min_obstacle_distance = min_obstacle_distance
        self.weight_info_gain = weight_info_gain
        self.weight_distance = weight_distance
        self.failure_penalty = failure_penalty

    def compute_reachable_distances(
        self, rx: float, ry: float, grid: OccupancyGrid
    ) -> Dict[Tuple[int, int], float]:
        ox = grid.info.origin.position.x
        oy = grid.info.origin.position.y
        res = grid.info.resolution
        w = grid.info.width
        h = grid.info.height
        data = grid.data

        start_x = int(math.floor((rx - ox) / res))
        start_y = int(math.floor((ry - oy) / res))

        dist_map: Dict[Tuple[int, int], float] = {}
        if not (0 <= start_x < w and 0 <= start_y < h and data[start_y * w + start_x] == 0):
            found = False
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    nx, ny = start_x + dx, start_y + dy
                    if 0 <= nx < w and 0 <= ny < h and data[ny * w + nx] == 0:
                        start_x, start_y = nx, ny
                        found = True
                        break
                if found:
                    break
            if not found:
                return dist_map

        queue = deque([(start_x, start_y, 0.0)])
        dist_map[(start_x, start_y)] = 0.0
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

        while queue:
            cx, cy, d = queue.popleft()
            for dx, dy in offsets:
                nx, ny = cx + dx, cy + dy
                step_cost = res * 1.414 if (dx != 0 and dy != 0) else res
                if 0 <= nx < w and 0 <= ny < h:
                    if data[ny * w + nx] == 0:  # Traversable
                        new_d = d + step_cost
                        if (nx, ny) not in dist_map or new_d < dist_map[(nx, ny)]:
                            dist_map[(nx, ny)] = new_d
                            queue.append((nx, ny, new_d))
        return dist_map

    def select_goal(
        self,
        clusters: List[FrontierCluster],
        robot_pose: Tuple[float, float, float],
        grid: OccupancyGrid,
        failed_goals: List[Tuple[float, float]],
    ) -> Optional[ExplorationGoal]:
        if not clusters or grid is None:
            return None

        rx, ry, _ = robot_pose
        reach_map = self.compute_reachable_distances(rx, ry, grid)
        if not reach_map:
            return None

        ox = grid.info.origin.position.x
        oy = grid.info.origin.position.y
        res = grid.info.resolution
        w = grid.info.width
        h = grid.info.height

        candidates: List[ExplorationGoal] = []

        for cluster in clusters:
            obs_pose = self._find_safe_observation_pose(cluster, robot_pose, grid)
            if obs_pose is None:
                continue

            gx, gy, gyaw = obs_pose
            gcx = int(math.floor((gx - ox) / res))
            gcy = int(math.floor((gy - oy) / res))

            # Must be strictly connected and reachable from robot position
            if (gcx, gcy) not in reach_map:
                continue

            path_dist = reach_map[(gcx, gcy)]
            info_gain = float(cluster.size)

            penalty = 0.0
            for fx, fy in failed_goals:
                if math.hypot(gx - fx, gy - fy) < 0.35:
                    penalty += self.failure_penalty

            if path_dist < 0.25:
                penalty += 15.0

            score = self.weight_info_gain * info_gain - self.weight_distance * path_dist - penalty
            candidates.append(ExplorationGoal(gx, gy, gyaw, score, cluster, path_dist))

        if not candidates:
            return None

        candidates.sort(key=lambda g: g.score, reverse=True)
        return candidates[0]

    def _find_safe_observation_pose(
        self, cluster: FrontierCluster, robot_pose: Tuple[float, float, float], grid: OccupancyGrid
    ) -> Optional[Tuple[float, float, float]]:
        rx, ry, _ = robot_pose
        cx, cy = cluster.center_x, cluster.center_y

        dx = rx - cx
        dy = ry - cy
        dist = math.hypot(dx, dy)

        if dist > 1e-3:
            base_x = cx + (dx / dist) * self.observation_distance
            base_y = cy + (dy / dist) * self.observation_distance
        else:
            base_x = cx
            base_y = cy

        res = grid.info.resolution
        search_radius = 0.40
        steps = int(math.ceil(search_radius / res))

        best_pt = None
        min_dist_to_base = float('inf')

        for ix in range(-steps, steps + 1):
            for iy in range(-steps, steps + 1):
                qx = base_x + ix * res
                qy = base_y + iy * res

                if not self._is_cell_traversable(qx, qy, grid):
                    continue

                clearance = self._obstacle_clearance(qx, qy, grid)
                if clearance < self.min_obstacle_distance:
                    continue

                dist_to_base = (qx - base_x) ** 2 + (qy - base_y) ** 2
                if dist_to_base < min_dist_to_base:
                    min_dist_to_base = dist_to_base
                    best_pt = (qx, qy)

        if best_pt is None:
            return None

        target_yaw = math.atan2(cy - best_pt[1], cx - best_pt[0])
        return (best_pt[0], best_pt[1], target_yaw)

    def _is_cell_traversable(self, x: float, y: float, grid: OccupancyGrid) -> bool:
        ox = grid.info.origin.position.x
        oy = grid.info.origin.position.y
        res = grid.info.resolution
        w = grid.info.width
        h = grid.info.height

        cx = int(math.floor((x - ox) / res))
        cy = int(math.floor((y - oy) / res))

        if 0 <= cx < w and 0 <= cy < h:
            return grid.data[cy * w + cx] == 0
        return False

    def _obstacle_clearance(self, x: float, y: float, grid: OccupancyGrid) -> float:
        ox = grid.info.origin.position.x
        oy = grid.info.origin.position.y
        res = grid.info.resolution
        w = grid.info.width
        h = grid.info.height

        cx = int(math.floor((x - ox) / res))
        cy = int(math.floor((y - oy) / res))

        check_r = int(math.ceil(0.60 / res))
        min_dist_sq = (0.60 * 0.60)

        for dy in range(-check_r, check_r + 1):
            for dx in range(-check_r, check_r + 1):
                nx = cx + dx
                ny = cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    if grid.data[ny * w + nx] >= 50:
                        dist_sq = (dx * res) ** 2 + (dy * res) ** 2
                        if dist_sq < min_dist_sq:
                            min_dist_sq = dist_sq

        return math.sqrt(min_dist_sq)
