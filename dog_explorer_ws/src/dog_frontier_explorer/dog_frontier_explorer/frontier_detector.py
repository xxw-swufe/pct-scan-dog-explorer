#!/usr/bin/env python3
"""Frontier detector module.

Extracts frontier cells from nav_msgs/msg/OccupancyGrid and groups them
into clusters representing unknown-area boundaries.
"""

from collections import deque
import math
from typing import List, Tuple
from nav_msgs.msg import OccupancyGrid


class FrontierCluster:
    def __init__(self, points: List[Tuple[float, float]], center_x: float, center_y: float):
        self.points = points
        self.center_x = center_x
        self.center_y = center_y
        self.size = len(points)


class FrontierDetector:
    def __init__(self, min_cluster_size: int = 5):
        self.min_cluster_size = min_cluster_size

    def detect_frontiers(self, grid: OccupancyGrid) -> List[FrontierCluster]:
        width = grid.info.width
        height = grid.info.height
        res = grid.info.resolution
        ox = grid.info.origin.position.x
        oy = grid.info.origin.position.y
        data = grid.data

        if width <= 0 or height <= 0 or len(data) != width * height:
            return []

        # Step 1: Identify all candidate frontier cells
        # Cell must be free (0), adjacent to unknown (-1), and not directly adjacent to obstacle (100)
        frontier_mask = bytearray(width * height)
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

        for y in range(1, height - 1):
            row_idx = y * width
            for x in range(1, width - 1):
                idx = row_idx + x
                if data[idx] != 0:
                    continue

                has_unknown = False
                has_obstacle = False
                for dx, dy in offsets:
                    val = data[(y + dy) * width + (x + dx)]
                    if val == -1:
                        has_unknown = True
                    elif val == 100:
                        has_obstacle = True
                        break

                if has_unknown and not has_obstacle:
                    frontier_mask[idx] = 1

        # Step 2: Cluster adjacent frontier cells via 8-connected BFS
        visited = bytearray(width * height)
        clusters: List[FrontierCluster] = []

        for y in range(1, height - 1):
            row_idx = y * width
            for x in range(1, width - 1):
                start_idx = row_idx + x
                if not frontier_mask[start_idx] or visited[start_idx]:
                    continue

                # BFS to collect component
                queue = deque([(x, y)])
                visited[start_idx] = 1
                cluster_cells = []

                while queue:
                    cx, cy = queue.popleft()
                    px = ox + (cx + 0.5) * res
                    py = oy + (cy + 0.5) * res
                    cluster_cells.append((px, py))

                    for dx, dy in offsets:
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < width and 0 <= ny < height:
                            nidx = ny * width + nx
                            if frontier_mask[nidx] and not visited[nidx]:
                                visited[nidx] = 1
                                queue.append((nx, ny))

                if len(cluster_cells) >= self.min_cluster_size:
                    sum_x = sum(p[0] for p in cluster_cells)
                    sum_y = sum(p[1] for p in cluster_cells)
                    centroid_x = sum_x / len(cluster_cells)
                    centroid_y = sum_y / len(cluster_cells)
                    clusters.append(FrontierCluster(cluster_cells, centroid_x, centroid_y))

        return clusters
