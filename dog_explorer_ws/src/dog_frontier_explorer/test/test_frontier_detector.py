import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nav_msgs.msg import OccupancyGrid, MapMetaData
from dog_frontier_explorer.frontier_detector import FrontierDetector


def make_grid(width=10, height=10, data=None):
    grid = OccupancyGrid()
    grid.info.resolution = 0.1
    grid.info.width = width
    grid.info.height = height
    grid.info.origin.position.x = 0.0
    grid.info.origin.position.y = 0.0
    if data is None:
        grid.data = [-1] * (width * height)
    else:
        grid.data = data
    return grid


def test_empty_and_uniform_grids():
    detector = FrontierDetector(min_cluster_size=3)
    # All unknown
    g1 = make_grid(10, 10, [-1] * 100)
    assert len(detector.detect_frontiers(g1)) == 0

    # All free
    g2 = make_grid(10, 10, [0] * 100)
    assert len(detector.detect_frontiers(g2)) == 0


def test_frontier_detection_and_min_size():
    detector = FrontierDetector(min_cluster_size=4)
    # 10x10 grid: rows 0-3 unknown (-1), rows 4-9 free (0)
    data = []
    for y in range(10):
        for x in range(10):
            if y < 4:
                data.append(-1)
            else:
                data.append(0)

    grid = make_grid(10, 10, data)
    clusters = detector.detect_frontiers(grid)

    assert len(clusters) == 1
    cluster = clusters[0]
    # Row 4 free cells adjacent to row 3 unknown cells are detected
    assert cluster.size >= 4
    # Centroid should be around y=0.45 m (row 4)
    assert 0.35 <= cluster.center_y <= 0.55


def test_obstacle_suppression():
    detector = FrontierDetector(min_cluster_size=3)
    # Free cell adjacent to unknown, BUT also adjacent to obstacle (100)
    data = [-1] * 100
    # Place free block at (4,4) to (6,6)
    for y in range(4, 7):
        for x in range(4, 7):
            data[y * 10 + x] = 0

    # Put an obstacle inside the free block right near the edge
    data[5 * 10 + 5] = 100

    grid = make_grid(10, 10, data)
    clusters = detector.detect_frontiers(grid)
    # Frontier cells directly touching the obstacle at (5,5) should be suppressed
    for c in clusters:
        for px, py in c.points:
            # cell (5,5) in meters is (0.55, 0.55)
            assert not (0.50 <= px <= 0.60 and 0.50 <= py <= 0.60)
