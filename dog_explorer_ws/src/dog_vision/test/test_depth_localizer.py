import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import numpy as np
import pytest
from sensor_msgs.msg import CameraInfo
from dog_vision.depth_localizer import DepthLocalizer
from dog_vision.target_filter import DetectionBox


def test_depth_extraction():
    localizer = DepthLocalizer(box_half_depth=0.35, depth_roi_ratio=0.50, min_valid_depth=0.2, max_valid_depth=6.0)
    depth_img = np.full((100, 100), 2.5, dtype=np.float32)
    # inject outliers at edge
    depth_img[0:10, :] = np.nan
    depth_img[90:100, :] = 10.0

    box = DetectionBox(20, 20, 80, 80, 0.90, "orange_box")
    surf_depth, count = localizer.extract_surface_depth(depth_img, box)
    assert surf_depth is not None
    assert abs(surf_depth - 2.5) < 1e-4
    assert count > 50


def test_back_projection_geometry():
    localizer = DepthLocalizer(box_half_depth=0.35)
    cam_info = CameraInfo()
    cam_info.k = [400.0, 0.0, 320.0, 0.0, 400.0, 240.0, 0.0, 0.0, 1.0]

    # Center box at (320, 240), surface depth 2.0m
    box = DetectionBox(270, 190, 370, 290, 0.90, "orange_box")
    x, y, z = localizer.project_to_camera_optical_frame(box, 2.0, cam_info)

    # Box center should align with optical center: x ~ 0, y ~ 0
    assert abs(x) < 1e-3
    assert abs(y) < 1e-3
    # Z center should be surface depth (2.0) + box_half_depth (0.35) = 2.35m
    assert abs(z - 2.35) < 1e-3
