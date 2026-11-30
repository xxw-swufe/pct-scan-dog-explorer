#!/usr/bin/env python3
"""Depth extraction and 3D back-projection localizer module."""

import math
from typing import Optional, Tuple
import numpy as np
import rclpy.duration
from geometry_msgs.msg import PointStamped, PoseStamped
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer
import tf2_geometry_msgs

from dog_vision.target_filter import DetectionBox


class DepthLocalizer:
    def __init__(
        self,
        box_half_depth: float = 0.35,
        depth_roi_ratio: float = 0.50,
        min_valid_depth: float = 0.20,
        max_valid_depth: float = 6.50,
    ):
        self.box_half_depth = box_half_depth
        self.depth_roi_ratio = depth_roi_ratio
        self.min_valid_depth = min_valid_depth
        self.max_valid_depth = max_valid_depth

    def extract_surface_depth(
        self, depth_image: np.ndarray, box: DetectionBox
    ) -> Tuple[Optional[float], int]:
        """Extract robust median surface depth from the central region of the bounding box."""
        h, w = depth_image.shape[:2]
        bw = box.width
        bh = box.height

        # Central ROI to avoid background bleed at box silhouettes
        margin_x = int(bw * (1.0 - self.depth_roi_ratio) / 2.0)
        margin_y = int(bh * (1.0 - self.depth_roi_ratio) / 2.0)

        x1 = max(0, min(box.xmin + margin_x, w - 1))
        x2 = max(x1 + 1, min(box.xmax - margin_x, w))
        y1 = max(0, min(box.ymin + margin_y, h - 1))
        y2 = max(y1 + 1, min(box.ymax - margin_y, h))

        roi = depth_image[y1:y2, x1:x2]
        valid_mask = np.isfinite(roi) & (roi >= self.min_valid_depth) & (roi <= self.max_valid_depth)
        valid_depths = roi[valid_mask]

        valid_count = int(valid_depths.size)
        if valid_count < 10:
            return None, valid_count

        median_depth = float(np.median(valid_depths))
        return median_depth, valid_count

    def project_to_camera_optical_frame(
        self, box: DetectionBox, surface_depth: float, camera_info: CameraInfo
    ) -> Tuple[float, float, float]:
        """Back-project pixel coordinates and depth to 3D point in camera optical frame."""
        fx = camera_info.k[0] if camera_info.k[0] > 0 else 467.74
        fy = camera_info.k[4] if camera_info.k[4] > 0 else 467.74
        cx = camera_info.k[2] if camera_info.k[2] > 0 else 320.0
        cy = camera_info.k[5] if camera_info.k[5] > 0 else 240.0

        u, v = box.center
        z_surf = surface_depth
        x_surf = (float(u) - cx) * z_surf / fx
        y_surf = (float(v) - cy) * z_surf / fy

        # Offset from visible surface towards geometric box center along optical ray
        ray_norm = math.sqrt(x_surf * x_surf + y_surf * y_surf + z_surf * z_surf)
        if ray_norm > 1e-4:
            scale = (ray_norm + self.box_half_depth) / ray_norm
            x_center = x_surf * scale
            y_center = y_surf * scale
            z_center = z_surf * scale
        else:
            x_center = x_surf
            y_center = y_surf
            z_center = z_surf + self.box_half_depth

        return x_center, y_center, z_center

    def localize_in_map(
        self,
        box: DetectionBox,
        depth_image: np.ndarray,
        camera_info: CameraInfo,
        tf_buffer: Buffer,
        target_frame: str = 'map',
    ) -> Tuple[Optional[PoseStamped], float, int]:
        """Perform end-to-end 3D localization of target box in global map frame."""
        surface_depth, valid_count = self.extract_surface_depth(depth_image, box)
        if surface_depth is None:
            return None, 0.0, valid_count

        x_cam, y_cam, z_cam = self.project_to_camera_optical_frame(box, surface_depth, camera_info)

        pt_opt = PointStamped()
        pt_opt.header.frame_id = camera_info.header.frame_id or 'camera_optical_frame'
        pt_opt.header.stamp = camera_info.header.stamp
        pt_opt.point.x = x_cam
        pt_opt.point.y = y_cam
        pt_opt.point.z = z_cam

        try:
            pt_map = tf_buffer.transform(pt_opt, target_frame, timeout=rclpy.duration.Duration(seconds=0.3))
        except Exception:
            return None, surface_depth, valid_count

        # Build PoseStamped in map frame
        pose_map = PoseStamped()
        pose_map.header = pt_map.header
        pose_map.pose.position.x = pt_map.point.x
        pose_map.pose.position.y = pt_map.point.y
        pose_map.pose.position.z = pt_map.point.z
        pose_map.pose.orientation.w = 1.0  # Identity orientation initially

        return pose_map, surface_depth, valid_count
