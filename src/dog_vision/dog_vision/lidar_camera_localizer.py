#!/usr/bin/env python3
"""LiDAR-Camera cross-projection and 3D spatial localizer module.

Fuses 2D bounding boxes from front RGB camera with 3D point cloud from Livox MID-360
to compute millimeter-accurate 3D target coordinates without requiring an RGB-D camera.
"""

import math
from typing import Optional, Tuple
import numpy as np

from geometry_msgs.msg import PointStamped, PoseStamped
from sensor_msgs.msg import CameraInfo, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from tf2_ros import Buffer
import tf2_geometry_msgs

from dog_vision.target_filter import DetectionBox


class LidarCameraLocalizer:
    """Projects 3D LiDAR points into camera image space and associates with 2D detections."""

    def __init__(
        self,
        fx: float = 790.0,
        fy: float = 790.0,
        cx: float = 960.0,
        cy: float = 540.0,
        delta_x: float = 0.26,
        delta_y: float = 0.00,
        delta_z: float = -0.12,
        pitch_deg: float = 0.0,
        box_half_depth: float = 0.225,
        roi_ratio: float = 0.70,
        min_valid_depth: float = 0.30,
        max_valid_depth: float = 15.0,
        min_points: int = 5,
        lidar_frame: str = 'livox_frame',
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.delta_x = delta_x
        self.delta_y = delta_y
        self.delta_z = delta_z
        self.pitch_deg = pitch_deg
        self.box_half_depth = box_half_depth
        self.roi_ratio = roi_ratio
        self.min_valid_depth = min_valid_depth
        self.max_valid_depth = max_valid_depth
        self.min_points = min_points
        self.lidar_frame = lidar_frame

    def update_camera_info(self, info: CameraInfo):
        """Update intrinsics dynamically from CameraInfo if available."""
        if info.k[0] > 10.0 and info.k[4] > 10.0:
            self.fx = float(info.k[0])
            self.fy = float(info.k[4])
            self.cx = float(info.k[2])
            self.cy = float(info.k[5])

    def project_points(
        self, points_lidar: np.ndarray, img_w: int = 1920, img_h: int = 1080
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project Nx3 LiDAR points (in livox_frame) onto camera pixel coordinates.

        Returns:
            u: pixel X (Nx,)
            v: pixel Y (Nx,)
            z_opt: optical depth in meters (Nx,)
            valid_mask: boolean mask of points in front of camera and inside image bounds (Nx,)
        """
        if points_lidar.shape[0] == 0:
            empty = np.array([], dtype=np.float32)
            empty_b = np.array([], dtype=bool)
            return empty, empty, empty, empty_b

        # 1. Translate relative to camera optical origin in LiDAR frame
        dx = points_lidar[:, 0] - self.delta_x
        dy = points_lidar[:, 1] - self.delta_y
        dz = points_lidar[:, 2] - self.delta_z

        # 2. Apply camera pitch rotation if non-zero
        if abs(self.pitch_deg) > 1e-4:
            p_rad = math.radians(self.pitch_deg)
            cos_p = math.cos(p_rad)
            sin_p = math.sin(p_rad)
            # Pitch down: rotates around body Y-axis
            x_p = cos_p * dx - sin_p * dz
            y_p = dy
            z_p = sin_p * dx + cos_p * dz
        else:
            x_p = dx
            y_p = dy
            z_p = dz

        # 3. Optical frame mapping:
        # Optical X (right)   = -Y_body
        # Optical Y (down)    = -Z_body
        # Optical Z (forward) = +X_body
        x_opt = -y_p
        y_opt = -z_p
        z_opt = x_p

        # Valid depth mask
        depth_mask = (z_opt >= self.min_valid_depth) & (z_opt <= self.max_valid_depth)

        # Avoid divide-by-zero
        z_safe = np.where(depth_mask, z_opt, 1.0)
        u = self.fx * (x_opt / z_safe) + self.cx
        v = self.fy * (y_opt / z_safe) + self.cy

        in_image = (
            depth_mask
            & (u >= 0.0)
            & (u < float(img_w))
            & (v >= 0.0)
            & (v < float(img_h))
        )

        return u, v, z_opt, in_image

    def localize_box(
        self,
        box: DetectionBox,
        points_lidar: np.ndarray,
        tf_buffer: Optional[Buffer] = None,
        target_frame: str = 'camera_init',
        img_w: int = 1920,
        img_h: int = 1080,
    ) -> Tuple[Optional[PoseStamped], Optional[np.ndarray], float, int]:
        """Localize detected 2D box in 3D space by clustering projected LiDAR points.

        Returns:
            target_pose: PoseStamped in target_frame (or None)
            cluster_points: Nx3 points belonging to the box (in livox_frame)
            surface_distance: median optical distance to box surface
            point_count: number of inlier LiDAR points
        """
        if points_lidar.shape[0] < self.min_points:
            return None, None, 0.0, 0

        u, v, z_opt, in_img = self.project_points(points_lidar, img_w=img_w, img_h=img_h)

        # Apply ROI margin to avoid background edge returns
        bw = box.width
        bh = box.height
        margin_x = bw * (1.0 - self.roi_ratio) / 2.0
        margin_y = bh * (1.0 - self.roi_ratio) / 2.0

        x_min = box.xmin + margin_x
        x_max = box.xmax - margin_x
        y_min = box.ymin + margin_y
        y_max = box.ymax - margin_y

        box_mask = (
            in_img
            & (u >= x_min)
            & (u <= x_max)
            & (v >= y_min)
            & (v <= y_max)
        )

        box_indices = np.where(box_mask)[0]
        if len(box_indices) < self.min_points:
            return None, None, 0.0, len(box_indices)

        box_z = z_opt[box_indices]
        z_median = float(np.median(box_z))

        # Robust clustering: keep points within box depth envelope (±0.35m around median)
        inlier_mask = np.abs(box_z - z_median) <= max(0.20, self.box_half_depth * 1.5)
        inlier_indices = box_indices[inlier_mask]

        if len(inlier_indices) < self.min_points:
            return None, None, 0.0, len(inlier_indices)

        box_points = points_lidar[inlier_indices]
        surf_pos_lidar = np.median(box_points, axis=0)

        # Offset surface towards geometric center of box along line-of-sight ray
        norm = math.sqrt(
            surf_pos_lidar[0] ** 2 + surf_pos_lidar[1] ** 2 + surf_pos_lidar[2] ** 2
        )
        if norm > 1e-4:
            scale = (norm + self.box_half_depth) / norm
            center_pos_lidar = surf_pos_lidar * scale
        else:
            center_pos_lidar = surf_pos_lidar.copy()
            center_pos_lidar[0] += self.box_half_depth

        # Create PointStamped in LiDAR frame
        pt_lidar = PointStamped()
        pt_lidar.header.frame_id = self.lidar_frame
        pt_lidar.point.x = float(center_pos_lidar[0])
        pt_lidar.point.y = float(center_pos_lidar[1])
        pt_lidar.point.z = float(center_pos_lidar[2])

        # Transform to target_frame (e.g. map or camera_init) if TF buffer provided
        pose_out = PoseStamped()
        if tf_buffer is not None:
            try:
                pt_target = tf_buffer.transform(
                    pt_lidar, target_frame, timeout=rclpy.duration.Duration(seconds=0.1)
                )
                pose_out.header = pt_target.header
                pose_out.pose.position = pt_target.point
            except Exception:
                # Fallback to LiDAR frame if transform lookup fails
                pose_out.header.frame_id = self.lidar_frame
                pose_out.pose.position.x = float(center_pos_lidar[0])
                pose_out.pose.position.y = float(center_pos_lidar[1])
                pose_out.pose.position.z = float(center_pos_lidar[2])
        else:
            pose_out.header.frame_id = self.lidar_frame
            pose_out.pose.position.x = float(center_pos_lidar[0])
            pose_out.pose.position.y = float(center_pos_lidar[1])
            pose_out.pose.position.z = float(center_pos_lidar[2])

        # Orient box towards origin (yaw)
        yaw = math.atan2(surf_pos_lidar[1], surf_pos_lidar[0])
        pose_out.pose.orientation.z = math.sin(yaw / 2.0)
        pose_out.pose.orientation.w = math.cos(yaw / 2.0)

        return pose_out, box_points, z_median, len(inlier_indices)


def extract_xyz_from_pointcloud2(msg: PointCloud2) -> np.ndarray:
    """Extract Nx3 float32 numpy array (x, y, z) from sensor_msgs/PointCloud2."""
    points = []
    for p in pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True):
        points.append([p[0], p[1], p[2]])
    if not points:
        return np.empty((0, 3), dtype=np.float32)
    return np.array(points, dtype=np.float32)
