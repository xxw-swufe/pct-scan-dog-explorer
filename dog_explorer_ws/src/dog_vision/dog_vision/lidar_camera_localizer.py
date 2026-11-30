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

        # 1. Transform from 180-deg inverted + 21.63-deg pitched LiDAR frame to leveled Robot Body frame
        x_raw = -points_lidar[:, 0]
        y_raw = -points_lidar[:, 1]
        z_raw = points_lidar[:, 2]

        lidar_pitch = 0.3776  # 21.63 deg downward mount pitch from /livox/imu
        cos_lp = math.cos(lidar_pitch)
        sin_lp = math.sin(lidar_pitch)
        x_body = x_raw * cos_lp + z_raw * sin_lp
        y_body = y_raw
        z_body = -x_raw * sin_lp + z_raw * cos_lp

        dx = x_body - self.delta_x
        dy = y_body - self.delta_y
        dz = z_body - self.delta_z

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

        # Monocular pinhole depth reference for 0.45m traffic cone to reject background wall points!
        mono_z = (self.fy * 0.45) / max(12.0, float(bh))

        box_mask = (
            in_img
            & (u >= x_min)
            & (u <= x_max)
            & (v >= y_min)
            & (v <= y_max)
            & (z_opt <= max(1.2, mono_z * 1.45 + 0.35))
        )

        box_indices = np.where(box_mask)[0]
        if len(box_indices) < self.min_points:
            return None, None, 0.0, len(box_indices)

        box_z = z_opt[box_indices]
        # Use 25th percentile instead of median so foreground cone surface wins over background clutter
        z_fg = float(np.percentile(box_z, 25))

        # Robust clustering: keep points within foreground cone envelope (±0.25m around z_fg)
        inlier_mask = np.abs(box_z - z_fg) <= 0.25
        inlier_indices = box_indices[inlier_mask]

        if len(inlier_indices) < self.min_points:
            return None, None, 0.0, len(inlier_indices)

        z_median = float(np.median(z_opt[inlier_indices]))

        box_points = points_lidar[inlier_indices]
        surf_pos_lidar = np.median(box_points, axis=0)

        # Convert from 180-deg inverted + 21.63-deg pitched LiDAR frame to leveled Robot Body frame
        rx = float(-surf_pos_lidar[0])
        ry = float(-surf_pos_lidar[1])
        rz = float(surf_pos_lidar[2])
        lidar_pitch = 0.3776
        body_x = rx * math.cos(lidar_pitch) + rz * math.sin(lidar_pitch)
        body_y = ry
        body_z = -rx * math.sin(lidar_pitch) + rz * math.cos(lidar_pitch)

        # Output in Camera Optical convention (+Z forward, +X right, +Y down) for unified downstream control
        pose_out = PoseStamped()
        pose_out.header.frame_id = self.lidar_frame
        pose_out.pose.position.x = -body_y  # +X optical = right (-Y_body)
        pose_out.pose.position.y = -body_z  # +Y optical = down (-Z_body)
        pose_out.pose.position.z = body_x   # +Z optical = forward (+X_body)

        yaw = math.atan2(body_y, body_x)
        pose_out.pose.orientation.z = math.sin(yaw / 2.0)
        pose_out.pose.orientation.w = math.cos(yaw / 2.0)

        return pose_out, box_points, z_median, len(inlier_indices)


def extract_xyz_from_pointcloud2(msg: PointCloud2) -> np.ndarray:
    """Extract Nx3 float32 numpy array (x, y, z) from sensor_msgs/PointCloud2.

    Uses NumPy vectorized structured buffer view for ultra-fast (sub-millisecond) unpacking.
    """
    if not msg.data:
        return np.empty((0, 3), dtype=np.float32)

    try:
        offsets = {f.name: f.offset for f in msg.fields if f.name in ('x', 'y', 'z')}
        if 'x' in offsets and 'y' in offsets and 'z' in offsets:
            ox, oy, oz = offsets['x'], offsets['y'], offsets['z']
            if ox == 0 and oy == 4 and oz == 8:
                dtype = np.dtype([
                    ('x', np.float32), ('y', np.float32), ('z', np.float32),
                    ('_rest', np.void(msg.point_step - 12))
                ]) if msg.point_step > 12 else np.dtype([
                    ('x', np.float32), ('y', np.float32), ('z', np.float32)
                ])
                arr = np.frombuffer(msg.data, dtype=dtype)
                pts = np.stack([arr['x'], arr['y'], arr['z']], axis=1)
                if not msg.is_dense:
                    pts = pts[np.isfinite(pts).all(axis=1)]
                return pts
    except Exception:
        pass

    # Safe fallback
    points = []
    for p in pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True):
        points.append([p[0], p[1], p[2]])
    if not points:
        return np.empty((0, 3), dtype=np.float32)
    return np.array(points, dtype=np.float32)
