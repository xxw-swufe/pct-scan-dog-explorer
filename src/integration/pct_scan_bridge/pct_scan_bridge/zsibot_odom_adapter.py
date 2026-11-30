"""Odometry frame adapter between Point-LIO IMU/LiDAR odom and dog base_link."""

from __future__ import annotations

from collections import deque
import math
from typing import Sequence

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage


DEFAULT_BASE_TO_LIDAR_4X4 = (
    -0.910548,
    -0.00628453,
    0.413355,
    0.16,
    -0.00628453,
    -0.999558,
    -0.0290407,
    0.0,
    0.413355,
    -0.0290407,
    0.910107,
    0.5,
    0.0,
    0.0,
    0.0,
    1.0,
)
DEFAULT_LIDAR_TO_IMU_T = (-0.011, -0.02329, 0.04412)
DEFAULT_LIDAR_TO_IMU_R = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_to_quat(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Return (qx, qy, qz, qw) from a 3x3 rotation matrix."""
    u, _, vt = np.linalg.svd(rot)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt

    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s

    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def compute_imu_to_base_matrix(
    base_to_lidar_4x4: Sequence[float],
    lidar_to_imu_t: Sequence[float],
    lidar_to_imu_r: Sequence[float],
) -> np.ndarray:
    """Compute T_imu_base = T_imu_lidar @ inv(T_base_lidar)."""
    t_base_lidar = np.array(base_to_lidar_4x4, dtype=np.float64).reshape(4, 4)
    u, _, vt = np.linalg.svd(t_base_lidar[:3, :3])
    rot_bl = u @ vt
    if np.linalg.det(rot_bl) < 0.0:
        u[:, -1] *= -1.0
        rot_bl = u @ vt
    t_base_lidar[:3, :3] = rot_bl

    t_imu_lidar = np.eye(4, dtype=np.float64)
    t_imu_lidar[:3, :3] = np.array(lidar_to_imu_r, dtype=np.float64).reshape(3, 3)
    t_imu_lidar[:3, 3] = np.array(lidar_to_imu_t, dtype=np.float64)

    return t_imu_lidar @ np.linalg.inv(t_base_lidar)


def transform_pose_matrix(
    px: float,
    py: float,
    pz: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    t_right: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Apply T_out = T_in @ T_right and return position + (qx, qy, qz, qw)."""
    t_in = np.eye(4, dtype=np.float64)
    t_in[:3, :3] = _quat_to_rot(qx, qy, qz, qw)
    t_in[:3, 3] = [px, py, pz]
    t_out = t_in @ t_right
    pos = (float(t_out[0, 3]), float(t_out[1, 3]), float(t_out[2, 3]))
    quat = _rot_to_quat(t_out[:3, :3])
    return pos, quat


_XYZ_FIELDS = (
    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
)


def extract_xyz_from_pointcloud2(msg: PointCloud2, stride: int = 1) -> np.ndarray:
    """Extract finite Nx3 float32 XYZ points from a PointCloud2 message."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0 or msg.point_step < 12 or not msg.data:
        return np.empty((0, 3), dtype=np.float32)

    offsets = {f.name: int(f.offset) for f in msg.fields if f.name in ("x", "y", "z")}
    if len(offsets) < 3:
        return np.empty((0, 3), dtype=np.float32)

    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": int(msg.point_step),
        }
    )
    arr = np.frombuffer(msg.data, dtype=dtype, count=n_pts)
    if stride > 1:
        arr = arr[::stride]
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=False)
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite]


def transform_pointcloud_xyz(xyz: np.ndarray, t_world_lidar: np.ndarray) -> np.ndarray:
    """Transform Nx3 LiDAR points into world frame using a 4x4 homogeneous matrix."""
    if xyz.size == 0:
        return xyz.reshape(0, 3).astype(np.float32, copy=False)
    rot = t_world_lidar[:3, :3].astype(np.float32, copy=False)
    trans = t_world_lidar[:3, 3].astype(np.float32, copy=False)
    return (xyz @ rot.T) + trans


def build_xyz_pointcloud2(
    xyz: np.ndarray, stamp, frame_id: str
) -> PointCloud2:
    """Build a compact float32 XYZ PointCloud2 message."""
    pts = np.ascontiguousarray(xyz, dtype=np.float32).reshape(-1, 3)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = list(_XYZ_FIELDS)
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


class ZsibotOdomAdapter(Node):
    """Republish Point-LIO odometry in both sensor_pose and aligned base_link frames."""

    def __init__(self) -> None:
        super().__init__("zsibot_odom_adapter")
        self.declare_parameter("input_odom_topic", "/aft_mapped_to_init")
        self.declare_parameter("output_body_topic", "/zsibot/body_pose")
        self.declare_parameter("output_sensor_topic", "/zsibot/sensor_pose")
        self.declare_parameter("transform_mode", "imu_to_base_link")
        self.declare_parameter("base_to_lidar_4x4", list(DEFAULT_BASE_TO_LIDAR_4X4))
        self.declare_parameter("lidar_to_imu_t", list(DEFAULT_LIDAR_TO_IMU_T))
        self.declare_parameter("lidar_to_imu_r", list(DEFAULT_LIDAR_TO_IMU_R))
        self.declare_parameter("publish_registered_cloud", True)
        self.declare_parameter("input_cloud_topic", "/livox/lidar")
        self.declare_parameter("output_registered_cloud_topic", "/cloud_registered")
        self.declare_parameter("registered_cloud_frame", "world")
        self.declare_parameter("registered_cloud_stride", 2)
        self.declare_parameter("publish_base_tf", True)
        self.declare_parameter("base_tf_parent_frame", "world")
        self.declare_parameter("base_tf_child_frame", "base")
        self.declare_parameter("body_z_offset", 0.35)

        input_topic = str(self.get_parameter("input_odom_topic").value)
        body_topic = str(self.get_parameter("output_body_topic").value)
        sensor_topic = str(self.get_parameter("output_sensor_topic").value)
        self.transform_mode = str(self.get_parameter("transform_mode").value)

        if self.transform_mode not in ("imu_to_base_link", "identity"):
            raise ValueError(
                f"Unsupported transform_mode '{self.transform_mode}'; "
                "expected 'imu_to_base_link' or 'identity'"
            )

        lidar_to_imu_t = self.get_parameter("lidar_to_imu_t").value
        lidar_to_imu_r = self.get_parameter("lidar_to_imu_r").value
        self.t_imu_base = compute_imu_to_base_matrix(
            self.get_parameter("base_to_lidar_4x4").value,
            lidar_to_imu_t,
            lidar_to_imu_r,
        )
        self._t_imu_lidar = np.eye(4, dtype=np.float64)
        self._t_imu_lidar[:3, :3] = np.array(lidar_to_imu_r, dtype=np.float64).reshape(3, 3)
        self._t_imu_lidar[:3, 3] = np.array(lidar_to_imu_t, dtype=np.float64)
        self._odom_history: deque[tuple[int, np.ndarray]] = deque(maxlen=40)

        # Publish RELIABLE so both RELIABLE (scan_planner/grid_map) and BEST_EFFORT
        # (closed_loop_controller SensorDataQoS) subscribers connect cleanly.
        self.body_pub = self.create_publisher(Odometry, body_topic, 50)
        self.sensor_pub = self.create_publisher(Odometry, sensor_topic, 50)
        # Subscribe BEST_EFFORT so either RELIABLE or BEST_EFFORT upstream odom works.
        self.sub = self.create_subscription(
            Odometry, input_topic, self._odom_cb, qos_profile_sensor_data
        )

        self.publish_registered_cloud = bool(
            self.get_parameter("publish_registered_cloud").value
        )
        self.registered_cloud_frame = str(
            self.get_parameter("registered_cloud_frame").value
        )
        self.registered_cloud_stride = max(
            1, int(self.get_parameter("registered_cloud_stride").value)
        )
        self.reg_cloud_pub = None
        self.cloud_sub = None
        if self.publish_registered_cloud:
            in_cloud = str(self.get_parameter("input_cloud_topic").value)
            out_cloud = str(self.get_parameter("output_registered_cloud_topic").value)
            self.reg_cloud_pub = self.create_publisher(
                PointCloud2, out_cloud, qos_profile_sensor_data
            )
            self.cloud_sub = self.create_subscription(
                PointCloud2, in_cloud, self._cloud_cb, qos_profile_sensor_data
            )

        self.publish_base_tf = bool(self.get_parameter("publish_base_tf").value)
        self.base_tf_parent_frame = str(
            self.get_parameter("base_tf_parent_frame").value
        )
        self.base_tf_child_frame = str(
            self.get_parameter("base_tf_child_frame").value
        )
        self.body_z_offset = float(self.get_parameter("body_z_offset").value)
        self.tf_pub = (
            self.create_publisher(TFMessage, "/tf", 50)
            if self.publish_base_tf
            else None
        )

        self.get_logger().info(
            f"ZsibotOdomAdapter ready: {input_topic} -> body={body_topic}, "
            f"sensor={sensor_topic}, mode={self.transform_mode}, "
            f"reg_cloud={self.publish_registered_cloud}"
        )

    def _odom_cb(self, msg: Odometry) -> None:
        self.sensor_pub.publish(msg)

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if self.publish_registered_cloud:
            t_world_imu = np.eye(4, dtype=np.float64)
            t_world_imu[:3, :3] = _quat_to_rot(q.x, q.y, q.z, q.w)
            t_world_imu[:3, 3] = [p.x, p.y, p.z]
            stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(
                msg.header.stamp.nanosec
            )
            self._odom_history.append((stamp_ns, t_world_imu))

        if self.transform_mode == "identity":
            self.body_pub.publish(msg)
            return

        pos, quat = transform_pose_matrix(
            p.x, p.y, p.z, q.x, q.y, q.z, q.w, self.t_imu_base
        )

        body_z = pos[2] + self.body_z_offset

        out = Odometry()
        out.header = msg.header
        out.child_frame_id = "base_link"
        out.pose = msg.pose
        out.pose.pose.position.x = pos[0]
        out.pose.pose.position.y = pos[1]
        out.pose.pose.position.z = body_z
        out.pose.pose.orientation.x = quat[0]
        out.pose.pose.orientation.y = quat[1]
        out.pose.pose.orientation.z = quat[2]
        out.pose.pose.orientation.w = quat[3]
        out.twist = msg.twist
        self.body_pub.publish(out)

        if self.tf_pub is not None:
            tf_msg = TransformStamped()
            tf_msg.header.stamp = msg.header.stamp
            tf_msg.header.frame_id = self.base_tf_parent_frame
            tf_msg.child_frame_id = self.base_tf_child_frame
            tf_msg.transform.translation.x = pos[0]
            tf_msg.transform.translation.y = pos[1]
            tf_msg.transform.translation.z = body_z
            tf_msg.transform.rotation.x = quat[0]
            tf_msg.transform.rotation.y = quat[1]
            tf_msg.transform.rotation.z = quat[2]
            tf_msg.transform.rotation.w = quat[3]
            self.tf_pub.publish(TFMessage(transforms=[tf_msg]))

    def _cloud_cb(self, msg: PointCloud2) -> None:
        if (
            self.reg_cloud_pub is None
            or not self._odom_history
            or self.reg_cloud_pub.get_subscription_count() == 0
        ):
            return
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(
            msg.header.stamp.nanosec
        )
        _, t_world_imu = min(
            self._odom_history, key=lambda item: abs(item[0] - stamp_ns)
        )
        xyz = extract_xyz_from_pointcloud2(msg, stride=self.registered_cloud_stride)
        if xyz.shape[0] == 0:
            return
        t_world_lidar = t_world_imu @ self._t_imu_lidar
        world_xyz = transform_pointcloud_xyz(xyz, t_world_lidar)
        out = build_xyz_pointcloud2(
            world_xyz, msg.header.stamp, self.registered_cloud_frame
        )
        self.reg_cloud_pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ZsibotOdomAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
