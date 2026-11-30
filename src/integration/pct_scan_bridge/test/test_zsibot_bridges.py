"""Unit tests for Zsibot ZSL-1 odometry adapter and cmd_vel safety bridge."""

import math
import numpy as np
import rclpy
from geometry_msgs.msg import Twist

from pct_scan_bridge.zsibot_cmd_vel_bridge import ZsibotCmdVelBridge
from pct_scan_bridge.zsibot_odom_adapter import (
    DEFAULT_BASE_TO_LIDAR_4X4,
    DEFAULT_LIDAR_TO_IMU_R,
    DEFAULT_LIDAR_TO_IMU_T,
    _quat_to_rot,
    _rot_to_quat,
    build_xyz_pointcloud2,
    compute_imu_to_base_matrix,
    extract_xyz_from_pointcloud2,
    transform_pointcloud_xyz,
    transform_pose_matrix,
)


def test_imu_to_base_removes_mount_pitch_and_flips_180_yaw():
    t_imu_base = compute_imu_to_base_matrix(
        DEFAULT_BASE_TO_LIDAR_4X4,
        DEFAULT_LIDAR_TO_IMU_T,
        DEFAULT_LIDAR_TO_IMU_R,
    )
    # Suppose the robot stands level at world origin (T_world_base_true = I).
    # Then Point-LIO's gravity-aligned IMU pose equals inv(T_imu_base).
    t_world_imu = np.linalg.inv(t_imu_base)
    qx, qy, qz, qw = _rot_to_quat(t_world_imu[:3, :3])
    pos, quat = transform_pose_matrix(
        float(t_world_imu[0, 3]),
        float(t_world_imu[1, 3]),
        float(t_world_imu[2, 3]),
        qx,
        qy,
        qz,
        qw,
        t_imu_base,
    )
    assert math.isclose(pos[0], 0.0, abs_tol=1e-5)
    assert math.isclose(pos[1], 0.0, abs_tol=1e-5)
    assert math.isclose(pos[2], 0.0, abs_tol=1e-5)

    r_out = _quat_to_rot(*quat)
    assert np.allclose(r_out, np.eye(3), atol=1e-5)


def test_cmd_vel_bridge_sanitize_and_dry_run():
    rclpy.init()
    try:
        node = ZsibotCmdVelBridge()
        assert node.enable_real_hardware is False
        assert node.highlevel is None

        # Clamping upper bounds
        raw = Twist()
        raw.linear.x = 2.0
        raw.linear.y = -1.0
        raw.angular.z = 3.0
        safe = node.sanitize_twist(raw)
        assert math.isclose(safe.linear.x, node.max_vx, rel_tol=1e-6)
        assert math.isclose(safe.linear.y, -node.max_vy, rel_tol=1e-6)
        assert math.isclose(safe.angular.z, node.max_vyaw, rel_tol=1e-6)

        # Deadzone clamping
        tiny = Twist()
        tiny.linear.x = 0.02
        tiny.linear.y = -0.05
        tiny.angular.z = 0.01
        zeroed = node.sanitize_twist(tiny)
        assert zeroed.linear.x == 0.0
        assert zeroed.linear.y == 0.0
        assert zeroed.linear.z == 0.0 if hasattr(zeroed.linear, "z") else True
        assert zeroed.angular.z == 0.0
        node.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def test_registered_cloud_extract_and_transform():
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import PointCloud2, PointField

    # Pack 3 points (one non-finite) with a 26-byte Livox-like point_step.
    raw_dtype = np.dtype(
        {
            "names": ["x", "y", "z", "pad"],
            "formats": ["<f4", "<f4", "<f4", "V14"],
            "offsets": [0, 4, 8, 12],
            "itemsize": 26,
        }
    )
    arr = np.zeros(3, dtype=raw_dtype)
    arr["x"] = [1.0, float("nan"), 3.0]
    arr["y"] = [2.0, 0.0, 4.0]
    arr["z"] = [0.5, 0.0, -0.5]

    msg = PointCloud2()
    msg.height = 1
    msg.width = 3
    msg.point_step = 26
    msg.is_bigendian = False
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.data = arr.tobytes()

    xyz = extract_xyz_from_pointcloud2(msg, stride=1)
    assert xyz.shape == (2, 3)

    t_world_lidar = np.eye(4, dtype=np.float64)
    t_world_lidar[:3, 3] = [10.0, -5.0, 1.0]
    world_xyz = transform_pointcloud_xyz(xyz, t_world_lidar)
    assert np.allclose(world_xyz, [[11.0, -3.0, 1.5], [13.0, -1.0, 0.5]])

    out_msg = build_xyz_pointcloud2(world_xyz, Time(sec=1, nanosec=2), "world")
    assert out_msg.header.frame_id == "world"
    assert out_msg.width == 2
    assert out_msg.point_step == 12
    roundtrip = extract_xyz_from_pointcloud2(out_msg)
    assert np.allclose(roundtrip, world_xyz)


def test_bridge_auto_start_from_odom_plans_on_goal(tmp_path):
    import pickle
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path
    from pct_scan_bridge.bridge_node import PCTScanBridge

    # Minimal 2-layer 21x21 flat tomogram centered at (0, 0), elev_g=-0.35 m
    nx, ny = 21, 21
    data = np.zeros((5, 2, nx, ny), dtype=np.float32)
    data[0, 1, :, :] = 40.0  # slice 1 untraversable
    data[3, 0, :, :] = -0.35
    data[3, 1, :, :] = 1.50
    data[4, :, :, :] = 2.0
    pkl_path = tmp_path / "mini_tomo.pickle"
    with pkl_path.open("wb") as handle:
        pickle.dump(
            {
                "data": data,
                "resolution": 0.2,
                "center": np.array([0.0, 0.0], dtype=np.float32),
                "slice_h0": -1.0,
                "slice_dh": 1.0,
            },
            handle,
        )

    ros_args = [
        "--ros-args",
        "-p", f"rsg_root:={tmp_path}",
        "-p", f"tomogram_path:={pkl_path}",
        "-p", "plan_on_startup:=false",
        "-p", "enable_interactive_markers:=false",
        "-p", "publish_tomogram:=false",
        "-p", "auto_start_from_odom:=true",
        "-p", "odom_topic:=/zsibot/body_pose",
        "-p", "odom_z_offset:=-0.35",
    ]
    rclpy.init(args=ros_args)
    published_paths = []
    try:
        node = PCTScanBridge()
        assert node.start_pose is None

        sub = node.create_subscription(Path, "/pct_path", published_paths.append, 10)
        assert sub is not None

        odom = Odometry()
        odom.pose.pose.position.x = -1.0
        odom.pose.pose.position.y = -1.0
        odom.pose.pose.position.z = 0.0  # -0.35 offset -> -0.35 ground layer 0
        node._odom_cb(odom)

        goal = PoseStamped()
        goal.header.frame_id = "world"
        goal.pose.position.x = 1.0
        goal.pose.position.y = 1.0
        goal.pose.position.z = 0.0
        node.goal_pose_cb(goal)

        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)

        assert node.start_pose is not None
        assert abs(float(node.start_pose[0]) - (-1.0)) <= 0.21
        assert abs(float(node.start_pose[1]) - (-1.0)) <= 0.21
        assert len(published_paths) >= 1
        assert len(published_paths[-1].poses) >= 3

        # Simulate robot moving elsewhere, then send a new goal; start must update.
        odom2 = Odometry()
        odom2.pose.pose.position.x = 0.8
        odom2.pose.pose.position.y = -0.8
        odom2.pose.pose.position.z = 0.0
        node._odom_cb(odom2)

        goal2 = PoseStamped()
        goal2.header.frame_id = "world"
        goal2.pose.position.x = -0.8
        goal2.pose.position.y = 0.8
        goal2.pose.position.z = 0.0
        node.goal_pose_cb(goal2)
        assert abs(float(node.start_pose[0]) - 0.8) <= 0.21
        assert abs(float(node.start_pose[1]) - (-0.8)) <= 0.21
        node.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
