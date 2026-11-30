"""Launch PCT + SCAN configured for zsibot-zsl_one (Livox MID-360)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _as_bool(value: str) -> bool:
    return value.lower() in ("1", "true", "yes", "on")


def _setup(context):
    project_root = os.environ.get("PCT_SCAN_ROS2_ROOT", "")
    if not project_root:
        raise RuntimeError(
            "PCT_SCAN_ROS2_ROOT is not set. Start this launch through "
            "scripts/launch_pct_scan_zsibot_mid360.sh."
        )

    building_root = os.path.join(project_root, "assets", "building")
    bridge_share = get_package_share_directory("pct_scan_bridge")
    scan_share = get_package_share_directory("scan_planner")

    is_real_world = LaunchConfiguration("is_real_world").perform(context)
    controller_mode = LaunchConfiguration("controller_mode").perform(context)
    is_real = _as_bool(is_real_world)

    body_pose_topic = LaunchConfiguration("body_pose_topic").perform(context)
    sensor_pose_topic = LaunchConfiguration("sensor_pose_topic").perform(context)
    if is_real:
        body_pose_topic = body_pose_topic or "/zsibot/body_pose"
        sensor_pose_topic = sensor_pose_topic or "/zsibot/sensor_pose"
    else:
        body_pose_topic = body_pose_topic or "/aft_mapped_to_init"
        sensor_pose_topic = sensor_pose_topic or "/aft_mapped_to_init"

    auto_start_arg = (
        LaunchConfiguration("auto_start_from_odom").perform(context).strip().lower()
    )
    if auto_start_arg == "auto":
        auto_start_from_odom = "true" if is_real else "false"
    else:
        auto_start_from_odom = "true" if _as_bool(auto_start_arg) else "false"

    odom_z_offset_arg = (
        LaunchConfiguration("odom_z_offset").perform(context).strip().lower()
    )
    if odom_z_offset_arg == "auto":
        odom_transform_mode = LaunchConfiguration("odom_transform_mode").perform(context)
        odom_z_offset = (
            "-0.35" if (is_real and odom_transform_mode == "imu_to_base_link") else "0.0"
        )
    else:
        odom_z_offset = str(float(odom_z_offset_arg))

    actions = []

    if is_real:
        actions.append(
            Node(
                package="pct_scan_bridge",
                executable="zsibot_odom_adapter",
                name="zsibot_odom_adapter",
                output="screen",
                parameters=[
                    {
                        "input_odom_topic": LaunchConfiguration("raw_odom_topic"),
                        "output_body_topic": body_pose_topic,
                        "output_sensor_topic": sensor_pose_topic,
                        "transform_mode": LaunchConfiguration("odom_transform_mode"),
                        "input_cloud_topic": LaunchConfiguration("cloud_topic"),
                        "publish_registered_cloud": _as_bool(
                            LaunchConfiguration("publish_registered_cloud").perform(
                                context
                            )
                        ),
                        "registered_cloud_stride": int(
                            LaunchConfiguration("registered_cloud_stride").perform(
                                context
                            )
                        ),
                        "use_sim_time": _as_bool(
                            LaunchConfiguration("use_sim_time").perform(context)
                        ),
                    }
                ],
            )
        )
        if _as_bool(LaunchConfiguration("use_pcd_map").perform(context)):
            pcd_map_file = LaunchConfiguration("pcd_map_file").perform(context)
            if pcd_map_file and os.path.isfile(pcd_map_file):
                actions.append(
                    Node(
                        package="map_generator",
                        executable="map_pub",
                        name="map_pub",
                        namespace="map_generator",
                        output="screen",
                        parameters=[
                            {
                                "use_sim_time": _as_bool(
                                    LaunchConfiguration("use_sim_time").perform(context)
                                ),
                                "file_name": pcd_map_file,
                                "frame_id": "world",
                                "publish_rate": 0.1,
                                "downsample_res": 0.2,
                            }
                        ],
                    )
                )

    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bridge_share, "launch", "pct_bridge.launch.py")
            ),
            launch_arguments={
                "tomogram_path": LaunchConfiguration("tomogram_path"),
                "rsg_root": building_root,
                "scene_name": "building",
                "coord_mode": "identity",
                "path_topic": "/pct_path",
                "publish_tomogram": LaunchConfiguration("publish_tomogram"),
                "plan_on_startup": LaunchConfiguration("plan_on_startup"),
                "enable_interactive_markers": LaunchConfiguration(
                    "enable_interactive_markers"
                ),
                "plan_on_marker_release": "false",
                "snap_search_radius_cells": "12",
                "restrict_endpoints_to_main_components": "false",
                "endpoint_height_tolerance": "0.4",
                "use_scene_waypoint_overrides": "true",
                "scene_start_x": LaunchConfiguration("init_x"),
                "scene_start_y": LaunchConfiguration("init_y"),
                "scene_start_z": LaunchConfiguration("init_z"),
                "scene_goal_x": LaunchConfiguration("goal_x"),
                "scene_goal_y": LaunchConfiguration("goal_y"),
                "scene_goal_z": LaunchConfiguration("goal_z"),
                "centerline_bias_enabled": LaunchConfiguration(
                    "centerline_bias_enabled"
                ),
                "preferred_clearance": LaunchConfiguration("preferred_clearance"),
                "clearance_cost": LaunchConfiguration("clearance_cost"),
                "astar_step_cost_weight": LaunchConfiguration(
                    "astar_step_cost_weight"
                ),
                "tomogram_visual_min_cost": LaunchConfiguration(
                    "tomogram_visual_min_cost"
                ),
                "tomogram_visual_max_cost": LaunchConfiguration(
                    "tomogram_visual_max_cost"
                ),
                "auto_start_from_odom": auto_start_from_odom,
                "odom_topic": body_pose_topic,
                "odom_z_offset": odom_z_offset,
            }.items(),
        )
    )

    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(scan_share, "launch", "run.launch.py")
            ),
            launch_arguments={
                "is_real_world": is_real_world,
                "navi_mode": "3",
                "sensor_type": "lidar",
                "controller_mode": controller_mode,
                "initial_path_topic": "/pct_path",
                "reference_path_min_distance": "0.15",
                "reference_path_simplify_tolerance": "0.1",
                "planning_horizon": "2.0",
                "max_vel": LaunchConfiguration("max_vel"),
                # zsibot-zsl_one footprint from mid360.yaml: 0.6 x 0.4 x 0.5 m
                "collision_radius": "0.25",
                "collision_offset": "0.15",
                "inflation_z_up": "0.05",
                "inflation_z_down": "0.05",
                "body_height": "0.25",
                "use_gpu": LaunchConfiguration("use_gpu"),
                "enable_local_sensing": LaunchConfiguration("enable_local_sensing"),
                "use_pcd_map": LaunchConfiguration("use_pcd_map"),
                "pcd_map_file": LaunchConfiguration("pcd_map_file"),
                "body_pose_topic": body_pose_topic,
                "sensor_pose_topic": sensor_pose_topic,
                "cloud_topic": LaunchConfiguration("cloud_topic"),
                "cloud_is_world": LaunchConfiguration("cloud_is_world"),
                "need_extrinsic": LaunchConfiguration("need_extrinsic"),
                "lidar_extrinsic_translation": LaunchConfiguration(
                    "lidar_extrinsic_translation"
                ),
                "lidar_extrinsic_rotation": LaunchConfiguration(
                    "lidar_extrinsic_rotation"
                ),
                "map_size_x": "40.0",
                "map_size_y": "30.0",
                "map_size_z": "22.0",
                "init_x": LaunchConfiguration("init_x"),
                "init_y": LaunchConfiguration("init_y"),
                "init_z": LaunchConfiguration("init_z"),
                "use_sim_time": LaunchConfiguration("use_sim_time"),
                "enable_robot_model": LaunchConfiguration("enable_robot_model"),
            }.items(),
        )
    )

    if (
        is_real
        and controller_mode == "closed_loop"
        and _as_bool(LaunchConfiguration("enable_cmd_vel_bridge").perform(context))
    ):
        actions.append(
            Node(
                package="pct_scan_bridge",
                executable="zsibot_cmd_vel_bridge",
                name="zsibot_cmd_vel_bridge",
                output="screen",
                parameters=[
                    {
                        "enable_real_hardware": _as_bool(
                            LaunchConfiguration("enable_real_hardware").perform(context)
                        ),
                        "auto_stand_up": _as_bool(
                            LaunchConfiguration("auto_stand_up").perform(context)
                        ),
                        "dog_ip": LaunchConfiguration("dog_ip"),
                        "client_ip": LaunchConfiguration("client_ip"),
                        "client_port": int(
                            LaunchConfiguration("client_port").perform(context)
                        ),
                        "sdk_lib_dir": LaunchConfiguration("sdk_lib_dir"),
                    }
                ],
            )
        )

    actions.append(
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", os.path.join(bridge_share, "rviz", "zsibot_mid360.rviz")],
            parameters=[
                {
                    "use_sim_time": _as_bool(
                        LaunchConfiguration("use_sim_time").perform(context)
                    )
                }
            ],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
        )
    )

    return actions


def generate_launch_description():
    project_root = os.environ.get("PCT_SCAN_ROS2_ROOT", "")
    building_root = os.path.join(project_root, "assets", "building") if project_root else ""
    default_tomogram = os.path.join(
        building_root, "tomogram", "building2_9_ros2.pickle"
    )
    default_pcd = os.path.join(building_root, "pcd", "building2_9.pcd")

    declarations = [
        DeclareLaunchArgument("tomogram_path", default_value=default_tomogram),
        DeclareLaunchArgument("pcd_map_file", default_value=default_pcd),
        DeclareLaunchArgument("is_real_world", default_value="false"),
        DeclareLaunchArgument("use_pcd_map", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("enable_robot_model", default_value="true"),
        DeclareLaunchArgument("enable_cmd_vel_bridge", default_value="true"),
        DeclareLaunchArgument("use_gpu", default_value="false"),
        DeclareLaunchArgument("enable_local_sensing", default_value="false"),
        DeclareLaunchArgument("controller_mode", default_value="open_loop"),
        DeclareLaunchArgument("enable_real_hardware", default_value="false"),
        DeclareLaunchArgument("auto_stand_up", default_value="false"),
        DeclareLaunchArgument("max_vel", default_value="0.35"),
        DeclareLaunchArgument("plan_on_startup", default_value="false"),
        DeclareLaunchArgument("publish_tomogram", default_value="false"),
        DeclareLaunchArgument("enable_interactive_markers", default_value="true"),
        DeclareLaunchArgument("auto_start_from_odom", default_value="auto"),
        DeclareLaunchArgument("odom_z_offset", default_value="auto"),
        DeclareLaunchArgument("centerline_bias_enabled", default_value="true"),
        DeclareLaunchArgument("preferred_clearance", default_value="0.5"),
        DeclareLaunchArgument("clearance_cost", default_value="20.0"),
        DeclareLaunchArgument("astar_step_cost_weight", default_value="1.0"),
        DeclareLaunchArgument("tomogram_visual_min_cost", default_value="0.0"),
        DeclareLaunchArgument("tomogram_visual_max_cost", default_value="20.0"),
        DeclareLaunchArgument("raw_odom_topic", default_value="/aft_mapped_to_init"),
        DeclareLaunchArgument("odom_transform_mode", default_value="imu_to_base_link"),
        DeclareLaunchArgument("publish_registered_cloud", default_value="true"),
        DeclareLaunchArgument("registered_cloud_stride", default_value="2"),
        DeclareLaunchArgument("body_pose_topic", default_value=""),
        DeclareLaunchArgument("sensor_pose_topic", default_value=""),
        DeclareLaunchArgument("cloud_topic", default_value="/livox/lidar"),
        DeclareLaunchArgument("cloud_is_world", default_value="false"),
        DeclareLaunchArgument("need_extrinsic", default_value="true"),
        DeclareLaunchArgument(
            "lidar_extrinsic_translation",
            default_value="-0.011,-0.02329,0.04412",
        ),
        DeclareLaunchArgument(
            "lidar_extrinsic_rotation",
            default_value="1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0",
        ),
        DeclareLaunchArgument("dog_ip", default_value="192.168.168.168"),
        DeclareLaunchArgument("client_ip", default_value="192.168.168.19"),
        DeclareLaunchArgument("client_port", default_value="43988"),
        DeclareLaunchArgument("sdk_lib_dir", default_value=""),
        DeclareLaunchArgument("init_x", default_value="-5.10"),
        DeclareLaunchArgument("init_y", default_value="-8.36"),
        DeclareLaunchArgument("init_z", default_value="-0.09"),
        DeclareLaunchArgument("goal_x", default_value="7.10"),
        DeclareLaunchArgument("goal_y", default_value="-41.96"),
        DeclareLaunchArgument("goal_z", default_value="0.46"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
    ]

    return LaunchDescription([*declarations, OpaqueFunction(function=_setup)])
