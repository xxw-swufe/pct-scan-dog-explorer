"""Launch file for dog_vision detector node."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    vision_share = get_package_share_directory('dog_vision')
    default_config = os.path.join(vision_share, 'config', 'vision.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('model_type', default_value='yolo'),
        DeclareLaunchArgument('min_confidence', default_value='0.60'),
        DeclareLaunchArgument('depth_source', default_value='rgbd',
                              description="'rgbd' for depth camera, 'lidar' for Livox LiDAR fusion"),
        DeclareLaunchArgument('lidar_topic', default_value='/livox/lidar'),
        DeclareLaunchArgument('use_rtsp_camera', default_value='false',
                              description='Enable real RTSP camera stream on physical robot dog'),
        DeclareLaunchArgument('rtsp_url', default_value='rtsp://192.168.168.168:8554/test'),
        DeclareLaunchArgument('enable_web_monitor', default_value='true',
                              description='Enable live web monitor on port 8080'),
        DeclareLaunchArgument('web_port', default_value='8080'),

        Node(
            package='dog_vision',
            executable='rtsp_camera_node',
            name='rtsp_camera_node',
            output='screen',
            parameters=[{
                'rtsp_url': LaunchConfiguration('rtsp_url'),
                'image_topic': '/camera/color/image_raw',
                'info_topic': '/camera/color/camera_info',
                'frame_id': 'camera_color_optical_frame',
                'publish_rate_hz': 15.0,
            }],
            condition=IfCondition(LaunchConfiguration('use_rtsp_camera')),
        ),

        Node(
            package='dog_vision',
            executable='detector_node',
            name='dog_vision',
            output='screen',
            parameters=[
                default_config,
                {
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                    'model_type': LaunchConfiguration('model_type'),
                    'min_confidence': LaunchConfiguration('min_confidence'),
                    'depth_source': LaunchConfiguration('depth_source'),
                    'lidar_topic': LaunchConfiguration('lidar_topic'),
                }
            ],
        ),

        Node(
            package='dog_vision',
            executable='vision_web_monitor',
            name='vision_web_monitor',
            output='screen',
            parameters=[{
                'port': LaunchConfiguration('web_port'),
                'image_topic': '/dog_vision/debug_image',
                'detections_topic': '/dog_vision/detections',
                'target_pose_topic': '/dog_vision/target_pose',
                'confirmed_topic': '/dog_vision/target_confirmed',
            }],
            condition=IfCondition(LaunchConfiguration('enable_web_monitor')),
        ),
    ])
