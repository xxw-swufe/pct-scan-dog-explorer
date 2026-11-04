"""Launch file for dog_vision detector node."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    vision_share = get_package_share_directory('dog_vision')
    default_config = os.path.join(vision_share, 'config', 'vision.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('model_type', default_value='yolo'),
        DeclareLaunchArgument('min_confidence', default_value='0.60'),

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
                }
            ],
        ),
    ])
