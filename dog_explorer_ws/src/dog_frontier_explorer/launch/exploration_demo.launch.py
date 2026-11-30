"""One-command full autonomous frontier exploration demo launch file."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    nav_share = get_package_share_directory('dog_navigation')
    explorer_share = get_package_share_directory('dog_frontier_explorer')
    vision_share = get_package_share_directory('dog_vision')
    frontier_params = os.path.join(explorer_share, 'config', 'frontier.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false', description='Gazebo GUI'),
        DeclareLaunchArgument('rviz', default_value='false', description='RViz visualization'),
        DeclareLaunchArgument('max_goals', default_value='15', description='Max goals before stopping'),
        DeclareLaunchArgument('vision', default_value='true', description='Enable visual target detection'),
        DeclareLaunchArgument('model_type', default_value='yolo', description='Vision model type: yolo or hsv'),

        # Include complete M2-B navigation stack (Gazebo, OctoMap, Traversability, Nav2, Collision Monitor)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav_share, 'launch', 'navigation_demo.launch.py')),
            launch_arguments={
                'gui': LaunchConfiguration('gui'),
                'rviz': LaunchConfiguration('rviz'),
                'scripted_drive': 'false',
            }.items(),
        ),

        # Visual detector node (M4)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(vision_share, 'launch', 'vision.launch.py')),
            launch_arguments={
                'model_type': LaunchConfiguration('model_type'),
                'use_sim_time': 'true',
            }.items(),
            condition=IfCondition(LaunchConfiguration('vision')),
        ),

        # Autonomous Frontier Explorer manager node
        Node(
            package='dog_frontier_explorer',
            executable='exploration_manager',
            name='exploration_manager',
            output='screen',
            parameters=[
                frontier_params,
                {
                    'max_goals': LaunchConfiguration('max_goals'),
                    'enable_vision': LaunchConfiguration('vision'),
                }
            ],
        ),
    ])
