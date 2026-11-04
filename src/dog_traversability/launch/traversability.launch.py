import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('dog_traversability')
    return LaunchDescription([
        Node(
            package='dog_traversability',
            executable='traversability_node',
            name='traversability_node',
            output='screen',
            parameters=[os.path.join(share, 'config', 'traversability.yaml')],
        ),
    ])
