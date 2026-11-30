import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('dog_hardware_bridge')
    default_config = os.path.join(pkg_share, 'config', 'hardware_bridge.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'mode',
            default_value='sim',
            description='Operating mode: sim, replay, or robot'
        ),
        DeclareLaunchArgument(
            'enable_real_hardware',
            default_value='false',
            description='Explicit hardware motion authorization switch'
        ),
        DeclareLaunchArgument(
            'config_file',
            default_value=default_config,
            description='Path to hardware bridge configuration yaml'
        ),

        # Chassis safety and watchdog bridge
        Node(
            package='dog_hardware_bridge',
            executable='chassis_safety_bridge',
            name='chassis_safety_bridge',
            output='screen',
            parameters=[
                LaunchConfiguration('config_file'),
                {
                    'mode': LaunchConfiguration('mode'),
                    'enable_real_hardware': LaunchConfiguration('enable_real_hardware'),
                }
            ],
        ),

        # Pointcloud format converter (active in replay and robot modes)
        Node(
            package='dog_hardware_bridge',
            executable='pointcloud_converter',
            name='pointcloud_converter',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
            condition=IfCondition(
                PythonExpression(["'", LaunchConfiguration('mode'), "' in ['robot', 'replay']"])
            ),
        ),

        # Odometry and TF bridge (active in robot mode)
        Node(
            package='dog_hardware_bridge',
            executable='odom_tf_bridge',
            name='odom_tf_bridge',
            output='screen',
            parameters=[
                LaunchConfiguration('config_file'),
                {'mode': LaunchConfiguration('mode')}
            ],
            condition=IfCondition(
                PythonExpression(["'", LaunchConfiguration('mode'), "' == 'robot'"])
            ),
        ),
    ])
