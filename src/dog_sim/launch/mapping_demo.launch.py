"""Start Gazebo, the 3D lidar bridge, ideal odometry, and OctoMap."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context, *args, **kwargs):
    sim_share = get_package_share_directory('dog_sim')
    map_share = get_package_share_directory('dog_mapping')
    gz_share = get_package_share_directory('ros_gz_sim')
    world = os.path.join(sim_share, 'worlds', 'indoor_m1.sdf')
    gui = LaunchConfiguration('gui').perform(context)
    gz_args = f'-r {world}'
    if gui == 'false':
        gz_args = f'-s -r --headless-rendering {world}'

    urdf = os.path.join(sim_share, 'urdf', 'dog_base.urdf')
    with open(urdf, 'r', encoding='utf-8') as handle:
        robot_description = handle.read()

    use_sim = {'use_sim_time': True}
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(gz_share, 'launch', 'gz_sim.launch.py')),
        launch_arguments={
            'gz_args': gz_args,
            'gz_version': '8',
            'on_exit_shutdown': 'true',
        }.items(),
    )
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/model/dog/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/dog/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            '/camera/rgbd/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/rgbd/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/rgbd/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        ],
        parameters=[use_sim, {
            'qos_overrides./lidar/points.publisher.reliability': 'reliable',
            'qos_overrides./dog/odometry.publisher.reliability': 'reliable',
        }],
    )
    adapters = Node(
        package='dog_sim',
        executable='sim_adapters.py',
        name='sim_adapters',
        output='screen',
        parameters=[use_sim],
    )
    state = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[use_sim, {'robot_description': robot_description}],
    )
    map_to_odom = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_to_odom',
        # Identity would put map at the odometry origin, which is the spawn pose,
        # not the Gazebo world origin. This offset is the dog <pose> in indoor_m1.sdf.
        arguments=['--x', '1.2', '--y', '1.2', '--z', '0',
                   '--frame-id', 'map', '--child-frame-id', 'odom'],
        parameters=[use_sim],
    )
    octomap = Node(
        package='octomap_server',
        executable='octomap_server_node',
        name='octomap_server',
        output='screen',
        parameters=[os.path.join(map_share, 'config', 'octomap.yaml')],
        remappings=[('cloud_in', '/lidar/points')],
    )
    drive = Node(
        package='dog_sim',
        executable='drive_pattern.py',
        name='scripted_drive',
        output='screen',
        parameters=[use_sim],
        condition=IfCondition(LaunchConfiguration('scripted_drive')),
    )
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(sim_share, 'rviz', 'mapping_demo.rviz')],
        parameters=[use_sim],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )
    return [gz, bridge, adapters, state, map_to_odom, octomap, drive, rviz]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false',
                              description='Open the Gazebo window. Default is headless.'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='Open RViz. Use with a display.'),
        DeclareLaunchArgument('scripted_drive', default_value='false'),
        LogInfo(msg=(
            'Ideal simulation odometry only: map -> odom is identity and is not SLAM. '
            'Manual control: ros2 run teleop_twist_keyboard teleop_twist_keyboard '
            '--ros-args -p use_sim_time:=true'
        )),
        OpaqueFunction(function=setup),
    ])
