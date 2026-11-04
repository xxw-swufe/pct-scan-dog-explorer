#!/usr/bin/env python3
"""Adapt Gazebo topics to the M1 ROS interface.

Gazebo DiffDrive publishes /model/dog/cmd_vel and /dog/odometry. The parent
frame inside that odometry is model-scoped. This node exposes /cmd_vel, /odom
and the TF odom -> base_link. The pose is ideal simulation odometry, not SLAM.
"""

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class SimAdapters(Node):
    def __init__(self):
        super().__init__('sim_adapters')
        self.cmd_pub = self.create_publisher(Twist, '/model/dog/cmd_vel', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(Odometry, '/dog/odometry', self.on_odom, 20)
        self.last_cmd_time = self.get_clock().now()
        self.watchdog_timer = self.create_timer(0.1, self.on_watchdog)
        self.stopped_sent = True

        # Camera adapters: fix frame_id from dog/camera_link/rgbd to camera_optical_frame
        self.color_pub = self.create_publisher(Image, '/camera/color/image_raw', 10)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_raw', 10)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/color/camera_info', 10)

        self.create_subscription(Image, '/camera/rgbd/image', self.on_color, 10)
        self.create_subscription(Image, '/camera/rgbd/depth_image', self.on_depth, 10)
        self.create_subscription(CameraInfo, '/camera/rgbd/camera_info', self.on_info, 10)

    def on_color(self, msg: Image):
        msg.header.frame_id = 'camera_optical_frame'
        self.color_pub.publish(msg)

    def on_depth(self, msg: Image):
        msg.header.frame_id = 'camera_optical_frame'
        self.depth_pub.publish(msg)

    def on_info(self, msg: CameraInfo):
        msg.header.frame_id = 'camera_optical_frame'
        self.info_pub.publish(msg)

    def on_cmd(self, msg: Twist):
        self.last_cmd_time = self.get_clock().now()
        self.cmd_pub.publish(msg)
        is_zero = (abs(msg.linear.x) < 1e-4 and abs(msg.angular.z) < 1e-4)
        self.stopped_sent = is_zero

    def on_watchdog(self):
        elapsed = (self.get_clock().now() - self.last_cmd_time).nanoseconds * 1e-9
        if elapsed > 0.5 and not self.stopped_sent:
            self.cmd_pub.publish(Twist())
            self.stopped_sent = True

    def on_odom(self, msg: Odometry):
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_link'
        self.odom_pub.publish(msg)
        transform = TransformStamped()
        transform.header.stamp = msg.header.stamp
        transform.header.frame_id = 'odom'
        transform.child_frame_id = 'base_link'
        transform.transform.translation.x = msg.pose.pose.position.x
        transform.transform.translation.y = msg.pose.pose.position.y
        transform.transform.translation.z = msg.pose.pose.position.z
        transform.transform.rotation = msg.pose.pose.orientation
        self.tf_broadcaster.sendTransform(transform)


def main():
    rclpy.init()
    node = SimAdapters()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
