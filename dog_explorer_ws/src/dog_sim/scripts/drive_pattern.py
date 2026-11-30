#!/usr/bin/env python3
"""Repeatable /cmd_vel pattern so mapping can be checked without a keyboard."""

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class DrivePattern(Node):
    def __init__(self):
        super().__init__('scripted_drive')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.t0 = None
        self.finished = False
        self.create_timer(0.1, self.tick)

    def tick(self):
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return
        if self.t0 is None:
            self.t0 = now
            self.get_logger().info('scripted drive started')
        elapsed = (now - self.t0).nanoseconds * 1e-9
        msg = Twist()
        if 2.0 <= elapsed < 8.0:
            msg.linear.x = 0.35
        elif 8.0 <= elapsed < 11.2:
            msg.angular.z = 0.55
        elif 11.2 <= elapsed < 17.0:
            msg.linear.x = 0.35
        self.pub.publish(msg)
        if elapsed >= 18.0 and not self.finished:
            self.finished = True
            self.get_logger().info('scripted drive finished, holding zero velocity')


def main():
    rclpy.init()
    node = DrivePattern()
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
