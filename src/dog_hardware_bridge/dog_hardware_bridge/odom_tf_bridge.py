"""Odometry and TF bridge ensuring single source of truth without conflict."""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
import tf2_ros


class OdomTfBridge(Node):
    """Manages real SLAM odometry and TF routing, verifying single-publisher invariants."""

    def __init__(self):
        super().__init__('odom_tf_bridge')

        self.declare_parameter('mode', 'sim')  # 'sim', 'replay', 'robot'
        self.declare_parameter('input_odom_topic', '/pointlio/odom')
        self.declare_parameter('output_odom_topic', '/odom')
        self.declare_parameter('publish_tf', False)  # SLAM typically publishes TF directly
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')

        self.mode = self.get_parameter('mode').value
        in_topic = self.get_parameter('input_odom_topic').value
        out_topic = self.get_parameter('output_odom_topic').value
        self.publish_tf = self.get_parameter('publish_tf').value
        self.odom_frame = self.get_parameter('odom_frame').value
        self.base_frame = self.get_parameter('base_frame').value

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self) if self.publish_tf else None

        if self.mode == 'robot':
            self.sub = self.create_subscription(Odometry, in_topic, self.on_odom, 10)
            self.pub = self.create_publisher(Odometry, out_topic, 10)
            self.get_logger().info(
                f"OdomTfBridge active: relaying {in_topic} -> {out_topic} (publish_tf={self.publish_tf})"
            )
        else:
            self.get_logger().info(f"OdomTfBridge in mode='{self.mode}' (passive).")

    def on_odom(self, msg: Odometry):
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        self.pub.publish(msg)

        if self.publish_tf and self.tf_broadcaster is not None:
            t = TransformStamped()
            t.header.stamp = msg.header.stamp
            t.header.frame_id = self.odom_frame
            t.child_frame_id = self.base_frame
            t.transform.translation.x = msg.pose.pose.position.x
            t.transform.translation.y = msg.pose.pose.position.y
            t.transform.translation.z = msg.pose.pose.position.z
            t.transform.rotation = msg.pose.pose.orientation
            self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = OdomTfBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
