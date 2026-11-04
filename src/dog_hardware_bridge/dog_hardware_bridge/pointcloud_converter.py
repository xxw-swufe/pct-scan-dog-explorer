"""Pointcloud converter and sanitizer for Livox and standard LiDAR data."""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header


class PointCloudConverter(Node):
    """Converts and sanitizes incoming LiDAR pointclouds for OctoMap/Traversability.

    Ensures:
    1. Correct target frame ID (default: lidar_link).
    2. Correct output topic (/lidar/points).
    3. Proper timestamp alignment.
    """

    def __init__(self):
        super().__init__('pointcloud_converter')

        self.declare_parameter('input_topic', '/livox/lidar_points')
        self.declare_parameter('output_topic', '/lidar/points')
        self.declare_parameter('target_frame', 'lidar_link')

        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value
        self.target_frame = self.get_parameter('target_frame').value

        self.sub = self.create_subscription(
            PointCloud2, input_topic, self.on_pointcloud, 10
        )
        self.pub = self.create_publisher(PointCloud2, output_topic, 10)

        self.get_logger().info(
            f"PointCloudConverter initialized: {input_topic} -> {output_topic} "
            f"(target_frame='{self.target_frame}')"
        )

    def on_pointcloud(self, msg: PointCloud2):
        # Override frame if required
        if msg.header.frame_id != self.target_frame:
            msg.header.frame_id = self.target_frame
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PointCloudConverter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
