#!/usr/bin/env python3
"""RTSP Camera Bridge node for real robot front RGB camera."""

import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


def numpy_to_imgmsg(img: np.ndarray, encoding: str = 'bgr8', header=None) -> Image:
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    channels = img.shape[2] if len(img.shape) > 2 else 1
    msg.step = img.shape[1] * channels
    msg.data = img.tobytes()
    return msg


class RtspCameraNode(Node):
    """Streams real-time RTSP camera frames to ROS 2 Image and CameraInfo topics."""

    def __init__(self):
        super().__init__('rtsp_camera_node')

        self.declare_parameter('rtsp_url', 'rtsp://192.168.168.168:8554/test')
        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('info_topic', '/camera/color/camera_info')
        self.declare_parameter('frame_id', 'camera_color_optical_frame')
        self.declare_parameter('publish_rate_hz', 15.0)

        self.rtsp_url = self.get_parameter('rtsp_url').value
        self.image_topic = self.get_parameter('image_topic').value
        self.info_topic = self.get_parameter('info_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.rate_hz = float(self.get_parameter('publish_rate_hz').value)

        self.image_pub = self.create_publisher(Image, self.image_topic, 10)
        self.info_pub = self.create_publisher(CameraInfo, self.info_topic, 10)

        self.cap = None
        self._open_capture()

        timer_period = 1.0 / self.rate_hz
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.get_logger().info(
            f"RtspCameraNode initialized: {self.rtsp_url} -> {self.image_topic} @ {self.rate_hz} Hz"
        )

    def _open_capture(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            self.get_logger().error(f"Failed to open RTSP stream: {self.rtsp_url}")
        else:
            self.get_logger().info(f"Successfully connected to RTSP stream: {self.rtsp_url}")

    def timer_callback(self):
        if self.cap is None or not self.cap.isOpened():
            self._open_capture()
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.get_logger().warn("RTSP read returned empty frame, reconnecting...")
            self._open_capture()
            return

        h, w = frame.shape[:2]
        now = self.get_clock().now().to_msg()

        img_msg = numpy_to_imgmsg(frame, encoding='bgr8')
        img_msg.header.stamp = now
        img_msg.header.frame_id = self.frame_id
        self.image_pub.publish(img_msg)

        # Build nominal 1080p CameraInfo
        info_msg = CameraInfo()
        info_msg.header.stamp = now
        info_msg.header.frame_id = self.frame_id
        info_msg.height = h
        info_msg.width = w
        info_msg.distortion_model = 'plumb_bob'
        info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]

        # Nominal pinhole camera intrinsics for ~80 deg HFOV
        fx = 0.8 * w
        fy = 0.8 * w
        cx = w / 2.0
        cy = h / 2.0
        info_msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info_msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info_msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]

        self.info_pub.publish(info_msg)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RtspCameraNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
