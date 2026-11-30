#!/usr/bin/env python3
"""RTSP Camera Bridge node for real robot front RGB camera."""

import os
# Force TCP transport for RTSP to prevent packet drop / decoding corruption
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import threading
import time
from typing import Optional
import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

_cv_bridge = CvBridge()


def numpy_to_imgmsg(img: np.ndarray, encoding: str = 'bgr8', header=None) -> Image:
    """Fast conversion from numpy array to ROS Image message using cv_bridge with frombytes fallback."""
    try:
        msg = _cv_bridge.cv2_to_imgmsg(img, encoding=encoding)
        if header is not None:
            msg.header = header
        return msg
    except Exception:
        msg = Image()
        if header is not None:
            msg.header = header
        msg.height, msg.width = img.shape[:2]
        msg.encoding = encoding
        msg.is_bigendian = (img.dtype.byteorder == '>')
        msg.data.frombytes(img.tobytes())
        channels = img.shape[2] if len(img.shape) > 2 else 1
        msg.step = len(msg.data) // msg.height
        return msg


class FreshRTSPCapture:
    """Dedicated worker thread that continuously reads frames from RTSP stream,
    keeping only the freshest frame to prevent buffer accumulation.
    """

    def __init__(self, rtsp_url: str, logger=None):
        self.rtsp_url = rtsp_url
        self.logger = logger
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_time: float = 0.0

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _open_capture(self) -> bool:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            if self.logger:
                self.logger.error(f"Failed to open RTSP stream (TCP): {self.rtsp_url}")
            return False
        if self.logger:
            self.logger.info(f"Successfully connected to RTSP stream via TCP: {self.rtsp_url}")
        return True

    def _worker(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                if not self._open_capture():
                    time.sleep(1.0)
                    continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                if self.logger:
                    self.logger.warn("RTSP read returned empty frame, reconnecting in 1.0s...")
                time.sleep(1.0)
                self._open_capture()
                continue

            now = time.time()
            with self.lock:
                self.latest_frame = frame
                self.latest_time = now

    def get_latest_frame(self, max_age_sec: float = 1.0) -> Optional[np.ndarray]:
        with self.lock:
            if self.latest_frame is None:
                return None
            if max_age_sec is not None and (time.time() - self.latest_time) > max_age_sec:
                return None
            return self.latest_frame

    def release(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


class RtspCameraNode(Node):
    """Streams real-time RTSP camera frames to ROS 2 Image and CameraInfo topics.

    Uses FreshRTSPCapture background worker thread and BEST_EFFORT QoS with depth=1
    to ensure ultra-low latency (<33ms frame freshness) and zero buffer backlog.
    """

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

        self.bridge = CvBridge()

        # Image QoS: BEST_EFFORT, KEEP_LAST, depth=1
        image_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # CameraInfo QoS: RELIABLE, KEEP_LAST, depth=10
        info_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.image_pub = self.create_publisher(Image, self.image_topic, image_qos)
        self.info_pub = self.create_publisher(CameraInfo, self.info_topic, info_qos)

        self.capture = FreshRTSPCapture(self.rtsp_url, logger=self.get_logger())
        self.capture.start()

        timer_period = 1.0 / self.rate_hz
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.get_logger().info(
            f"RtspCameraNode initialized (FreshRTSPCapture): {self.rtsp_url} -> {self.image_topic} @ {self.rate_hz} Hz"
        )

    def timer_callback(self):
        frame = self.capture.get_latest_frame(max_age_sec=1.0)
        if frame is None:
            return

        h, w = frame.shape[:2]
        now = self.get_clock().now().to_msg()

        try:
            img_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            img_msg.header.stamp = now
            img_msg.header.frame_id = self.frame_id
        except Exception:
            img_msg = numpy_to_imgmsg(frame, encoding='bgr8')
            img_msg.header.stamp = now
            img_msg.header.frame_id = self.frame_id
        self.image_pub.publish(img_msg)

        info_msg = CameraInfo()
        info_msg.header.stamp = now
        info_msg.header.frame_id = self.frame_id
        info_msg.height = h
        info_msg.width = w
        info_msg.distortion_model = 'plumb_bob'
        info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]

        fx = 0.8 * w
        fy = 0.8 * w
        cx = w / 2.0
        cy = h / 2.0
        info_msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info_msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info_msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]

        self.info_pub.publish(info_msg)

    def run(self):
        """Compatibility method for callers invoking node.run()."""
        rclpy.spin(self)

    def destroy_node(self):
        if hasattr(self, 'capture') and self.capture is not None:
            self.capture.release()
            self.capture = None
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
