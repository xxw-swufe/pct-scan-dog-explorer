#!/usr/bin/env python3
"""Vision detector node for orange target box.

Supports YOLO (ONNX runtime) and HSV baseline detection modes.
Integrates target filtering, 3D depth localizer, and multi-frame tracking.
"""

import math
import os
from pathlib import Path
import time
from typing import List, Optional

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformListener

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from nav_msgs.msg import OccupancyGrid

from dog_vision.depth_localizer import DepthLocalizer
from dog_vision.target_filter import DetectionBox, TargetFilter
from dog_vision.target_tracker import TargetTracker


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


class YoloOnnxDetector:
    def __init__(self, model_path: str, min_conf: float = 0.60):
        self.model_path = model_path
        self.min_conf = min_conf
        self.session = None
        self.input_name = None
        self.output_name = None
        self.input_shape = (640, 640)

        if os.path.exists(model_path):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                self.session = ort.InferenceSession(model_path, opts, providers=['CPUExecutionProvider'])
                self.input_name = self.session.get_inputs()[0].name
                shape = self.session.get_inputs()[0].shape
                if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                    self.input_shape = (shape[2], shape[3])
                self.output_name = self.session.get_outputs()[0].name
            except Exception as e:
                print(f"[YoloOnnxDetector] Warning: Could not initialize ONNX session: {e}")
                self.session = None

    def is_ready(self) -> bool:
        return self.session is not None

    def detect(self, bgr_img: np.ndarray) -> List[DetectionBox]:
        if self.session is None:
            return []

        orig_h, orig_w = bgr_img.shape[:2]
        net_h, net_w = self.input_shape

        # Letterbox preprocess
        scale = min(net_w / orig_w, net_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        resized = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        padded = np.full((net_h, net_w, 3), 114, dtype=np.uint8)
        pad_x = (net_w - new_w) // 2
        pad_y = (net_h - new_h) // 2
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        # Normalize to NCHW RGB float32
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run([self.output_name], {self.input_name: blob})[0]
        # YOLOv8 format: [1, 4 + num_classes, num_anchors]
        out = outputs[0]
        if out.shape[0] < out.shape[1]:
            out = out.T  # Transpose to [num_anchors, 4 + num_classes]

        boxes = []
        confidences = []
        for row in out:
            classes_scores = row[4:]
            max_score = float(np.max(classes_scores)) if len(classes_scores) > 0 else float(row[4])
            if max_score >= self.min_conf:
                cx, cy, bw, bh = row[0:4]
                # Map back from letterbox to original image dimensions
                x1 = int(((cx - bw / 2) - pad_x) / scale)
                y1 = int(((cy - bh / 2) - pad_y) / scale)
                x2 = int(((cx + bw / 2) - pad_x) / scale)
                y2 = int(((cy + bh / 2) - pad_y) / scale)

                x1 = max(0, min(x1, orig_w - 1))
                y1 = max(0, min(y1, orig_h - 1))
                x2 = max(x1 + 1, min(x2, orig_w))
                y2 = max(y1 + 1, min(y2, orig_h))

                boxes.append([x1, y1, x2 - x1, y2 - y1])
                confidences.append(max_score)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.min_conf, 0.45)
        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                detections.append(DetectionBox(
                    xmin=x, ymin=y, xmax=x + w, ymax=y + h,
                    confidence=confidences[i], class_name="orange_box"
                ))

        return detections


class HsvColorDetector:
    def __init__(
        self,
        hsv_h_min: int = 5,
        hsv_h_max: int = 25,
        hsv_s_min: int = 100,
        hsv_s_max: int = 255,
        hsv_v_min: int = 80,
        hsv_v_max: int = 255,
        min_area: int = 250,
    ):
        self.lower = np.array([hsv_h_min, hsv_s_min, hsv_v_min], dtype=np.uint8)
        self.upper = np.array([hsv_h_max, hsv_s_max, hsv_v_max], dtype=np.uint8)
        self.min_area = min_area

    def detect(self, bgr_img: np.ndarray) -> List[DetectionBox]:
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        h, w = bgr_img.shape[:2]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            # Avoid full-screen artifacts
            if bw > w * 0.95 or bh > h * 0.95:
                continue

            # Confidence estimated by solid fullness
            rect_area = float(bw * bh)
            fill_ratio = area / rect_area if rect_area > 0 else 0.0
            conf = min(0.98, max(0.60, 0.50 + fill_ratio * 0.45))

            detections.append(DetectionBox(
                xmin=x, ymin=y, xmax=x + bw, ymax=y + bh,
                confidence=conf, class_name="orange_box"
            ))

        return detections


class DogVisionNode(Node):
    def __init__(self):
        super().__init__('dog_vision')

        # Parameters
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        self.declare_parameter('color_topic', '/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/depth/image_raw')
        self.declare_parameter('info_topic', '/camera/color/camera_info')
        self.declare_parameter('map_topic', '/traversability_map')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('optical_frame', 'camera_optical_frame')

        self.declare_parameter('model_type', 'yolo')
        self.declare_parameter('model_path', '')
        self.declare_parameter('target_class', 'orange_box')
        self.declare_parameter('min_confidence', 0.60)

        self.declare_parameter('hsv_h_min', 5)
        self.declare_parameter('hsv_h_max', 25)
        self.declare_parameter('hsv_s_min', 100)
        self.declare_parameter('hsv_s_max', 255)
        self.declare_parameter('hsv_v_min', 80)
        self.declare_parameter('hsv_v_max', 255)

        self.declare_parameter('box_half_depth', 0.35)
        self.declare_parameter('depth_roi_ratio', 0.50)
        self.declare_parameter('min_valid_depth', 0.20)
        self.declare_parameter('max_valid_depth', 6.50)

        self.declare_parameter('confirmation_frames', 3)
        self.declare_parameter('tracking_window_sec', 2.5)
        self.declare_parameter('approach_distance', 0.70)

        # Read params
        self.model_type = self.get_parameter('model_type').value
        model_path = self.get_parameter('model_path').value
        min_conf = self.get_parameter('min_confidence').value
        h_min = self.get_parameter('hsv_h_min').value
        h_max = self.get_parameter('hsv_h_max').value
        s_min = self.get_parameter('hsv_s_min').value
        s_max = self.get_parameter('hsv_s_max').value
        v_min = self.get_parameter('hsv_v_min').value
        v_max = self.get_parameter('hsv_v_max').value

        box_hd = self.get_parameter('box_half_depth').value
        roi_ratio = self.get_parameter('depth_roi_ratio').value
        min_d = self.get_parameter('min_valid_depth').value
        max_d = self.get_parameter('max_valid_depth').value

        conf_frames = self.get_parameter('confirmation_frames').value
        track_win = self.get_parameter('tracking_window_sec').value
        approach_dist = self.get_parameter('approach_distance').value

        # Resolve model path
        if not model_path:
            # Check share or default model path
            default_pkg_model = Path(__file__).resolve().parents[1] / 'models' / 'orange_box_yolov8n.onnx'
            if default_pkg_model.exists():
                model_path = str(default_pkg_model)
            else:
                model_path = '/home/w/dog_explorer_ws/src/dog_vision/models/orange_box_yolov8n.onnx'

        # Initialize detector engines
        self.yolo_detector = YoloOnnxDetector(model_path, min_conf=min_conf)
        self.hsv_detector = HsvColorDetector(
            hsv_h_min=h_min, hsv_h_max=h_max,
            hsv_s_min=s_min, hsv_s_max=s_max,
            hsv_v_min=v_min, hsv_v_max=v_max,
        )

        self.target_filter = TargetFilter(
            min_confidence=min_conf,
            hsv_h_min=h_min, hsv_h_max=h_max,
            hsv_s_min=s_min, hsv_s_max=s_max,
            hsv_v_min=v_min, hsv_v_max=v_max,
        )

        self.localizer = DepthLocalizer(
            box_half_depth=box_hd,
            depth_roi_ratio=roi_ratio,
            min_valid_depth=min_d,
            max_valid_depth=max_d,
        )

        self.tracker = TargetTracker(
            confirmation_frames=conf_frames,
            tracking_window_sec=track_win,
            box_half_size=box_hd,
            approach_standoff=approach_dist,
        )

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publishers
        self.detections_pub = self.create_publisher(Detection2DArray, '/dog_vision/detections', 10)
        self.target_pose_pub = self.create_publisher(PoseStamped, '/dog_vision/target_pose', 10)
        self.approach_pose_pub = self.create_publisher(PoseStamped, '/dog_vision/approach_pose', 10)
        self.confirmed_pub = self.create_publisher(Bool, '/dog_vision/target_confirmed', 10)
        self.debug_img_pub = self.create_publisher(Image, '/dog_vision/debug_image', 10)

        # Subscribers
        self.latest_depth_img: Optional[np.ndarray] = None
        self.latest_camera_info: Optional[CameraInfo] = None
        self.latest_grid: Optional[OccupancyGrid] = None

        color_top = self.get_parameter('color_topic').value
        depth_top = self.get_parameter('depth_topic').value
        info_top = self.get_parameter('info_topic').value
        map_top = self.get_parameter('map_topic').value

        self.create_subscription(Image, color_top, self.on_color_image, 10)
        self.create_subscription(Image, depth_top, self.on_depth_image, 10)
        self.create_subscription(CameraInfo, info_top, self.on_camera_info, 10)

        grid_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(OccupancyGrid, map_top, self.on_map, grid_qos)

        self.get_logger().info(
            f"DogVisionNode initialized: engine='{self.model_type}' (YOLO ready: {self.yolo_detector.is_ready()}), "
            f"target='{self.get_parameter('target_class').value}'"
        )

    def on_depth_image(self, msg: Image):
        try:
            self.latest_depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f"Failed to decode depth image: {e}")

    def on_camera_info(self, msg: CameraInfo):
        self.latest_camera_info = msg

    def on_map(self, msg: OccupancyGrid):
        self.latest_grid = msg

    def on_color_image(self, msg: Image):
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f"Failed to decode color image: {e}")
            return

        # 1. Detection
        detections: List[DetectionBox] = []
        engine_used = "HSV"
        if self.model_type == 'yolo' and self.yolo_detector.is_ready():
            detections = self.yolo_detector.detect(bgr)
            engine_used = "YOLO"
        else:
            detections = self.hsv_detector.detect(bgr)
            engine_used = "HSV"

        # 2. Filtering
        valid_boxes = []
        for box in detections:
            filtered = self.target_filter.validate(box, bgr)
            if filtered is not None:
                valid_boxes.append(filtered)

        # Publish Detection2DArray
        det_array = Detection2DArray()
        det_array.header = msg.header
        for b in valid_boxes:
            d2 = Detection2D()
            d2.header = msg.header
            d2.bbox.center.position.x = float(b.center[0])
            d2.bbox.center.position.y = float(b.center[1])
            d2.bbox.size_x = float(b.width)
            d2.bbox.size_y = float(b.height)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = b.class_name
            hyp.hypothesis.score = float(b.confidence)
            d2.results.append(hyp)
            det_array.detections.append(d2)
        self.detections_pub.publish(det_array)

        # 3. 3D Localization & Tracking
        confirmed_this_frame = False
        target_pose_map = None
        dx, dy, err = (0.0, 0.0, 0.0)

        if valid_boxes and self.latest_depth_img is not None and self.latest_camera_info is not None:
            # Pick primary target box (largest or highest confidence)
            best_box = max(valid_boxes, key=lambda b: b.width * b.height)
            pose_map, surf_depth, valid_cnt = self.localizer.localize_in_map(
                best_box, self.latest_depth_img, self.latest_camera_info, self.tf_buffer
            )

            if pose_map is not None:
                target_pose_map = pose_map
                self.target_pose_pub.publish(pose_map)
                confirmed_this_frame = self.tracker.update(
                    pose_map, surf_depth, valid_cnt, best_box.orange_ratio
                )
                dx, dy, err = self.tracker.get_ground_truth_error()

                # If confirmed, calculate safe approach pose
                if (confirmed_this_frame or self.tracker.is_confirmed) and self.latest_grid is not None:
                    try:
                        # Current robot pose
                        t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
                        rx = t.transform.translation.x
                        ry = t.transform.translation.y
                        ryaw = 0.0
                        approach_pose = self.tracker.compute_safe_approach_pose(
                            (rx, ry, ryaw), self.latest_grid
                        )
                        if approach_pose is not None:
                            ax, ay, ayaw = approach_pose
                            app_msg = PoseStamped()
                            app_msg.header.stamp = self.get_clock().now().to_msg()
                            app_msg.header.frame_id = 'map'
                            app_msg.pose.position.x = float(ax)
                            app_msg.pose.position.y = float(ay)
                            app_msg.pose.position.z = 0.0
                            app_msg.pose.orientation.z = math.sin(ayaw * 0.5)
                            app_msg.pose.orientation.w = math.cos(ayaw * 0.5)
                            self.approach_pose_pub.publish(app_msg)
                    except Exception as e:
                        self.get_logger().debug(f"Robot lookup for approach pose failed: {e}")

        # Publish confirmed status
        bool_msg = Bool()
        bool_msg.data = self.tracker.is_confirmed
        self.confirmed_pub.publish(bool_msg)

        # 4. Debug Image Visualization
        debug_img = bgr.copy()
        for b in valid_boxes:
            cv2.rectangle(debug_img, (b.xmin, b.ymin), (b.xmax, b.ymax), (0, 165, 255), 2)
            label = f"{engine_used}:{b.class_name} {b.confidence:.2f} (org:{b.orange_ratio:.2f})"
            cv2.putText(debug_img, label, (b.xmin, max(20, b.ymin - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

        status_text = f"Status: {'CONFIRMED' if self.tracker.is_confirmed else 'SCANNING'} ({len(self.tracker.observations)}/{self.tracker.confirmation_frames})"
        cv2.putText(debug_img, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if self.tracker.is_confirmed else (0, 255, 255), 2)

        if target_pose_map is not None:
            pos = target_pose_map.pose.position
            coord_text = f"Est 3D Map: ({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f}) Error: {err:.2f}m"
            cv2.putText(debug_img, coord_text, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        try:
            debug_msg = numpy_to_imgmsg(debug_img, encoding='bgr8', header=msg.header)
            self.debug_img_pub.publish(debug_msg)
        except Exception as e:
            self.get_logger().warn(f"Failed to publish debug image: {e}")


def main():
    rclpy.init()
    node = DogVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
