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
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy, ReliabilityPolicy
from tf2_ros import Buffer, TransformListener

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from nav_msgs.msg import OccupancyGrid

from dog_vision.depth_localizer import DepthLocalizer
from dog_vision.inference_backend import create_inference_backend
from dog_vision.lidar_camera_localizer import LidarCameraLocalizer, extract_xyz_from_pointcloud2
from dog_vision.target_filter import DetectionBox, TargetFilter
from dog_vision.target_tracker import TargetTracker


_cv_bridge = CvBridge()


def numpy_to_imgmsg(img: np.ndarray, encoding: str = 'bgr8', header=None) -> Image:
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


class YoloOnnxDetector:
    def __init__(self, model_path: str, min_conf: float = 0.60, backend_type: str = 'onnx'):
        self.model_path = model_path
        self.min_conf = min_conf
        self.backend = create_inference_backend(model_path, backend_type)
        self.input_shape = self.backend.input_shape

    def is_ready(self) -> bool:
        return self.backend.is_ready

    def detect(self, bgr_img: np.ndarray) -> List[DetectionBox]:
        if not self.is_ready():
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

        outputs = self.backend.forward(blob)
        if outputs is None:
            return []

        # YOLOv8 format: [1, 4 + num_classes, num_anchors]
        out = outputs[0] if len(outputs.shape) == 3 else outputs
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


class TrafficConeDetector:
    """Specialized detector for traffic cones with fluorescent orange and white reflective stripes."""

    def __init__(
        self,
        min_area: int = 350,
        min_aspect_ratio: float = 1.1,
        max_aspect_ratio: float = 3.8,
    ):
        self.min_area = min_area
        self.min_ar = min_aspect_ratio
        self.max_ar = max_aspect_ratio

    def detect(self, bgr_img: np.ndarray) -> List[DetectionBox]:
        orig_h, orig_w = bgr_img.shape[:2]
        scale = 1.0
        if orig_w > 960:
            scale = 960.0 / orig_w
            proc_w = 960
            proc_h = int(orig_h * scale)
            proc_img = cv2.resize(bgr_img, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
        else:
            proc_img = bgr_img

        hsv = cv2.cvtColor(proc_img, cv2.COLOR_BGR2HSV)
        # Dual-range orange/red mask
        m1 = cv2.inRange(hsv, np.array([0, 100, 70], dtype=np.uint8), np.array([18, 255, 255], dtype=np.uint8))
        m2 = cv2.inRange(hsv, np.array([170, 100, 70], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        orange_mask = cv2.bitwise_or(m1, m2)

        # Morphological vertical bridging across white reflective stripes (scaled kernel)
        kw = max(3, int(round(7 * scale)))
        kh = max(25, int(round(50 * scale)))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        bridged_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kernel_v)

        contours, _ = cv2.findContours(bridged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        h, w = proc_img.shape[:2]
        effective_min_area = self.min_area * (scale * scale)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < effective_min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw > w * 0.90 or bh > h * 0.90:
                continue

            # Ground-plane constraint: Cones sit on the ground, so bottom must be in the lower/mid FOV
            if (y + bh) < h * 0.38:
                continue

            aspect_ratio = bh / float(bw) if bw > 0 else 0.0
            if not (self.min_ar <= aspect_ratio <= self.max_ar):
                continue

            # Cone geometry constraint: Ensure top is narrower than bottom base.
            # Real traffic cones have white reflective stripes and black rubber bases,
            # so bottom half orange pixels can be slightly lower than top half, but
            # must not be inverted or completely absent.
            mid_y = y + bh // 2
            top_half = bridged_mask[y:mid_y, x:x+bw]
            bot_half = bridged_mask[mid_y:y+bh, x:x+bw]
            top_pts = cv2.countNonZero(top_half)
            bot_pts = cv2.countNonZero(bot_half)
            if top_pts == 0 or bot_pts < top_pts * 0.30:
                continue

            # Verify pattern in crop
            crop_hsv = hsv[y:y+bh, x:x+bw]
            c_m1 = cv2.inRange(crop_hsv, np.array([0, 100, 70]), np.array([18, 255, 255]))
            c_m2 = cv2.inRange(crop_hsv, np.array([170, 100, 70]), np.array([180, 255, 255]))
            c_orange = cv2.bitwise_or(c_m1, c_m2)
            c_white = (crop_hsv[:, :, 1] < 80) & (crop_hsv[:, :, 2] > 140)

            total_pts = float(bw * bh)
            if total_pts == 0:
                continue

            o_ratio = cv2.countNonZero(c_orange) / total_pts
            w_ratio = np.sum(c_white) / total_pts

            if o_ratio < 0.15 or (o_ratio + w_ratio) < 0.35:
                continue

            conf = min(0.98, max(0.70, 0.60 + (o_ratio + w_ratio) * 0.40))
            # Map coordinates back to original image space
            orig_xmin = int(round(x / scale))
            orig_ymin = int(round(y / scale))
            orig_xmax = int(round((x + bw) / scale))
            orig_ymax = int(round((y + bh) / scale))

            detections.append(DetectionBox(
                xmin=max(0, min(orig_xmin, orig_w - 1)),
                ymin=max(0, min(orig_ymin, orig_h - 1)),
                xmax=max(orig_xmin + 1, min(orig_xmax, orig_w)),
                ymax=max(orig_ymin + 1, min(orig_ymax, orig_h)),
                confidence=conf, class_name="traffic_cone", orange_ratio=o_ratio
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
        self.declare_parameter('backend_type', 'onnx')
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

        # Depth source: 'rgbd' or 'lidar'
        self.declare_parameter('depth_source', 'rgbd')
        self.declare_parameter('lidar_topic', '/livox/lidar')
        self.declare_parameter('lidar_delta_x', 0.26)
        self.declare_parameter('lidar_delta_y', 0.00)
        self.declare_parameter('lidar_delta_z', -0.12)
        self.declare_parameter('camera_pitch_deg', 0.0)
        self.declare_parameter('lidar_min_points', 5)

        # Read params
        self.model_type = self.get_parameter('model_type').value
        model_path = self.get_parameter('model_path').value
        backend_type = self.get_parameter('backend_type').value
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

        self.depth_source = self.get_parameter('depth_source').value
        lidar_top = self.get_parameter('lidar_topic').value
        delta_x = self.get_parameter('lidar_delta_x').value
        delta_y = self.get_parameter('lidar_delta_y').value
        delta_z = self.get_parameter('lidar_delta_z').value
        pitch_deg = self.get_parameter('camera_pitch_deg').value
        min_pts = self.get_parameter('lidar_min_points').value

        # Resolve model path
        if not model_path:
            try:
                from ament_index_python.packages import get_package_share_directory
                share_dir = get_package_share_directory('dog_vision')
                cand = os.path.join(share_dir, 'models', 'orange_box_yolov8n.onnx')
                if os.path.exists(cand):
                    model_path = cand
            except Exception:
                pass

        if not model_path:
            default_pkg_model = Path(__file__).resolve().parents[1] / 'models' / 'orange_box_yolov8n.onnx'
            if default_pkg_model.exists():
                model_path = str(default_pkg_model)
            else:
                model_path = '/ws/install/dog_vision/share/dog_vision/models/orange_box_yolov8n.onnx'

        # Initialize detector engines
        self.yolo_detector = YoloOnnxDetector(model_path, min_conf=min_conf, backend_type=backend_type)
        self.hsv_detector = HsvColorDetector(
            hsv_h_min=h_min, hsv_h_max=h_max,
            hsv_s_min=s_min, hsv_s_max=s_max,
            hsv_v_min=v_min, hsv_v_max=v_max,
        )
        self.cone_detector = TrafficConeDetector()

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

        self.lidar_localizer = LidarCameraLocalizer(
            fx=790.0, fy=790.0, cx=960.0, cy=540.0,
            delta_x=delta_x, delta_y=delta_y, delta_z=delta_z,
            pitch_deg=pitch_deg, box_half_depth=box_hd,
            roi_ratio=roi_ratio, min_valid_depth=min_d,
            max_valid_depth=max_d, min_points=min_pts,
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

        image_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publishers
        self.detections_pub = self.create_publisher(Detection2DArray, '/dog_vision/detections', 10)
        self.target_pose_pub = self.create_publisher(PoseStamped, '/dog_vision/target_pose', 10)
        self.approach_pose_pub = self.create_publisher(PoseStamped, '/dog_vision/approach_pose', 10)
        self.confirmed_pub = self.create_publisher(Bool, '/dog_vision/target_confirmed', 10)
        self.debug_img_pub = self.create_publisher(Image, '/dog_vision/debug_image', image_qos)

        # Subscribers
        self.latest_depth_img: Optional[np.ndarray] = None
        self.latest_camera_info: Optional[CameraInfo] = None
        self.latest_grid: Optional[OccupancyGrid] = None
        self.latest_lidar_points: Optional[np.ndarray] = None

        color_top = self.get_parameter('color_topic').value
        depth_top = self.get_parameter('depth_topic').value
        info_top = self.get_parameter('info_topic').value
        map_top = self.get_parameter('map_topic').value

        self.create_subscription(Image, color_top, self.on_color_image, image_qos)
        if self.depth_source == 'lidar':
            self.create_subscription(PointCloud2, lidar_top, self.on_lidar_cloud, 10)
            self.get_logger().info(f"Depth source: LiDAR ({lidar_top})")
        else:
            self.create_subscription(Image, depth_top, self.on_depth_image, 10)
            self.get_logger().info(f"Depth source: RGB-D ({depth_top})")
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

    def on_lidar_cloud(self, msg: PointCloud2):
        try:
            self.latest_lidar_points = extract_xyz_from_pointcloud2(msg)
        except Exception as e:
            self.get_logger().warn(f"Failed to parse lidar pointcloud: {e}")

    def on_camera_info(self, msg: CameraInfo):
        self.latest_camera_info = msg
        if hasattr(self, 'lidar_localizer'):
            self.lidar_localizer.update_camera_info(msg)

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
        target_cls = self.get_parameter('target_class').value

        if target_cls == 'traffic_cone':
            detections = self.cone_detector.detect(bgr)
            engine_used = "ConePattern"
        elif self.model_type == 'yolo' and self.yolo_detector.is_ready():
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

        if valid_boxes:
            best_box = max(valid_boxes, key=lambda b: b.width * b.height)
            pose_map = None
            surf_depth = 0.0
            valid_cnt = 0

            if self.depth_source == 'lidar' and self.latest_lidar_points is not None:
                pose_map, cluster_pts, surf_depth, valid_cnt = self.lidar_localizer.localize_box(
                    best_box,
                    self.latest_lidar_points,
                    tf_buffer=self.tf_buffer,
                    target_frame=self.get_parameter('global_frame').value,
                    img_w=bgr.shape[1],
                    img_h=bgr.shape[0],
                )
            elif self.depth_source == 'rgbd' and self.latest_depth_img is not None and self.latest_camera_info is not None:
                pose_map, surf_depth, valid_cnt = self.localizer.localize_in_map(
                    best_box, self.latest_depth_img, self.latest_camera_info, self.tf_buffer,
                    target_frame=self.get_parameter('global_frame').value
                )

            # Fallback to monocular pinhole geometric estimation if depth sensor has no return
            if pose_map is None and best_box.height > 10:
                img_h, img_w = bgr.shape[:2]
                fx = 0.8 * img_w
                fy = 0.8 * img_w
                cx = img_w / 2.0
                cy = img_h / 2.0
                if self.latest_camera_info is not None and len(self.latest_camera_info.k) >= 6:
                    if self.latest_camera_info.k[0] > 0:
                        fx = self.latest_camera_info.k[0]
                        fy = self.latest_camera_info.k[4]
                        cx = self.latest_camera_info.k[2]
                        cy = self.latest_camera_info.k[5]
                nominal_cone_h = 0.45  # Standard 45cm traffic cone
                est_z = max(0.3, min(15.0, (fy * nominal_cone_h) / float(best_box.height)))
                est_x = ((best_box.center[0] - cx) * est_z) / fx
                est_y = ((best_box.center[1] - cy) * est_z) / fy

                opt_frame = self.get_parameter('optical_frame').value
                pose_opt = PoseStamped()
                pose_opt.header.stamp = msg.header.stamp
                pose_opt.header.frame_id = opt_frame
                pose_opt.pose.position.x = float(est_x)
                pose_opt.pose.position.y = float(est_y)
                pose_opt.pose.position.z = float(est_z)
                pose_opt.pose.orientation.w = 1.0

                try:
                    t_frame = self.get_parameter('global_frame').value
                    if self.tf_buffer.can_transform(t_frame, opt_frame, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=0.05)):
                        pose_map = self.tf_buffer.transform(pose_opt, t_frame)
                    else:
                        pose_map = pose_opt
                except Exception:
                    pose_map = pose_opt

                surf_depth = est_z
                valid_cnt = 1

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
            box_color = (0, 255, 0) if self.tracker.is_confirmed else (0, 215, 255)
            cv2.rectangle(debug_img, (b.xmin, b.ymin), (b.xmax, b.ymax), box_color, 3)
            label = f"{b.class_name} {b.confidence*100:.0f}%"
            if surf_depth > 0:
                label += f" | {surf_depth:.2f}m"
            cv2.putText(debug_img, label, (b.xmin, max(25, b.ymin - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, box_color, 2)

        status_text = f"Status: {'CONFIRMED' if self.tracker.is_confirmed else 'SCANNING'} ({len(self.tracker.observations)}/{self.tracker.confirmation_frames})"
        cv2.putText(debug_img, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if self.tracker.is_confirmed else (0, 255, 255), 2)

        if target_pose_map is not None:
            pos = target_pose_map.pose.position
            coord_text = f"Est 3D Map: ({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f}) Error: {err:.2f}m"
            cv2.putText(debug_img, coord_text, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug_img, encoding='bgr8')
            debug_msg.header = msg.header
            self.debug_img_pub.publish(debug_msg)
        except Exception as e:
            self.get_logger().warn(f"Failed to publish debug image: {e}")


def main():
    rclpy.init()
    node = DogVisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
