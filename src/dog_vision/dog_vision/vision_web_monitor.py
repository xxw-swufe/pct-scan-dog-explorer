#!/usr/bin/env python3
"""Lightweight ROS 2 Web Monitor for Vision Detection and 3D Localization.

Serves an interactive Web UI on port 8080 with:
1. Live MJPEG video stream of annotated camera detection feed.
2. Real-time JSON telemetry (target status, 3D coordinates, distance, confidence).
Zero external web framework dependencies (uses Python standard library http.server).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import threading
import time
from typing import Optional

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from vision_msgs.msg import Detection2DArray


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>机器狗视觉搜寻与三维定位实时监控</title>
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --bg-card: #334155;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-green: #22c55e;
            --accent-orange: #f97316;
            --accent-blue: #38bdf8;
            --accent-red: #ef4444;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }
        header {
            background: var(--bg-secondary);
            padding: 1rem 2rem;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        header h1 {
            font-size: 1.25rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }
        .badge {
            font-size: 0.8rem;
            padding: 0.25rem 0.6rem;
            border-radius: 9999px;
            font-weight: 600;
            background: var(--bg-card);
        }
        .badge.active { background: rgba(34, 197, 94, 0.2); color: var(--accent-green); border: 1px solid var(--accent-green); }
        .badge.locked { background: rgba(249, 115, 22, 0.2); color: var(--accent-orange); border: 1px solid var(--accent-orange); }
        
        main {
            flex: 1;
            padding: 1.5rem 2rem;
            display: grid;
            grid-template-columns: 1fr 360px;
            gap: 1.5rem;
            max-width: 1600px;
            width: 100%;
            margin: 0 auto;
        }
        @media (max-width: 1024px) {
            main { grid-template-columns: 1fr; }
        }
        .video-panel {
            background: var(--bg-secondary);
            border-radius: 12px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }
        .panel-header {
            padding: 0.75rem 1.25rem;
            background: rgba(0,0,0,0.2);
            font-size: 0.9rem;
            color: var(--text-secondary);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .video-container {
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #000;
            min-height: 480px;
            position: relative;
        }
        .video-container img {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
            display: block;
        }
        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }
        .card {
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 1.25rem;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .card h2 {
            font-size: 0.95rem;
            color: var(--text-secondary);
            margin-bottom: 1rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .stat-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.8rem;
        }
        .stat-item {
            background: var(--bg-card);
            padding: 0.75rem;
            border-radius: 8px;
        }
        .stat-label {
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-bottom: 0.25rem;
        }
        .stat-value {
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--text-primary);
        }
        .stat-item.full-width {
            grid-column: span 2;
        }
        .status-box {
            padding: 1rem;
            border-radius: 8px;
            font-weight: 600;
            text-align: center;
            margin-bottom: 0.8rem;
        }
        .status-box.scanning {
            background: rgba(56, 189, 248, 0.15);
            color: var(--accent-blue);
            border: 1px solid var(--accent-blue);
        }
        .status-box.confirmed {
            background: rgba(34, 197, 94, 0.2);
            color: var(--accent-green);
            border: 1px solid var(--accent-green);
        }
        .pulse-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--accent-green);
            margin-right: 6px;
            animation: pulse 1.5s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }
            70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(34, 197, 94, 0); }
            100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
        }
    </style>
</head>
<body>
    <header>
        <h1>🐕 机器狗视觉搜索与三维定位监控面板</h1>
        <div style="display: flex; gap: 0.5rem; align-items: center;">
            <span class="badge active"><span class="pulse-dot"></span>系统在线 (ONLINE)</span>
            <span class="badge" id="sourceBadge">雷视融合</span>
        </div>
    </header>

    <main>
        <section class="video-panel">
            <div class="panel-header">
                <span>实时机载前相机视觉识别画面 (/dog_vision/debug_image)</span>
                <span id="fpsCounter">-- FPS</span>
            </div>
            <div class="video-container">
                <img id="liveStream" src="/stream" alt="Live Camera Stream">
            </div>
        </section>

        <aside class="sidebar">
            <div class="card">
                <h2>当前识别状态 (Target Status)</h2>
                <div class="status-box scanning" id="statusBanner">
                    🔍 正在全景搜寻目标...
                </div>
                <div class="stat-grid">
                    <div class="stat-item">
                        <div class="stat-label">目标类别</div>
                        <div class="stat-value" id="targetClass">--</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">识别置信度</div>
                        <div class="stat-value" id="confidence">--</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">连续确认帧</div>
                        <div class="stat-value" id="confirmFrames">--</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">激光测距 (深度)</div>
                        <div class="stat-value" id="distance" style="color: var(--accent-blue);">--</div>
                    </div>
                </div>
            </div>

            <div class="card">
                <h2>空间三维坐标 (3D Position in Map)</h2>
                <div class="stat-grid">
                    <div class="stat-item">
                        <div class="stat-label">X 坐标 (前向)</div>
                        <div class="stat-value" id="coordX">--</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Y 坐标 (横向)</div>
                        <div class="stat-value" id="coordY">--</div>
                    </div>
                    <div class="stat-item full-width">
                        <div class="stat-label">Z 坐标 (离地高)</div>
                        <div class="stat-value" id="coordZ">--</div>
                    </div>
                </div>
            </div>

            <div class="card">
                <h2>硬件与网络链路 (Hardware Link)</h2>
                <div class="stat-grid">
                    <div class="stat-item">
                        <div class="stat-label">前向相机</div>
                        <div class="stat-value" style="font-size:0.9rem; color:var(--accent-green);">1080p RTSP</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">激光雷达</div>
                        <div class="stat-value" style="font-size:0.9rem; color:var(--accent-green);">MID-360 10Hz</div>
                    </div>
                    <div class="stat-item full-width">
                        <div class="stat-label">底盘物理安全门控</div>
                        <div class="stat-value" style="font-size:0.9rem; color:var(--accent-orange);">LOCKED (静止锁定)</div>
                    </div>
                </div>
            </div>
        </aside>
    </main>

    <script>
        async function updateStatus() {
            try {
                const res = await fetch('/api/status');
                if (!res.ok) return;
                const data = await res.json();

                const banner = document.getElementById('statusBanner');
                if (data.is_confirmed) {
                    banner.className = 'status-box confirmed';
                    banner.innerHTML = '🎯 目标已锁定并确认！(TARGET LOCKED)';
                } else if (data.has_detection) {
                    banner.className = 'status-box scanning';
                    banner.innerHTML = '⚡ 发现疑似目标，多帧确认中...';
                } else {
                    banner.className = 'status-box scanning';
                    banner.innerHTML = '🔍 正在全景搜寻目标...';
                }

                document.getElementById('targetClass').textContent = data.target_class || '--';
                document.getElementById('confidence').textContent = data.confidence ? (data.confidence * 100).toFixed(1) + '%' : '--';
                document.getElementById('confirmFrames').textContent = data.confirm_frames || '0';
                document.getElementById('distance').textContent = data.distance ? data.distance.toFixed(2) + ' m' : '--';

                document.getElementById('coordX').textContent = data.pos_x !== null ? data.pos_x.toFixed(2) + ' m' : '--';
                document.getElementById('coordY').textContent = data.pos_y !== null ? data.pos_y.toFixed(2) + ' m' : '--';
                document.getElementById('coordZ').textContent = data.pos_z !== null ? data.pos_z.toFixed(2) + ' m' : '--';

                if (data.fps) {
                    document.getElementById('fpsCounter').textContent = data.fps.toFixed(1) + ' FPS';
                }
            } catch (err) {
                console.debug('Polling failed:', err);
            }
        }
        setInterval(updateStatus, 300);
        updateStatus();
    </script>
</body>
</html>
"""


class SharedMonitorState:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame_condition = threading.Condition()
        self.latest_jpeg: Optional[bytes] = None
        self.is_confirmed: bool = False
        self.has_detection: bool = False
        self.target_class: str = "--"
        self.confidence: float = 0.0
        self.confirm_frames: int = 0
        self.distance: Optional[float] = None
        self.pos_x: Optional[float] = None
        self.pos_y: Optional[float] = None
        self.pos_z: Optional[float] = None
        self.fps: float = 0.0
        self.last_frame_time: float = time.time()


shared_state = SharedMonitorState()


class MonitorHttpHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silence HTTP access logs to keep terminal output clean
        pass

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
        elif self.path == '/api/status':
            with shared_state.lock:
                status_dict = {
                    'is_confirmed': shared_state.is_confirmed,
                    'has_detection': shared_state.has_detection,
                    'target_class': shared_state.target_class,
                    'confidence': shared_state.confidence,
                    'confirm_frames': shared_state.confirm_frames,
                    'distance': shared_state.distance,
                    'pos_x': shared_state.pos_x,
                    'pos_y': shared_state.pos_y,
                    'pos_z': shared_state.pos_z,
                    'fps': shared_state.fps,
                }
            payload = json.dumps(status_dict).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.end_headers()

            while True:
                with shared_state.frame_condition:
                    shared_state.frame_condition.wait(timeout=1.0)
                    jpeg_bytes = shared_state.latest_jpeg

                if jpeg_bytes is None:
                    continue

                try:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode('ascii'))
                    self.wfile.write(jpeg_bytes)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
        else:
            self.send_response(404)
            self.end_headers()


class VisionWebMonitor(Node):
    def __init__(self):
        super().__init__('vision_web_monitor')

        self.declare_parameter('port', 8080)
        self.declare_parameter('image_topic', '/dog_vision/debug_image')
        self.declare_parameter('detections_topic', '/dog_vision/detections')
        self.declare_parameter('target_pose_topic', '/dog_vision/target_pose')
        self.declare_parameter('confirmed_topic', '/dog_vision/target_confirmed')

        port = self.get_parameter('port').value
        img_topic = self.get_parameter('image_topic').value
        det_topic = self.get_parameter('detections_topic').value
        pose_topic = self.get_parameter('target_pose_topic').value
        conf_topic = self.get_parameter('confirmed_topic').value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.fps_timer = time.time()

        # Subscribers
        self.create_subscription(Image, img_topic, self.on_image, 10)
        self.create_subscription(Detection2DArray, det_topic, self.on_detections, 10)
        self.create_subscription(PoseStamped, pose_topic, self.on_pose, 10)
        self.create_subscription(Bool, conf_topic, self.on_confirmed, 10)

        # Start HTTP server
        self.server = ThreadingHTTPServer(('0.0.0.0', port), MonitorHttpHandler)
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()

        self.get_logger().info(
            f"VisionWebMonitor running! Access UI at http://0.0.0.0:{port} (monitoring {img_topic})"
        )

    def on_image(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            # Downscale slightly for smooth network streaming
            h, w = cv_img.shape[:2]
            if w > 1280:
                cv_img = cv2.resize(cv_img, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_LINEAR)
            
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            _, enc = cv2.imencode('.jpg', cv_img, encode_param)
            jpeg_bytes = enc.tobytes()

            now = time.time()
            self.frame_count += 1
            if now - self.fps_timer >= 1.0:
                fps = float(self.frame_count) / (now - self.fps_timer)
                self.frame_count = 0
                self.fps_timer = now
            else:
                fps = shared_state.fps

            with shared_state.frame_condition:
                shared_state.latest_jpeg = jpeg_bytes
                shared_state.fps = fps
                shared_state.frame_condition.notify_all()

        except Exception as e:
            self.get_logger().warn(f"Failed to encode debug image: {e}")

    def on_detections(self, msg: Detection2DArray):
        with shared_state.lock:
            if len(msg.detections) > 0:
                d = msg.detections[0]
                shared_state.has_detection = True
                if len(d.results) > 0:
                    shared_state.target_class = d.results[0].hypothesis.class_id
                    shared_state.confidence = float(d.results[0].hypothesis.score)
            else:
                shared_state.has_detection = False
                shared_state.confidence = 0.0

    def on_pose(self, msg: PoseStamped):
        with shared_state.lock:
            pos = msg.pose.position
            shared_state.pos_x = float(pos.x)
            shared_state.pos_y = float(pos.y)
            shared_state.pos_z = float(pos.z)
            shared_state.distance = math.sqrt(pos.x ** 2 + pos.y ** 2 + pos.z ** 2)

    def on_confirmed(self, msg: Bool):
        with shared_state.lock:
            shared_state.is_confirmed = bool(msg.data)

    def destroy_node(self):
        if hasattr(self, 'server') and self.server:
            self.server.shutdown()
            self.server.server_close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisionWebMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
