#!/usr/bin/env python3
"""Lightweight ROS 2 Web Monitor for Vision Detection, 3D Localization, LiDAR Obstacle Avoidance & DWA Control.

Serves an interactive Web UI on port 8088 (or configured port) with:
1. Live camera annotated detection feed.
2. Real-time JSON telemetry (target status, 3D coordinates, distance, confidence).
3. 3D LiDAR (Livox Mid-360) voxel obstacle extraction & DWA (Dynamic Window Approach) detour planner.
4. Complete Wanwei ZSL-1 quadruped robot control (Stand, Lie, Rotate, Translate, Stop).
5. Release / Re-acquire controller authority (handing control back to handheld remote).
6. Closed-loop autonomous cone exploration & obstacle detour docking system.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gc
import json
import math
import os
import sys
import threading
import time
from typing import Optional, Tuple

import numpy as np

# ---------------------------------------------------------
# Wanwei / Zsibot ZSL-1 Robot Controller Wrapper (Thread-Safe)
# ---------------------------------------------------------
class WanweiDogController:
    """Thread-safe controller for Wanwei ZSL-1 quadruped robot."""
    def __init__(self):
        self._lock = threading.Lock()
        self._app = None
        self._is_connected = False

    def connect(self) -> bool:
        with self._lock:
            if self._app is not None:
                return True
            try:
                _sdk_path = '/ws/src/zsibot_sdk/lib/zsl-1/aarch64'
                if not os.path.exists(_sdk_path):
                    _sdk_path = '/home/firefly/project/zsibot_sdk-0.2.6/lib/zsl-1/aarch64'
                if os.path.exists(_sdk_path) and _sdk_path not in sys.path:
                    sys.path.insert(0, _sdk_path)
                import mc_sdk_zsl_1_py
                self._app = mc_sdk_zsl_1_py.HighLevel()
                self._app.initRobot("192.168.168.19", 43988, "192.168.168.168")
                self._is_connected = True
                print("[WanweiDogController] Connected successfully to 192.168.168.168:43988")
                return True
            except Exception as e:
                print(f"[WanweiDogController] Connection failed: {e}")
                self._app = None
                self._is_connected = False
                return False

    def disconnect(self) -> bool:
        with self._lock:
            if self._app is not None:
                try:
                    self._app.move(0.0, 0.0, 0.0)
                except Exception:
                    pass
                self._app = None
                self._is_connected = False
                gc.collect()
                print("[WanweiDogController] Disconnected: released socket and handed control back to remote handset")
            return True

    def is_connected(self) -> bool:
        with self._lock:
            return self._is_connected and (self._app is not None)

    def stand_up(self) -> int:
        with self._lock:
            if self._app:
                return int(self._app.standUp())
            return -1

    def lie_down(self) -> int:
        with self._lock:
            if self._app:
                return int(self._app.lieDown())
            return -1

    def passive(self) -> int:
        with self._lock:
            if self._app:
                return int(self._app.passive())
            return -1

    def stop_motion(self) -> int:
        with self._lock:
            if self._app:
                return int(self._app.move(0.0, 0.0, 0.0))
            return -1

    def move(self, vx: float, vy: float, wz: float) -> int:
        with self._lock:
            if self._app:
                # Clamp velocities for safety
                vx_c = max(-0.25, min(0.25, float(vx)))
                vy_c = max(-0.25, min(0.25, float(vy)))
                wz_c = max(-0.45, min(0.45, float(wz)))
                return int(self._app.move(vx_c, vy_c, wz_c))
            return -1

    def get_status(self):
        with self._lock:
            if self._app:
                try:
                    return self._app.getBatteryPower(), self._app.getCurrentCtrlmode()
                except Exception:
                    return None, None
            return None, None


dog_controller = WanweiDogController()
dog_controller.connect()

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, Imu, PointCloud2
from std_msgs.msg import Bool
from vision_msgs.msg import Detection2DArray

from dog_vision.glass_fusion import GlassFusionManager
from dog_vision.local_dwa_planner import LocalDWAPlanner


def extract_xyz_from_pointcloud2(msg: PointCloud2) -> np.ndarray:
    """Extract Nx3 float32 numpy array (x, y, z) from sensor_msgs/PointCloud2."""
    if not msg.data:
        return np.empty((0, 3), dtype=np.float32)
    try:
        offsets = {f.name: f.offset for f in msg.fields if f.name in ('x', 'y', 'z')}
        if 'x' in offsets and 'y' in offsets and 'z' in offsets:
            ox, oy, oz = offsets['x'], offsets['y'], offsets['z']
            if ox == 0 and oy == 4 and oz == 8:
                dtype = np.dtype([
                    ('x', np.float32), ('y', np.float32), ('z', np.float32),
                    ('_rest', np.void(msg.point_step - 12))
                ]) if msg.point_step > 12 else np.dtype([
                    ('x', np.float32), ('y', np.float32), ('z', np.float32)
                ])
                arr = np.frombuffer(msg.data, dtype=dtype)
                pts = np.stack([arr['x'], arr['y'], arr['z']], axis=1)
                if not msg.is_dense:
                    pts = pts[np.isfinite(pts).all(axis=1)]
                return pts
    except Exception:
        pass
    return np.empty((0, 3), dtype=np.float32)


class AutoExplorer:
    """Closed-loop autonomous exploration and DWA obstacle detour docking state machine."""
    def __init__(self):
        self._running = False
        self._lock = threading.Lock()
        self.status_msg = "待机"
        self.dwa_planner = LocalDWAPlanner()
        self.glass_fusion = GlassFusionManager()
        self.target_ever_seen = False
        self.last_goal_x = 2.0
        self.last_goal_y = 0.0
        self.last_valid_dist = 2.0
        self.last_seen_time = 0.0

        # 360-degree Spin-Search & Frontier-Hop Exploration State
        self.spin_accum_yaw = 0.0       # Accumulated spin yaw angle in radians
        self.last_loop_time = time.time()
        self.is_frontier_hopping = False # True when moving toward a new open vantage point
        self.frontier_goal_x = 0.0
        self.frontier_goal_y = 0.0
        self.hop_start_time = 0.0
        self.hop_round = 0

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def start(self):
        with self._lock:
            self.dwa_planner.reset()
            self.target_ever_seen = False
            self.last_seen_time = 0.0
            self.spin_accum_yaw = 0.0
            self.last_loop_time = time.time()
            self.is_frontier_hopping = False
            self.hop_start_time = 0.0
            self.hop_round = 0
            self._running = True
            self.status_msg = "🚀 自主探索启动中..."

    def stop(self):
        with self._lock:
            self._running = False
            self.dwa_planner.reset()
            self.is_frontier_hopping = False
            self.spin_accum_yaw = 0.0
            self.status_msg = "⏸️ 自主探索已停止"
        dog_controller.stop_motion()

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _loop(self):
        while True:
            time.sleep(0.12)  # ~8Hz control loop
            try:
                with shared_state.lock:
                    has_det = shared_state.has_detection
                    dist = shared_state.distance
                    pos_x = shared_state.pos_x
                    pos_y = shared_state.pos_y
                    pos_z = shared_state.pos_z
                    cloud_pts = shared_state.latest_lidar_pts

                # 1. 评估玻璃视觉-雷达融合风险并合并至 2D 障碍物体素网格
                glass_eval = self.glass_fusion.evaluate(
                    cloud_pts, self.dwa_planner.lidar_pitch_rad, self.dwa_planner.floor_z
                )
                glass_pts = glass_eval['virtual_points']
                inject_pts = glass_pts if glass_eval['inject_to_dwa'] else None
                obstacle_pts = self.dwa_planner.extract_obstacle_points(cloud_pts, extra_obs_xy=inject_pts)

                glass_status_summary = {
                    'mode': glass_eval['mode'],
                    'stream_online': glass_eval['stream_online'],
                    'stream_age_s': glass_eval['stream_age_s'],
                    'last_frame_age_ms': glass_eval['last_frame_age_ms'],
                    'walls': glass_eval['walls'],
                    'filtered_count': glass_eval['filtered_count'],
                    'stale_stop': glass_eval['stale_stop'],
                    'seq': glass_eval['seq'],
                    'virtual_point_count': int(len(glass_pts)),
                    'inject_to_dwa': glass_eval['inject_to_dwa'],
                }

                if len(obstacle_pts) > 0:
                    front_mask = (obstacle_pts[:, 0] > 0.08) & (obstacle_pts[:, 0] < 1.8) & (np.abs(obstacle_pts[:, 1]) < 0.36)
                    cur_front_min = float(np.min(obstacle_pts[front_mask, 0])) if np.any(front_mask) else 99.0
                else:
                    cur_front_min = 99.0
                with shared_state.lock:
                    shared_state.min_front_obs_dist = cur_front_min
                    shared_state.glass_status = glass_status_summary

                if not self._running:
                    self.dwa_planner.last_cmd_vx = 0.0
                    self.dwa_planner.last_cmd_wz = 0.0
                    idle_dbg = self.dwa_planner.get_idle_debug_data(
                        obstacle_pts,
                        self.last_goal_x if self.target_ever_seen else None,
                        self.last_goal_y if self.target_ever_seen else None,
                        glass_obs_xy=glass_pts,
                    )
                    with shared_state.lock:
                        shared_state.planner_debug = idle_dbg
                    continue

                if not dog_controller.is_connected():
                    with self._lock:
                        self.status_msg = "⚠️ 控制权已释放，请先点击【重新接管】"
                    idle_dbg = self.dwa_planner.get_idle_debug_data(obstacle_pts, None, None, glass_obs_xy=glass_pts)
                    with shared_state.lock:
                        shared_state.planner_debug = idle_dbg
                    continue

                if glass_eval['stale_stop']:
                    dog_controller.stop_motion()
                    self.dwa_planner.last_cmd_vx = 0.0
                    self.dwa_planner.last_cmd_wz = 0.0
                    with self._lock:
                        self.status_msg = "🛡️ 玻璃检测流中断超时，安全悬停等待恢复..."
                    idle_dbg = self.dwa_planner.get_idle_debug_data(obstacle_pts, None, None, glass_obs_xy=glass_pts)
                    with shared_state.lock:
                        shared_state.planner_debug = idle_dbg
                    continue

                now = time.time()
                dt_loop = max(0.01, min(0.5, now - self.last_loop_time))
                self.last_loop_time = now

                # 估算当前偏航角速度 (优先使用 IMU 真实角速度)
                if (now - self.dwa_planner.last_imu_time) < 0.5:
                    gyro_wz = self.dwa_planner.latest_imu_wz
                else:
                    gyro_wz = self.dwa_planner.last_cmd_wz * 0.85

                valid_det = bool(has_det and (dist is not None) and (0.20 <= dist <= 12.0))
                if valid_det:
                    self.target_ever_seen = True
                    self.last_seen_time = now
                    self.last_valid_dist = float(dist)
                    self.last_goal_x = float(pos_z) if (pos_z is not None and 0.2 <= pos_z <= 12.0) else float(dist)
                    self.last_goal_y = float(-pos_x) if (pos_x is not None and abs(pos_x) <= 6.0) else 0.0

                    # 到达 0.80m 安全停靠距离（留出 10cm 步态减速余量），刹停并完成任务
                    if dist <= 0.80 or self.last_goal_x <= 0.78:
                        with self._lock:
                            self.status_msg = f"🎯 已成功停靠在路锥前方 {dist:.2f}m 处！"
                            self._running = False
                        dog_controller.stop_motion()
                        idle_dbg = self.dwa_planner.get_idle_debug_data(
                            obstacle_pts, self.last_goal_x, self.last_goal_y, glass_obs_xy=glass_pts
                        )
                        with shared_state.lock:
                            shared_state.planner_debug = idle_dbg
                        continue
                else:
                    # 近距防走过头停靠保护：
                    # 若刚才 (<1.8s 内) 已经正对路锥走到 <= 1.08m 的近距离，随后路锥贴脸移出相机下边缘，
                    # 判定为已抵达路锥跟前，立即刹停完成停靠，绝不继续往前冲或原地转圈！
                    if (
                        self.target_ever_seen
                        and (not self.dwa_planner.detour_active)
                        and (now - self.last_seen_time < 1.8)
                        and (self.last_valid_dist <= 1.08)
                        and (abs(self.last_goal_y) < 0.38)
                    ):
                        with self._lock:
                            self.status_msg = f"🎯 已抵达路锥跟前 (~0.70m，近距盲区锁定停靠)！"
                            self._running = False
                        dog_controller.stop_motion()
                        idle_dbg = self.dwa_planner.get_idle_debug_data(
                            obstacle_pts, self.last_goal_x, self.last_goal_y, glass_obs_xy=glass_pts
                        )
                        with shared_state.lock:
                            shared_state.planner_debug = idle_dbg
                        continue

                # 短时视觉保持（0.7s 内短暂闪烁丢帧视为仍在跟踪，避免立刻中断前进变成原地打转）
                recently_seen = valid_det or (self.target_ever_seen and (now - self.last_seen_time < 0.7))

                # 2. 如果当前看到路锥（或0.7s内刚看到），或者正在执行 DWA 绕障/超越通道阶段：
                #    优先执行奔向路锥与绕障控制！一旦看到路锥，立即重置探索换点状态
                if recently_seen or self.dwa_planner.detour_active:
                    self.is_frontier_hopping = False
                    self.spin_accum_yaw = 0.0

                    # 若处于短时丢帧保持期，扣除小狗前进步长更新目标相对坐标
                    if not valid_det and recently_seen:
                        self.last_goal_x = max(0.5, self.last_goal_x - self.dwa_planner.last_cmd_vx * 0.09)

                    vx, vy, wz, info = self.dwa_planner.plan(
                        self.last_goal_x,
                        self.last_goal_y,
                        obstacle_pts,
                        has_visual_target=recently_seen,
                        glass_obs_xy=glass_pts,
                    )

                    with shared_state.lock:
                        shared_state.min_front_obs_dist = info.get('min_front_dist', 99.0)
                        shared_state.is_detouring = info.get('is_detouring', False)
                        shared_state.dwa_status = info.get('status', 'normal')
                        shared_state.planner_debug = info.get('planner_debug', {})

                    status = info.get('status', 'normal')
                    min_f = info.get('min_front_dist', 99.0)

                    if status == 'continuous_turning_for_passage':
                        side_txt = "向左旋转" if wz > 0 else "向右旋转"
                        with self._lock:
                            self.status_msg = f"🔄 遇障持续寻径 ({side_txt}): 前方障碍 {min_f:.2f}m，持续旋转直至前方开阔..."
                        dog_controller.move(vx, 0.0, wz)
                    elif status == 'detouring_along_passage':
                        side_txt = "左侧通道" if self.dwa_planner.locked_detour_dir > 0 else "右侧通道"
                        mem_cnt = info.get('memory_count', 0)
                        obs_txt = f"{min_f:.2f}m" if min_f < 10.0 else "开阔"
                        with self._lock:
                            self.status_msg = f"🚀 沿{side_txt}绕障前行 (前方: {obs_txt}, 盲区记忆: {mem_cnt}点, vx={vx:.2f})..."
                        dog_controller.move(vx, 0.0, wz)
                    else:
                        with self._lock:
                            obs_txt = f"{min_f:.2f}m" if min_f < 10.0 else "空旷"
                            self.status_msg = f"🎯 畅通接近路锥 ({self.last_valid_dist:.2f}m，前方通道: {obs_txt})"
                        dog_controller.move(vx, 0.0, wz)

                elif self.is_frontier_hopping:
                    # 3. 阶段 2：轻量级开阔区位移换点探索（Frontier Hopping）
                    hop_elapsed = now - self.hop_start_time

                    eff_vx = self.dwa_planner.last_cmd_vx * self.dwa_planner.gait_vx_scale
                    dx_step = eff_vx * dt_loop
                    dtheta = gyro_wz * dt_loop
                    cos_t, sin_t = math.cos(dtheta), math.sin(dtheta)
                    gx_old = self.frontier_goal_x - dx_step
                    gy_old = self.frontier_goal_y
                    self.frontier_goal_x = gx_old * cos_t + gy_old * sin_t
                    self.frontier_goal_y = -gx_old * sin_t + gy_old * cos_t

                    rem_dist = math.hypot(self.frontier_goal_x, self.frontier_goal_y)

                    # 判断是否到达新探索点：剩余距离 < 0.45m 或探索超时 9.0s
                    if rem_dist <= 0.45 or hop_elapsed > 9.0:
                        self.is_frontier_hopping = False
                        self.spin_accum_yaw = 0.0
                        self.dwa_planner.reset()
                        dog_controller.stop_motion()
                        with self._lock:
                            self.status_msg = f"📍 到达新探索点 (第{self.hop_round}轮)，开始重新360°环视搜寻..."
                        idle_dbg = self.dwa_planner.get_idle_debug_data(obstacle_pts, None, None, glass_obs_xy=glass_pts)
                        with shared_state.lock:
                            shared_state.planner_debug = idle_dbg
                    else:
                        # 沿开阔点运行 DWA 避障导航
                        vx, vy, wz, info = self.dwa_planner.plan(
                            self.frontier_goal_x,
                            self.frontier_goal_y,
                            obstacle_pts,
                            has_visual_target=False,
                            glass_obs_xy=glass_pts,
                        )
                        with shared_state.lock:
                            shared_state.min_front_obs_dist = info.get('min_front_dist', 99.0)
                            shared_state.is_detouring = info.get('is_detouring', False)
                            shared_state.dwa_status = 'frontier_hopping'
                            shared_state.planner_debug = info.get('planner_debug', {})

                        with self._lock:
                            self.status_msg = f"🏃 换点探索中 (第{self.hop_round}轮): 走向开阔地 (余{rem_dist:.1f}m, vx={vx:.2f})..."
                        dog_controller.move(vx, 0.0, wz)

                else:
                    # 4. 阶段 1：原地 360° 环视搜寻（Spin Search）
                    self.spin_accum_yaw += abs(gyro_wz) * dt_loop
                    deg_spun = math.degrees(self.spin_accum_yaw)

                    idle_dbg = self.dwa_planner.get_idle_debug_data(obstacle_pts, None, None, glass_obs_xy=glass_pts)
                    idle_dbg['spin_deg'] = round(deg_spun, 1)
                    with shared_state.lock:
                        shared_state.planner_debug = idle_dbg

                    # 判断是否已经转满一圈 360 度 (约 6.28 rad)
                    if self.spin_accum_yaw >= 2.0 * math.pi:
                        # 挑选周围最开阔的通路 (1.5m ~ 2.0m)
                        gx, gy = self.dwa_planner.find_most_open_passage(obstacle_pts, target_dist=1.8)
                        self.frontier_goal_x = gx
                        self.frontier_goal_y = gy
                        self.is_frontier_hopping = True
                        self.hop_start_time = now
                        self.hop_round += 1
                        self.dwa_planner.reset()
                        with self._lock:
                            self.status_msg = f"🧭 已完成360°环视未见路锥，自动选取开阔通路 ({gx:.1f}m, {gy:.1f}m) 换点探索..."
                        dog_controller.move(0.0, 0.0, 0.0)
                    else:
                        search_wz = 0.22
                        with self._lock:
                            self.status_msg = f"🔍 360°环视搜寻路锥中 ({deg_spun:.0f}°/360°)..."
                        self.dwa_planner.last_cmd_vx = 0.0
                        self.dwa_planner.last_cmd_wz = search_wz
                        dog_controller.move(0.0, 0.0, search_wz)

            except Exception as e:
                print(f"[AutoExplorer] Loop error: {e}")
                with self._lock:
                    self.status_msg = f"⚠️ 控制循环异常已恢复: {e}"


auto_explorer = AutoExplorer()


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>万为机器狗视觉搜寻与 DWA 激光雷达避障运控系统</title>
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
            --accent-purple: #c084fc;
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
            padding: 0.8rem 1.5rem;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        header h1 {
            font-size: 1.15rem;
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
        .badge.warning { background: rgba(245, 158, 11, 0.2); color: var(--accent-orange); border: 1px solid var(--accent-orange); }
        .badge.danger { background: rgba(239, 68, 68, 0.2); color: var(--accent-red); border: 1px solid var(--accent-red); }
        .badge.info { background: rgba(56, 189, 248, 0.2); color: var(--accent-blue); border: 1px solid var(--accent-blue); }
        
        main {
            flex: 1;
            padding: 1rem 1.5rem;
            display: grid;
            grid-template-columns: 1fr 390px;
            gap: 1.2rem;
            max-width: 1680px;
            margin: 0 auto;
            width: 100%;
        }
        @media (max-width: 1080px) {
            main { grid-template-columns: 1fr; }
        }
        
        .main-col {
            display: flex;
            flex-direction: column;
            gap: 1.2rem;
        }
        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 1.2rem;
        }
        .card {
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 1rem;
            border: 1px solid rgba(255,255,255,0.06);
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3);
        }
        .card h2 {
            font-size: 0.95rem;
            margin-bottom: 0.8rem;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .panel-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-weight: 600;
            color: var(--text-secondary);
            font-size: 0.9rem;
            margin-bottom: 0.6rem;
        }
        .video-container {
            background: #000;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.5);
            aspect-ratio: 16 / 9;
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .video-container img {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }
        .status-box {
            margin-top: 0.8rem;
            padding: 0.8rem 1rem;
            border-radius: 8px;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.6rem;
            font-size: 0.95rem;
            transition: all 0.3s ease;
        }
        .status-box.scanning {
            background: rgba(249, 115, 22, 0.15);
            border: 1px solid var(--accent-orange);
            color: var(--accent-orange);
        }
        .status-box.confirmed {
            background: rgba(34, 197, 94, 0.15);
            border: 1px solid var(--accent-green);
            color: var(--accent-green);
        }

        /* 规划雷盘与代价图 */
        .radar-box {
            position: relative;
            display: flex;
            flex-direction: column;
            align-items: center;
            background: #0b1120;
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.08);
            padding: 10px;
            overflow: hidden;
        }
        #plannerCanvas {
            background: #070d19;
            border-radius: 10px;
            box-shadow: inset 0 0 25px rgba(0,0,0,0.8);
            max-width: 100%;
            height: auto;
        }
        .radar-top-bar {
            width: 100%;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            padding: 0 4px;
        }
        .radar-legend {
            width: 100%;
            display: flex;
            flex-wrap: wrap;
            gap: 8px 12px;
            justify-content: center;
            margin-top: 10px;
            font-size: 0.75rem;
            color: var(--text-secondary);
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 5px;
        }
        .legend-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            display: inline-block;
        }

        /* 参数调参面板 */
        .param-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
            padding: 5px 8px;
            background: rgba(0,0,0,0.18);
            border-radius: 6px;
        }
        .param-info {
            display: flex;
            flex-direction: column;
            width: 150px;
        }
        .param-name {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-primary);
        }
        .param-code {
            font-size: 0.7rem;
            color: var(--text-secondary);
            font-family: monospace;
        }
        .param-slider-wrap {
            flex: 1;
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 0 10px;
        }
        .param-slider {
            flex: 1;
            height: 6px;
            border-radius: 3px;
            background: var(--bg-card);
            outline: none;
            -webkit-appearance: none;
            appearance: none;
            cursor: pointer;
        }
        .param-slider::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: var(--accent-blue);
            cursor: pointer;
            box-shadow: 0 0 5px rgba(56, 189, 248, 0.6);
        }
        .param-val {
            width: 52px;
            text-align: right;
            font-family: monospace;
            font-weight: 700;
            font-size: 0.85rem;
            color: var(--accent-blue);
        }

        /* 侧边栏小卡片 */
        .stat-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.6rem;
        }
        .stat-item {
            background: var(--bg-card);
            padding: 0.6rem;
            border-radius: 8px;
        }
        .stat-item.full-width {
            grid-column: span 2;
        }
        .stat-label {
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-bottom: 0.2rem;
        }
        .stat-value {
            font-size: 1.1rem;
            font-weight: 700;
            font-family: monospace;
            color: var(--accent-blue);
        }
        .coord-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.4rem;
            text-align: center;
        }
        .coord-box {
            background: rgba(0,0,0,0.2);
            padding: 0.4rem;
            border-radius: 6px;
        }
        .coord-val {
            font-family: monospace;
            font-weight: 700;
            color: var(--accent-green);
            font-size: 0.9rem;
        }

        .btn {
            padding: 0.55rem 0.75rem;
            border-radius: 8px;
            border: none;
            font-weight: 600;
            font-size: 0.85rem;
            cursor: pointer;
            transition: all 0.15s ease;
            user-select: none;
            touch-action: manipulation;
        }
        .btn:hover { opacity: 0.9; transform: translateY(-1px); }
        .btn:active { transform: translateY(1px); }
        .btn-green { background: #10b981; color: #fff; flex: 1; }
        .btn-orange { background: #f59e0b; color: #fff; flex: 1; }
        .btn-red { background: #ef4444; color: #fff; flex: 1; }
        .btn-ctrl { background: #334155; color: #f8fafc; font-size: 1.1rem; height: 42px; border: 1px solid rgba(255,255,255,0.1); }
        .btn-ctrl:hover { background: #475569; }
        .btn-ctrl:active { background: #0ea5e9; }
        .btn-stop { background: #b91c1c; }

        /* Toast 浮动提示 */
        #toast {
            position: fixed;
            bottom: 24px;
            right: 24px;
            background: #047857;
            color: #fff;
            padding: 10px 18px;
            border-radius: 8px;
            box-shadow: 0 10px 15px rgba(0,0,0,0.5);
            font-size: 0.9rem;
            font-weight: 600;
            opacity: 0;
            transform: translateY(15px);
            transition: all 0.25s ease;
            z-index: 9999;
            pointer-events: none;
        }
        #toast.show {
            opacity: 1;
            transform: translateY(0);
        }
    </style>
</head>
<body>
    <header>
        <h1>万为机器狗视觉搜寻与 DWA 避障运控系统</h1>
        <div style="display:flex; gap:0.5rem;">
            <span class="badge active" id="badgeCamera">前视视觉: 连通</span>
            <span class="badge active" id="badgeObstacle">雷达避障: 激活</span>
            <span class="badge info" id="badgeGlass">玻璃融合: 观测离线</span>
        </div>
    </header>

    <main>
        <!-- 左侧工作区：视觉画面 + 2D 规划与雷达代价图 -->
        <div class="main-col">
            <!-- 视觉相机面板 -->
            <section class="card" style="padding:0.9rem;">
                <div class="panel-header">
                    <span>实时机载前相机视觉识别画面 (/dog_vision/debug_image)</span>
                    <span id="fpsCounter" style="font-family: monospace; color: var(--accent-green);">-- FPS</span>
                </div>
                <div class="video-container">
                    <img id="liveStream" src="/stream" alt="Live Camera Stream">
                </div>

                <div class="status-box scanning" id="statusBanner">
                    🔍 正在全景搜寻目标...
                </div>

                <!-- DWA 自主探索运控反馈 -->
                <div id="exploreBanner" style="display:flex; align-items:center; gap:8px; padding:0.6rem 0.8rem; background:rgba(15, 23, 42, 0.7); border:1px solid #3b82f6; border-radius:8px; font-size:0.85rem; margin-top:0.6rem;">
                    <span style="font-weight:bold; color:#38bdf8;">🤖 DWA 运控状态:</span>
                    <span id="exploreStatusText" style="color:#f8fafc;">待机</span>
                </div>
            </section>

            <!-- 实时雷达代价图与局部规划器画布 -->
            <section class="card" style="padding:0.9rem;">
                <div class="panel-header">
                    <span>🗺️ 实时雷达局部规划与排斥代价图 (DWA Costmap & Local Planner)</span>
                    <div style="display:flex; gap:6px;">
                        <span class="badge info" id="badgePlannerMode">规划模式: 待机</span>
                        <span class="badge active" id="badgeCorridor">通道走廊: 畅通</span>
                    </div>
                </div>

                <div class="radar-box">
                    <canvas id="plannerCanvas" width="460" height="420"></canvas>
                    
                    <!-- 图例 (Legend) -->
                    <div class="radar-legend">
                        <div class="legend-item"><span class="legend-dot" style="background:#38bdf8;"></span><span>🐶 机身/航向</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:#22c55e;"></span><span>🟩 最优决策轨迹</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:#64748b;"></span><span>⚪ 采样候选弧线</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:#ef4444;"></span><span>🔴 实时障碍物</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:#f59e0b;"></span><span>🟡 盲区记忆障碍</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:#c084fc;"></span><span>🟪 玻璃风险虚拟墙</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:rgba(239, 68, 68, 0.45); border:1px solid #ef4444;"></span><span>🟧 排斥代价场</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:transparent; border:1px dashed #38bdf8;"></span><span>🔲 前向安全走廊</span></div>
                        <div class="legend-item"><span class="legend-dot" style="background:#f97316;"></span><span>🎯 规划目标点</span></div>
                    </div>
                </div>
            </section>
        </div>

        <!-- 右侧侧边栏：遥测、运控与在线调参 -->
        <aside class="sidebar">
            <!-- 遥测数据 -->
            <div class="card">
                <h2>📊 目标与雷达避障</h2>
                <div class="stat-grid">
                    <div class="stat-item">
                        <div class="stat-label">识别类别</div>
                        <div class="stat-value" id="targetClass" style="font-size:0.95rem;">--</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">视觉置信度</div>
                        <div class="stat-value" id="confidence">--%</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">路锥直线距离</div>
                        <div class="stat-value" id="distance">-- m</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">前向最近障碍物</div>
                        <div class="stat-value" id="obsDist" style="color:var(--accent-green);">空旷</div>
                    </div>
                    <div class="stat-item full-width">
                        <div class="stat-label">目标相对坐标 (X, Y, Z 相机系)</div>
                        <div class="coord-grid">
                            <div class="coord-box"><span style="color:var(--text-secondary)">X:</span> <span class="coord-val" id="coordX">--</span></div>
                            <div class="coord-box"><span style="color:var(--text-secondary)">Y:</span> <span class="coord-val" id="coordY">--</span></div>
                            <div class="coord-box"><span style="color:var(--text-secondary)">Z:</span> <span class="coord-val" id="coordZ">--</span></div>
                        </div>
                    </div>
                    <div class="stat-item full-width">
                        <div class="stat-label">底盘通信与控制权</div>
                        <div class="stat-value" id="chassisStatus" style="font-size:0.85rem; color:var(--accent-green);">检测中...</div>
                    </div>
                </div>
            </div>

            <!-- 运控面板 -->
            <div class="card">
                <h2>🎮 机器狗运控 & DWA 避障</h2>

                <!-- 控制权管理 -->
                <div style="display:flex; gap:6px; margin-bottom:10px;">
                    <button onclick="sendDogCmd('disconnect')" class="btn" style="background:#475569; color:#f1f5f9; flex:1;" title="断开上位机SDK通信，遥控手柄立即可用">🔌 释放控制权(交还遥控器)</button>
                    <button onclick="sendDogCmd('connect')" class="btn" style="background:#0284c7; color:#fff; flex:1;" title="重新连接SDK接管运控">⚡ 重新接管</button>
                </div>

                <!-- 姿态控制 -->
                <div style="display:flex; gap:6px; margin-bottom:12px;">
                    <button onclick="sendDogCmd('stand')" class="btn btn-green">🐕 一键起立</button>
                    <button onclick="sendDogCmd('lie')" class="btn btn-orange">🧎 一键匍匐</button>
                    <button onclick="sendDogCmd('stop')" class="btn btn-red">🛑 急停</button>
                </div>

                <!-- 自主探索开关 -->
                <div style="background:rgba(0,0,0,0.25); padding:8px; border-radius:8px; margin-bottom:12px;">
                    <div style="text-align:center; font-size:0.75rem; color:var(--accent-blue); margin-bottom:6px; font-weight:600;">DWA 动态窗口避障探索 (寻锥 & 弧线绕障)</div>
                    <div style="display:flex; gap:6px;">
                        <button id="btnAutoStart" onclick="sendDogCmd('start_explore')" class="btn" style="background:#059669; color:#fff; flex:1;">🚀 开始避障探索</button>
                        <button id="btnAutoStop" onclick="sendDogCmd('stop_explore')" class="btn" style="background:#dc2626; color:#fff; flex:1;">⏸️ 停止探索</button>
                    </div>
                </div>

                <!-- 原地旋转转向 -->
                <div style="text-align:center; font-size:0.75rem; color:var(--text-secondary); margin-bottom:4px;">原地旋转转向</div>
                <div style="display:flex; justify-content:center; gap:12px; margin-bottom:8px;">
                    <button onmousedown="startMove(0, 0, 0.4)" onmouseup="stopMove()" ontouchstart="startMove(0, 0, 0.4)" ontouchend="stopMove()" class="btn btn-ctrl" style="width:110px;">↺ 左转 (Q)</button>
                    <button onmousedown="startMove(0, 0, -0.4)" onmouseup="stopMove()" ontouchstart="startMove(0, 0, -0.4)" ontouchend="stopMove()" class="btn btn-ctrl" style="width:110px;">↻ 右转 (E)</button>
                </div>

                <!-- 全向平移走动 -->
                <div style="text-align:center; font-size:0.75rem; color:var(--text-secondary); margin-bottom:4px;">全向平移走动</div>
                <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:6px; max-width:210px; margin:0 auto;">
                    <div></div>
                    <button onmousedown="startMove(0.18, 0, 0)" onmouseup="stopMove()" ontouchstart="startMove(0.18, 0, 0)" ontouchend="stopMove()" class="btn btn-ctrl" title="前进 (W)">▲</button>
                    <div></div>
                    <button onmousedown="startMove(0, 0.18, 0)" onmouseup="stopMove()" ontouchstart="startMove(0, 0.18, 0)" ontouchend="stopMove()" class="btn btn-ctrl" title="左平移 (A)">◀</button>
                    <button onclick="stopMove()" class="btn btn-ctrl btn-stop" title="刹停 (空格/C)">■</button>
                    <button onmousedown="startMove(0, -0.18, 0)" onmouseup="stopMove()" ontouchstart="startMove(0, -0.18, 0)" ontouchend="stopMove()" class="btn btn-ctrl" title="右平移 (D)">▶</button>
                    <div></div>
                    <button onmousedown="startMove(-0.18, 0, 0)" onmouseup="stopMove()" ontouchstart="startMove(-0.18, 0, 0)" ontouchend="stopMove()" class="btn btn-ctrl" title="后退 (S)">▼</button>
                    <div></div>
                </div>
                <div id="cmdFeedback" style="margin-top:10px; font-size:0.78rem; color:var(--text-secondary); text-align:center;">按键: W前进 S后退 A左移 D右移 Q左转 E右转 空格停</div>
            </div>

            <!-- 玻璃视觉融合与虚拟墙避障控制 -->
            <div class="card">
                <h2>🪟 玻璃视觉融合防撞 (Glass Fusion)</h2>
                <div class="stat-grid" style="margin-bottom:8px;">
                    <div class="stat-item">
                        <div class="stat-label">桌面 CUDA 协算</div>
                        <div class="stat-value" id="glassStreamState" style="font-size:0.85rem; color:var(--text-secondary);">未连接</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">玻璃估计 / 反光过滤</div>
                        <div class="stat-value" id="glassDetInfo" style="font-size:0.85rem; color:var(--accent-purple);">无风险 / 0</div>
                    </div>
                </div>
                <div style="font-size:0.74rem; color:var(--text-secondary); margin-bottom:6px;">运行模式（先用【仅观测】确认零误报，再切【融合避障】）：</div>
                <div style="display:flex; gap:6px; margin-bottom:8px;">
                    <button id="btnGlassOff" onclick="setGlassMode('off')" class="btn" style="background:#334155; color:#cbd5e1; flex:1;">关闭</button>
                    <button id="btnGlassObserve" onclick="setGlassMode('observe')" class="btn" style="background:#0284c7; color:#fff; flex:1;">👁️ 仅观测画图</button>
                    <button id="btnGlassAvoid" onclick="setGlassMode('avoid')" class="btn" style="background:#334155; color:#cbd5e1; flex:1;">🛡️ 融合避障</button>
                </div>
                <div style="display:flex; gap:6px;">
                    <button onclick="injectVirtualGlass()" class="btn" style="background:#7e22ce; color:#fff; flex:2;" title="在无玻璃房间测试绕障反应">🧪 投放 1.1m 虚拟玻璃测试</button>
                    <button onclick="clearVirtualGlass()" class="btn" style="background:#475569; color:#f1f5f9; flex:1;">🧹 清除</button>
                </div>
            </div>

            <!-- 在线运控与避障参数动态调优 -->
            <div class="card">
                <h2>⚙️ 运控与避障在线微调</h2>
                <div style="font-size:0.74rem; color:var(--text-secondary); margin-bottom:8px;">
                    实时调整 DWA 规划与避障容限，点击应用即刻生效，无需重启！
                </div>

                <!-- 1. 最大线速 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">最大前向线速</span>
                        <span class="param-code">max_vx (m/s)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_max_vx" min="0.05" max="0.30" step="0.01" value="0.18" oninput="onParamInput('max_vx', this.value, 'm/s')">
                    </div>
                    <div class="param-val" id="val_max_vx">0.18</div>
                </div>

                <!-- 2. 最大角速 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">最大旋转角速</span>
                        <span class="param-code">max_wz (rad/s)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_max_wz" min="0.15" max="0.60" step="0.02" value="0.40" oninput="onParamInput('max_wz', this.value, 'r/s')">
                    </div>
                    <div class="param-val" id="val_max_wz">0.40</div>
                </div>

                <!-- 3. 前向走廊半宽 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">前向走廊半宽</span>
                        <span class="param-code">corridor_half_w (m)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_corridor_half_width" min="0.16" max="0.40" step="0.01" value="0.24" oninput="onParamInput('corridor_half_width', this.value, 'm')">
                    </div>
                    <div class="param-val" id="val_corridor_half_width">0.24</div>
                </div>

                <!-- 4. 软排斥阈值 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">软排斥代价半径</span>
                        <span class="param-code">soft_clearance (m)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_soft_clearance_dist" min="0.22" max="0.55" step="0.01" value="0.36" oninput="onParamInput('soft_clearance_dist', this.value, 'm')">
                    </div>
                    <div class="param-val" id="val_soft_clearance_dist">0.36</div>
                </div>

                <!-- 5. 机器人半径 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">机身碰撞半宽</span>
                        <span class="param-code">robot_radius (m)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_robot_radius" min="0.12" max="0.28" step="0.01" value="0.17" oninput="onParamInput('robot_radius', this.value, 'm')">
                    </div>
                    <div class="param-val" id="val_robot_radius">0.17</div>
                </div>

                <!-- 6. 安全边距 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">硬安全裕度</span>
                        <span class="param-code">safety_margin (m)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_safety_margin" min="0.01" max="0.12" step="0.01" value="0.05" oninput="onParamInput('safety_margin', this.value, 'm')">
                    </div>
                    <div class="param-val" id="val_safety_margin">0.05</div>
                </div>

                <!-- 7. 障碍最小高度 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">障碍起算高度</span>
                        <span class="param-code">min_obs_h (m)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_min_obs_h" min="0.05" max="0.22" step="0.01" value="0.10" oninput="onParamInput('min_obs_h', this.value, 'm')">
                    </div>
                    <div class="param-val" id="val_min_obs_h">0.10</div>
                </div>

                <!-- 8. 盲区记忆时长 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">盲区记忆时长</span>
                        <span class="param-code">memory_ttl (s)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_memory_ttl" min="1.0" max="10.0" step="0.5" value="5.0" oninput="onParamInput('memory_ttl', this.value, 's')">
                    </div>
                    <div class="param-val" id="val_memory_ttl">5.0</div>
                </div>

                <!-- 9. 玻璃避障触发距离 -->
                <div class="param-row">
                    <div class="param-info">
                        <span class="param-name">玻璃触发避障距离</span>
                        <span class="param-code">glass_max_range (m)</span>
                    </div>
                    <div class="param-slider-wrap">
                        <input type="range" class="param-slider" id="param_glass_max_range" min="0.80" max="3.00" step="0.05" value="1.85" oninput="onParamInput('glass_max_range', this.value, 'm')">
                    </div>
                    <div class="param-val" id="val_glass_max_range">1.85</div>
                </div>

                <div style="display:flex; gap:8px; margin-top:10px;">
                    <button onclick="applyParams()" class="btn" style="background:#0284c7; color:#fff; flex:2;">💾 应用生效 (Apply)</button>
                    <button onclick="resetDefaultParams()" class="btn" style="background:#475569; color:#f1f5f9; flex:1;">🔄 恢复默认</button>
                </div>
            </div>
        </aside>
    </main>

    <!-- Toast 浮动提示 -->
    <div id="toast">✅ 参数已热更新生效！</div>

    <script>
        let moveTimer = null;
        let paramsLoaded = false;

        function showToast(msg, isErr=false) {
            const t = document.getElementById('toast');
            t.textContent = msg;
            t.style.background = isErr ? '#dc2626' : '#059669';
            t.classList.add('show');
            setTimeout(() => t.classList.remove('show'), 2200);
        }

        function onParamInput(key, val, unit) {
            const decimals = (key === 'memory_ttl') ? 1 : 2;
            document.getElementById('val_' + key).textContent = parseFloat(val).toFixed(decimals);
        }

        async function setGlassMode(mode) {
            try {
                const res = await fetch('/api/glass_ctrl', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({action: 'set_mode', mode})
                });
                const d = await res.json();
                if (d.status === 'ok') {
                    const labels = {off: '已关闭', observe: '👁️ 仅观测画图', avoid: '🛡️ 融合避障生效'};
                    showToast('🪟 玻璃融合模式: ' + (labels[mode] || mode));
                }
            } catch(e) {
                showToast('❌ 切换失败: ' + e, true);
            }
        }

        async function injectVirtualGlass() {
            try {
                const res = await fetch('/api/glass_ctrl', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({action: 'inject_virtual', dist: 1.10, half_width: 0.45, duration: 15.0})
                });
                const d = await res.json();
                if (d.status === 'ok') {
                    showToast('🧪 已在前方 1.10m 投放虚拟玻璃墙 (持续15s)');
                }
            } catch(e) {
                showToast('❌ 投放失败: ' + e, true);
            }
        }

        async function clearVirtualGlass() {
            try {
                const res = await fetch('/api/glass_ctrl', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({action: 'clear_virtual'})
                });
                const d = await res.json();
                if (d.status === 'ok') {
                    showToast('🧹 已清除虚拟玻璃测试墙');
                }
            } catch(e) {
                showToast('❌ 清除失败: ' + e, true);
            }
        }

        async function applyParams() {
            const payload = {
                max_vx: parseFloat(document.getElementById('param_max_vx').value),
                max_wz: parseFloat(document.getElementById('param_max_wz').value),
                corridor_half_width: parseFloat(document.getElementById('param_corridor_half_width').value),
                soft_clearance_dist: parseFloat(document.getElementById('param_soft_clearance_dist').value),
                robot_radius: parseFloat(document.getElementById('param_robot_radius').value),
                safety_margin: parseFloat(document.getElementById('param_safety_margin').value),
                min_obs_h: parseFloat(document.getElementById('param_min_obs_h').value),
                memory_ttl: parseFloat(document.getElementById('param_memory_ttl').value),
                glass_max_range: parseFloat(document.getElementById('param_glass_max_range').value),
            };
            try {
                const res = await fetch('/api/params', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                if (data.status === 'ok') {
                    showToast('✅ 规划与避障参数已即时热更新生效！');
                    syncParamUI(data.params);
                } else {
                    showToast('❌ 参数更新失败: ' + (data.error || '未知错误'), true);
                }
            } catch(e) {
                showToast('❌ 网络错误: ' + e, true);
            }
        }

        function resetDefaultParams() {
            const defs = {
                max_vx: 0.18,
                max_wz: 0.40,
                corridor_half_width: 0.24,
                soft_clearance_dist: 0.36,
                robot_radius: 0.17,
                safety_margin: 0.05,
                min_obs_h: 0.10,
                memory_ttl: 5.0,
                glass_max_range: 1.85
            };
            syncParamUI(defs);
            applyParams();
        }

        function syncParamUI(params) {
            if (!params) return;
            for (const [k, v] of Object.entries(params)) {
                const slider = document.getElementById('param_' + k);
                const valEl = document.getElementById('val_' + k);
                if (slider && valEl) {
                    slider.value = v;
                    valEl.textContent = parseFloat(v).toFixed(k === 'memory_ttl' ? 1 : 2);
                }
            }
        }

        async function sendDogCmd(action, vx=0, vy=0, wz=0) {
            const fb = document.getElementById('cmdFeedback');
            fb.textContent = '正在发送: ' + action + '...';
            try {
                const res = await fetch('/api/cmd', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({action, vx, vy, wz})
                });
                const d = await res.json();
                if (action === 'disconnect') {
                    fb.textContent = '已断开SDK！控制权已交还遥控手柄';
                    fb.style.color = '#f59e0b';
                    document.getElementById('chassisStatus').textContent = '🔌 已释放控制权 (遥控器掌管中)';
                    document.getElementById('chassisStatus').style.color = 'var(--accent-orange)';
                } else if (action === 'connect') {
                    fb.textContent = '已重新接管机器狗控制权！';
                    fb.style.color = '#10b981';
                } else if (action === 'start_explore') {
                    fb.textContent = '🚀 DWA 避障探索已启动！';
                    fb.style.color = '#10b981';
                } else if (action === 'stop_explore') {
                    fb.textContent = '⏸️ 探索已停止';
                    fb.style.color = '#f59e0b';
                } else {
                    fb.textContent = '执行成功: ' + action;
                    fb.style.color = '#10b981';
                }
            } catch(e) {
                fb.textContent = '指令失败: ' + e;
                fb.style.color = '#ef4444';
            }
        }

        function startMove(vx, vy, wz) {
            stopMove();
            sendDogCmd('move', vx, vy, wz);
            moveTimer = setInterval(() => sendDogCmd('move', vx, vy, wz), 200);
        }

        function stopMove() {
            if (moveTimer) {
                clearInterval(moveTimer);
                moveTimer = null;
            }
            sendDogCmd('move', 0, 0, 0);
        }

        // 键盘快捷键监听
        window.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT') return;
            if (e.repeat) return;
            if (e.key === 'w' || e.key === 'W') startMove(0.18, 0, 0);
            else if (e.key === 's' || e.key === 'S') startMove(-0.18, 0, 0);
            else if (e.key === 'a' || e.key === 'A') startMove(0, 0.18, 0);
            else if (e.key === 'd' || e.key === 'D') startMove(0, -0.18, 0);
            else if (e.key === 'q' || e.key === 'Q') startMove(0, 0, 0.4);
            else if (e.key === 'e' || e.key === 'E') startMove(0, 0, -0.4);
            else if (e.key === ' ' || e.key === 'c' || e.key === 'C') stopMove();
        });
        window.addEventListener('keyup', (e) => {
            if (e.target.tagName === 'INPUT') return;
            if (['w', 'W', 's', 'S', 'a', 'A', 'd', 'D', 'q', 'Q', 'e', 'E'].includes(e.key)) stopMove();
        });

        // 视频画面刷新 (快照轮询机制，抗高网络抖动，零累积延迟)
        const imgEl = document.getElementById('liveStream');
        let isFetching = false;
        function refreshSnapshot() {
            if (isFetching) return;
            isFetching = true;
            const nextImg = new Image();
            nextImg.onload = function() {
                imgEl.src = nextImg.src;
                isFetching = false;
            };
            nextImg.onerror = function() {
                isFetching = false;
            };
            nextImg.src = '/api/snapshot?t=' + Date.now();
        }
        setInterval(refreshSnapshot, 400);
        refreshSnapshot();

        // -------------------------------------------------------------
        // Canvas 雷达代价图与局部规划矢量渲染引擎
        // -------------------------------------------------------------
        const canvas = document.getElementById('plannerCanvas');
        const ctx = canvas.getContext('2d');

        function drawPlannerRadar(dbg, autoStatus, isDetour, minFrontObs) {
            const W = canvas.width;
            const H = canvas.height;
            const cx = W / 2;      // 230px
            const cy = H - 70;     // 350px, 原点在小狗后方附近
            const scale = 88;      // 1m = 88px, 前方可显示 ~3.5m, 左右 ±2.2m

            function toPx(x, y) {
                return {
                    px: cx - y * scale,
                    py: cy - x * scale
                };
            }

            ctx.clearRect(0, 0, W, H);

            // 1. 背景与距离标尺网格
            ctx.fillStyle = '#070d19';
            ctx.fillRect(0, 0, W, H);

            ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 4]);

            // 同心距离圆 (0.5m, 1.0m, 1.5m, 2.0m, 2.5m, 3.0m)
            const rings = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
            ctx.fillStyle = 'rgba(148, 163, 184, 0.45)';
            ctx.font = '10px monospace';
            ctx.textAlign = 'left';

            for (const r of rings) {
                const pr = r * scale;
                ctx.beginPath();
                ctx.arc(cx, cy, pr, 0, Math.PI * 2);
                ctx.stroke();
                ctx.fillText(r.toFixed(1) + 'm', cx + 4, cy - pr + 11);
            }

            // 径向十字与角度线
            ctx.beginPath();
            ctx.moveTo(cx, 10);
            ctx.lineTo(cx, H - 10);
            ctx.moveTo(10, cy);
            ctx.lineTo(W - 10, cy);
            // 30度与60度辅助线
            const angles = [-Math.PI / 3, -Math.PI / 6, Math.PI / 6, Math.PI / 3];
            for (const ang of angles) {
                const lx = 3.2 * Math.cos(ang);
                const ly = 3.2 * Math.sin(ang);
                const p = toPx(lx, ly);
                ctx.moveTo(cx, cy);
                ctx.lineTo(p.px, p.py);
            }
            ctx.stroke();
            ctx.setLineDash([]); // 恢复实线

            if (!dbg) {
                // 无数据时仅显示等待提示
                ctx.fillStyle = 'rgba(148, 163, 184, 0.6)';
                ctx.font = '13px sans-serif';
                ctx.textAlign = 'center';
                ctx.fillText('等待激光雷达与规划器数据...', cx, cy - 120);
                return;
            }

            const robotConf = dbg.robot || { radius: 0.17, hard_dist: 0.22, soft_dist: 0.36 };
            const softDist = robotConf.soft_dist || 0.36;
            const hardDist = robotConf.hard_dist || 0.22;

            // 2. 绘制软排斥代价场 (Repulsion Costmap / Heatmap)
            // 将所有障碍点渲染为发光的平滑径向热力圈
            const allObs = (dbg.obstacles || []).concat(dbg.memory_obstacles || []);
            const gradRadius = Math.max(12, softDist * scale);

            for (const pt of allObs) {
                const p = toPx(pt[0], pt[1]);
                if (p.px < -20 || p.px > W + 20 || p.py < -20 || p.py > H + 20) continue;

                const grad = ctx.createRadialGradient(p.px, p.py, hardDist * scale * 0.4, p.px, p.py, gradRadius);
                grad.addColorStop(0.0, 'rgba(239, 68, 68, 0.45)');  // 核心硬碰撞红
                grad.addColorStop(0.45, 'rgba(249, 115, 22, 0.22)'); // 软排斥过渡橙
                grad.addColorStop(1.0, 'rgba(249, 115, 22, 0.0)');   // 衰减至透明

                ctx.fillStyle = grad;
                ctx.beginPath();
                ctx.arc(p.px, p.py, gradRadius, 0, Math.PI * 2);
                ctx.fill();
            }

            // 3. 绘制前向安全走廊检测矩形 (Safety Corridor)
            const corr = dbg.corridor;
            if (corr) {
                const p1 = toPx(corr.x_min, corr.y_max);
                const p2 = toPx(corr.x_max, corr.y_max);
                const p3 = toPx(corr.x_max, corr.y_min);
                const p4 = toPx(corr.x_min, corr.y_min);

                ctx.beginPath();
                ctx.moveTo(p1.px, p1.py);
                ctx.lineTo(p2.px, p2.py);
                ctx.lineTo(p3.px, p3.py);
                ctx.lineTo(p4.px, p4.py);
                ctx.closePath();

                if (corr.blocked) {
                    ctx.fillStyle = 'rgba(239, 68, 68, 0.15)';
                    ctx.fill();
                    ctx.strokeStyle = '#ef4444';
                    ctx.lineWidth = 1.5;
                    ctx.setLineDash([6, 3]);
                    ctx.stroke();
                    ctx.setLineDash([]);
                } else {
                    ctx.fillStyle = 'rgba(56, 189, 248, 0.06)';
                    ctx.fill();
                    ctx.strokeStyle = '#38bdf8';
                    ctx.lineWidth = 1.2;
                    ctx.setLineDash([4, 4]);
                    ctx.stroke();
                    ctx.setLineDash([]);
                }
            }

            // 4. 绘制 DWA 候选采样轨迹群 (Candidate Trajectories)
            if (dbg.trajectories && dbg.trajectories.length > 0) {
                ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
                ctx.lineWidth = 1;
                for (const traj of dbg.trajectories) {
                    if (traj.length < 2) continue;
                    ctx.beginPath();
                    const startP = toPx(0, 0);
                    ctx.moveTo(startP.px, startP.py);
                    for (const pt of traj) {
                        const p = toPx(pt[0], pt[1]);
                        ctx.lineTo(p.px, p.py);
                    }
                    ctx.stroke();
                }
            }

            // 5. 绘制选中的最佳决策轨迹 (Best Trajectory)
            if (dbg.best_trajectory && dbg.best_trajectory.length > 0) {
                ctx.save();
                ctx.strokeStyle = '#22c55e';
                ctx.lineWidth = 3.5;
                ctx.shadowColor = '#22c55e';
                ctx.shadowBlur = 8;
                ctx.beginPath();
                const startP = toPx(0, 0);
                ctx.moveTo(startP.px, startP.py);
                for (const pt of dbg.best_trajectory) {
                    const p = toPx(pt[0], pt[1]);
                    ctx.lineTo(p.px, p.py);
                }
                ctx.stroke();

                // 终点箭头
                const endPt = dbg.best_trajectory[dbg.best_trajectory.length - 1];
                const endP = toPx(endPt[0], endPt[1]);
                ctx.fillStyle = '#22c55e';
                ctx.beginPath();
                ctx.arc(endP.px, endP.py, 4.5, 0, Math.PI * 2);
                ctx.fill();
                ctx.restore();
            }

            // 6. 绘制障碍物点 (实时点与盲区记忆点)
            // 盲区记忆障碍物 (金黄色点)
            if (dbg.memory_obstacles) {
                ctx.fillStyle = '#f59e0b';
                for (const pt of dbg.memory_obstacles) {
                    const p = toPx(pt[0], pt[1]);
                    ctx.beginPath();
                    ctx.arc(p.px, p.py, 3.2, 0, Math.PI * 2);
                    ctx.fill();
                }
            }

            // 实时障碍物点 (亮红点)
            if (dbg.obstacles) {
                ctx.save();
                ctx.fillStyle = '#ef4444';
                ctx.shadowColor = '#ef4444';
                ctx.shadowBlur = 4;
                for (const pt of dbg.obstacles) {
                    const p = toPx(pt[0], pt[1]);
                    ctx.beginPath();
                    ctx.arc(p.px, p.py, 3.5, 0, Math.PI * 2);
                    ctx.fill();
                }
                ctx.restore();
            }

            // 视觉融合虚拟玻璃墙点 (紫色高亮方块 + 软排斥晕)
            if (dbg.glass_obstacles && dbg.glass_obstacles.length > 0) {
                ctx.save();
                ctx.fillStyle = 'rgba(192, 132, 252, 0.16)';
                for (const pt of dbg.glass_obstacles) {
                    const p = toPx(pt[0], pt[1]);
                    ctx.beginPath();
                    ctx.arc(p.px, p.py, 14, 0, Math.PI * 2);
                    ctx.fill();
                }
                ctx.fillStyle = '#c084fc';
                ctx.strokeStyle = '#f3e8ff';
                ctx.lineWidth = 1;
                ctx.shadowColor = '#c084fc';
                ctx.shadowBlur = 6;
                for (const pt of dbg.glass_obstacles) {
                    const p = toPx(pt[0], pt[1]);
                    ctx.fillRect(p.px - 3.5, p.py - 3.5, 7, 7);
                    ctx.strokeRect(p.px - 3.5, p.py - 3.5, 7, 7);
                }
                ctx.restore();
            }

            // 7. 绘制规划目标点 (路锥 cone / 开阔换点 frontier)
            if (dbg.goal) {
                const gp = toPx(dbg.goal.x, dbg.goal.y);
                const gDist = Math.hypot(dbg.goal.x, dbg.goal.y);

                if (dbg.goal.type === 'cone') {
                    // 绘制橙色立体路锥
                    ctx.save();
                    ctx.translate(gp.px, gp.py);

                    // 地面阴影
                    ctx.fillStyle = 'rgba(0,0,0,0.5)';
                    ctx.beginPath();
                    ctx.ellipse(0, 4, 10, 4, 0, 0, Math.PI * 2);
                    ctx.fill();

                    // 锥体 (上白下橙)
                    ctx.fillStyle = '#f97316';
                    ctx.beginPath();
                    ctx.moveTo(-9, 4);
                    ctx.lineTo(0, -18);
                    ctx.lineTo(9, 4);
                    ctx.closePath();
                    ctx.fill();

                    // 白色条纹
                    ctx.fillStyle = '#ffffff';
                    ctx.beginPath();
                    ctx.moveTo(-5, -3);
                    ctx.lineTo(0, -12);
                    ctx.lineTo(5, -3);
                    ctx.closePath();
                    ctx.fill();

                    // 文字标牌
                    ctx.fillStyle = '#fdba74';
                    ctx.font = 'bold 10px sans-serif';
                    ctx.textAlign = 'center';
                    ctx.fillText('目标路锥 ' + gDist.toFixed(2) + 'm', 0, -22);
                    ctx.restore();
                } else {
                    // 绘制青色开阔探索换点
                    ctx.save();
                    ctx.translate(gp.px, gp.py);
                    ctx.strokeStyle = '#38bdf8';
                    ctx.lineWidth = 2;
                    ctx.beginPath();
                    ctx.arc(0, 0, 8, 0, Math.PI * 2);
                    ctx.stroke();
                    ctx.beginPath();
                    ctx.arc(0, 0, 3, 0, Math.PI * 2);
                    ctx.fillStyle = '#38bdf8';
                    ctx.fill();

                    ctx.fillStyle = '#7dd3fc';
                    ctx.font = 'bold 10px sans-serif';
                    ctx.textAlign = 'center';
                    ctx.fillText('开阔换点 ' + gDist.toFixed(1) + 'm', 0, -14);
                    ctx.restore();
                }
            }

            // 8. 绘制 360° 搜寻旋转指示 (若是旋转状态)
            if (dbg.spin_deg !== undefined && dbg.spin_deg > 0) {
                ctx.save();
                ctx.strokeStyle = 'rgba(56, 189, 248, 0.4)';
                ctx.lineWidth = 3;
                ctx.setLineDash([4, 6]);
                ctx.beginPath();
                const rad = (dbg.spin_deg * Math.PI) / 180;
                ctx.arc(cx, cy, 55, -Math.PI / 2, -Math.PI / 2 + rad, false);
                ctx.stroke();
                ctx.restore();
            }

            // 9. 绘制机器狗本体 (Wanwei ZSL-1 Quadruped Robot)
            ctx.save();
            ctx.translate(cx, cy);

            // 硬碰撞距离圈 (细虚线)
            ctx.strokeStyle = 'rgba(239, 68, 68, 0.55)';
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.arc(0, 0, hardDist * scale, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);

            // 车体矩形 (长 0.50m 对应 44px, 宽 0.30m 对应 26.4px)
            const bW = 0.30 * scale; // 26.4px
            const bL = 0.50 * scale; // 44px
            ctx.fillStyle = '#1e293b';
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.roundRect(-bW / 2, -bL / 2, bW, bL, 5);
            ctx.fill();
            ctx.stroke();

            // 四只足端
            ctx.fillStyle = '#38bdf8';
            const legX = bW / 2 - 2;
            const legY = bL / 2 - 4;
            const legR = 3;
            ctx.beginPath();
            ctx.arc(-legX, -legY, legR, 0, Math.PI * 2);
            ctx.arc(legX, -legY, legR, 0, Math.PI * 2);
            ctx.arc(-legX, legY, legR, 0, Math.PI * 2);
            ctx.arc(legX, legY, legR, 0, Math.PI * 2);
            ctx.fill();

            // 正前方朝向发光三角箭头
            ctx.fillStyle = '#facc15';
            ctx.beginPath();
            ctx.moveTo(0, -bL / 2 - 7);
            ctx.lineTo(-6, -bL / 2 + 3);
            ctx.lineTo(6, -bL / 2 + 3);
            ctx.closePath();
            ctx.fill();

            ctx.restore();
        }

        // 遥测状态轮询
        async function updateStatus() {
            try {
                const res = await fetch('/api/status');
                if (!res.ok) return;
                const data = await res.json();

                // 首次拉取服务端参数并填入调参面板
                if (!paramsLoaded && data.planner_params) {
                    syncParamUI(data.planner_params);
                    paramsLoaded = true;
                }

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
                document.getElementById('distance').textContent = data.distance ? data.distance.toFixed(2) + ' m' : '--';

                document.getElementById('coordX').textContent = data.pos_x !== null ? data.pos_x.toFixed(2) + ' m' : '--';
                document.getElementById('coordY').textContent = data.pos_y !== null ? data.pos_y.toFixed(2) + ' m' : '--';
                document.getElementById('coordZ').textContent = data.pos_z !== null ? data.pos_z.toFixed(2) + ' m' : '--';

                if (data.fps !== undefined) {
                    document.getElementById('fpsCounter').textContent = data.fps.toFixed(1) + ' FPS';
                }

                // 避障距离与状态反馈
                const obsEl = document.getElementById('obsDist');
                const obsBadge = document.getElementById('badgeObstacle');
                if (data.min_front_obs !== null && data.min_front_obs !== undefined && data.min_front_obs < 10.0) {
                    obsEl.textContent = data.min_front_obs.toFixed(2) + ' m';
                    if (data.min_front_obs < 0.45) {
                        obsEl.style.color = 'var(--accent-red)';
                        obsBadge.className = 'badge danger';
                        obsBadge.textContent = '雷达避障: 危险受阻';
                    } else if (data.min_front_obs < 0.90) {
                        obsEl.style.color = 'var(--accent-orange)';
                        obsBadge.className = 'badge warning';
                        obsBadge.textContent = '雷达避障: 绕行避让';
                    } else {
                        obsEl.style.color = 'var(--accent-green)';
                        obsBadge.className = 'badge active';
                        obsBadge.textContent = '雷达避障: 畅通';
                    }
                } else {
                    obsEl.textContent = '空旷 (>2m)';
                    obsEl.style.color = 'var(--accent-green)';
                    obsBadge.className = 'badge active';
                    obsBadge.textContent = '雷达避障: 畅通';
                }

                // 自主探索状态显示
                if (data.auto_explore_status) {
                    document.getElementById('exploreStatusText').textContent = data.auto_explore_status;
                    if (data.auto_explore_active) {
                        document.getElementById('exploreStatusText').style.color = '#38bdf8';
                        document.getElementById('btnAutoStart').style.background = '#047857';
                    } else {
                        document.getElementById('exploreStatusText').style.color = '#94a3b8';
                        document.getElementById('btnAutoStart').style.background = '#059669';
                    }
                }

                // 规划雷盘顶部徽章
                const modeBadge = document.getElementById('badgePlannerMode');
                const corrBadge = document.getElementById('badgeCorridor');
                const st = data.dwa_status || 'normal';
                if (!data.auto_explore_active) {
                    modeBadge.className = 'badge info';
                    modeBadge.textContent = '规划模式: 待机';
                } else if (st === 'continuous_turning_for_passage') {
                    modeBadge.className = 'badge warning';
                    modeBadge.textContent = '规划模式: 持续旋转寻径';
                } else if (st === 'detouring_along_passage') {
                    modeBadge.className = 'badge warning';
                    modeBadge.textContent = '规划模式: 沿通道绕障';
                } else if (st === 'frontier_hopping') {
                    modeBadge.className = 'badge info';
                    modeBadge.textContent = '规划模式: 开阔地换点';
                } else {
                    modeBadge.className = 'badge active';
                    modeBadge.textContent = '规划模式: 畅通接近';
                }

                if (data.planner_debug && data.planner_debug.corridor) {
                    if (data.planner_debug.corridor.blocked) {
                        corrBadge.className = 'badge danger';
                        corrBadge.textContent = '走廊: 前方受阻';
                    } else {
                        corrBadge.className = 'badge active';
                        corrBadge.textContent = '走廊: 畅通';
                    }
                }

                // 绘制 2D 俯视规划器与雷达代价图
                drawPlannerRadar(data.planner_debug, data.auto_explore_status, data.is_detouring, data.min_front_obs);

                // 更新玻璃融合状态卡片与徽章
                const gs = data.glass_status || {};
                const gBadge = document.getElementById('badgeGlass');
                const gStreamEl = document.getElementById('glassStreamState');
                const gDetEl = document.getElementById('glassDetInfo');
                const gMode = gs.mode || 'observe';

                document.getElementById('btnGlassOff').style.background = gMode === 'off' ? '#475569' : '#1e293b';
                document.getElementById('btnGlassObserve').style.background = gMode === 'observe' ? '#0284c7' : '#1e293b';
                document.getElementById('btnGlassAvoid').style.background = gMode === 'avoid' ? '#7e22ce' : '#1e293b';

                if (gMode === 'off') {
                    gBadge.className = 'badge';
                    gBadge.textContent = '玻璃融合: 关闭';
                    gStreamEl.textContent = '已停用';
                    gStreamEl.style.color = 'var(--text-secondary)';
                } else if (gs.stale_stop) {
                    gBadge.className = 'badge danger';
                    gBadge.textContent = '玻璃融合: 断流急停';
                    gStreamEl.textContent = '断流 (' + (gs.stream_age_s || '--') + 's)';
                    gStreamEl.style.color = 'var(--accent-red)';
                } else if (gs.stream_online) {
                    const ageTxt = gs.last_frame_age_ms !== null ? gs.last_frame_age_ms.toFixed(0) + 'ms' : '在线';
                    gBadge.className = gMode === 'avoid' ? 'badge active' : 'badge info';
                    gBadge.textContent = (gMode === 'avoid' ? '玻璃避障: 在线 ' : '玻璃观测: 在线 ') + ageTxt;
                    gStreamEl.textContent = '在线 (' + ageTxt + ')';
                    gStreamEl.style.color = 'var(--accent-green)';
                } else {
                    gBadge.className = 'badge warning';
                    gBadge.textContent = gMode === 'avoid' ? '玻璃避障: 待连接' : '玻璃观测: 离线';
                    gStreamEl.textContent = '等待桌面推理端...';
                    gStreamEl.style.color = 'var(--accent-orange)';
                }

                const walls = gs.walls || [];
                const filtCnt = gs.filtered_count || 0;
                if (walls.length > 0) {
                    const minD = Math.min(...walls.map(w => w.dist));
                    gDetEl.textContent = walls.length + '处 (' + minD.toFixed(2) + 'm) / 滤' + filtCnt;
                    gDetEl.style.color = 'var(--accent-purple)';
                } else {
                    gDetEl.textContent = '无玻璃 / 滤' + filtCnt;
                    gDetEl.style.color = 'var(--text-secondary)';
                }

                // 底盘连接状态
                const chassisEl = document.getElementById('chassisStatus');
                if (data.is_connected === false) {
                    chassisEl.textContent = '🔌 已释放控制权 (遥控器掌管中)';
                    chassisEl.style.color = 'var(--accent-orange)';
                } else if (data.battery !== null && data.battery !== undefined) {
                    chassisEl.textContent = '在线 (电量: ' + data.battery + '%, 状态码: ' + data.ctrlmode + ')';
                    chassisEl.style.color = 'var(--accent-green)';
                } else {
                    chassisEl.textContent = 'SDK 初始化中...';
                    chassisEl.style.color = 'var(--accent-blue)';
                }
            } catch (err) {
                console.debug('Polling failed:', err);
            }
        }
        setInterval(updateStatus, 250);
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
        self.latest_raw_bgr: Optional[np.ndarray] = None
        self.raw_frame_seq: int = 0
        self.raw_frame_ts_ms: int = 0
        self.cached_raw_seq: int = 0
        self.cached_raw_jpeg: Optional[bytes] = None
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
        self.latest_lidar_pts: Optional[np.ndarray] = None
        self.min_front_obs_dist: Optional[float] = None
        self.is_detouring: bool = False
        self.dwa_status: str = "normal"
        self.planner_debug: dict = {}
        self.glass_status: dict = {
            'mode': 'observe',
            'stream_online': False,
            'stream_age_s': None,
            'last_frame_age_ms': None,
            'walls': [],
            'filtered_count': 0,
            'stale_stop': False,
            'seq': 0,
            'virtual_point_count': 0,
            'inject_to_dwa': False,
        }


shared_state = SharedMonitorState()


class MonitorHttpHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silence HTTP access logs to keep terminal output clean
        pass

    def _send_json(self, status_code: int, data: dict):
        payload = json.dumps(data).encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _read_json_body(self) -> dict:
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)
        return json.loads(body.decode('utf-8')) if body else {}

    def do_HEAD(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
        elif self.path == '/api/status':
            batt, mode = dog_controller.get_status()
            merged_params = auto_explorer.dwa_planner.get_params()
            merged_params.update(auto_explorer.glass_fusion.get_params())

            with shared_state.lock:
                status_dict = {
                    'is_confirmed': shared_state.is_confirmed,
                    'has_detection': shared_state.has_detection,
                    'target_class': shared_state.target_class,
                    'confidence': shared_state.confidence,
                    'distance': shared_state.distance,
                    'pos_x': shared_state.pos_x,
                    'pos_y': shared_state.pos_y,
                    'pos_z': shared_state.pos_z,
                    'fps': shared_state.fps,
                    'is_connected': dog_controller.is_connected(),
                    'battery': batt,
                    'ctrlmode': mode,
                    'auto_explore_active': auto_explorer.is_running(),
                    'auto_explore_status': auto_explorer.status_msg,
                    'min_front_obs': shared_state.min_front_obs_dist,
                    'is_detouring': shared_state.is_detouring,
                    'dwa_status': shared_state.dwa_status,
                    'planner_debug': shared_state.planner_debug,
                    'planner_params': merged_params,
                    'glass_status': shared_state.glass_status,
                }
            self._send_json(200, status_dict)
        elif self.path.startswith('/api/raw_snapshot'):
            with shared_state.lock:
                seq = shared_state.raw_frame_seq
                ts_ms = shared_state.raw_frame_ts_ms
                raw_bgr = shared_state.latest_raw_bgr
                cached_seq = shared_state.cached_raw_seq
                cached_jpeg = shared_state.cached_raw_jpeg

            if raw_bgr is None:
                self.send_response(204)
                self.end_headers()
                return

            if seq != cached_seq or cached_jpeg is None:
                h, w = raw_bgr.shape[:2]
                img_send = raw_bgr
                if w > 960:
                    img_send = cv2.resize(raw_bgr, (960, int(h * 960 / w)), interpolation=cv2.INTER_LINEAR)
                _, enc = cv2.imencode('.jpg', img_send, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                jpeg_bytes = enc.tobytes()
                with shared_state.lock:
                    shared_state.cached_raw_seq = seq
                    shared_state.cached_raw_jpeg = jpeg_bytes
            else:
                jpeg_bytes = cached_jpeg

            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpeg_bytes)))
            self.send_header('X-Frame-Seq', str(seq))
            self.send_header('X-Frame-Ts-Ms', str(ts_ms))
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.end_headers()
            self.wfile.write(jpeg_bytes)
        elif self.path.startswith('/api/snapshot'):
            with shared_state.frame_condition:
                jpeg_bytes = shared_state.latest_jpeg
            if jpeg_bytes is None:
                self.send_response(204)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpeg_bytes)))
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.end_headers()
            self.wfile.write(jpeg_bytes)
        elif self.path.startswith('/stream'):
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
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == '/api/cmd':
            try:
                data = self._read_json_body()
                action = data.get('action', '')
                vx = float(data.get('vx', 0.0))
                vy = float(data.get('vy', 0.0))
                wz = float(data.get('wz', 0.0))

                ret = 0
                if action == 'disconnect':
                    auto_explorer.stop()
                    dog_controller.disconnect()
                elif action == 'connect':
                    dog_controller.connect()
                elif action == 'start_explore':
                    auto_explorer.start()
                elif action == 'stop_explore':
                    auto_explorer.stop()
                else:
                    # 人工指令具有最高优先级：若自主探索正在运行，立即停止自主探索
                    if auto_explorer.is_running():
                        auto_explorer.stop()

                    if action == 'stand':
                        ret = dog_controller.stand_up()
                    elif action == 'lie':
                        ret = dog_controller.lie_down()
                    elif action == 'stop':
                        ret = dog_controller.passive()
                    elif action == 'move':
                        ret = dog_controller.move(vx, vy, wz)

                self._send_json(200, {'status': 'ok', 'action': action, 'res': ret})
            except Exception as e:
                self._send_json(500, {'status': 'error', 'error': str(e)})
        elif self.path == '/api/params':
            try:
                data = self._read_json_body()
                updated = auto_explorer.dwa_planner.update_params(data)
                updated.update(auto_explorer.glass_fusion.update_params(data))
                self._send_json(200, {'status': 'ok', 'params': updated})
            except Exception as e:
                self._send_json(500, {'status': 'error', 'error': str(e)})
        elif self.path == '/api/glass_risk':
            try:
                data = self._read_json_body()
                auto_explorer.glass_fusion.ingest_risk(data)
                self._send_json(200, {'status': 'ok', 'mode': auto_explorer.glass_fusion.mode})
            except Exception as e:
                self._send_json(400, {'status': 'error', 'error': str(e)})
        elif self.path == '/api/glass_ctrl':
            try:
                data = self._read_json_body()
                action = data.get('action', '')
                if action == 'set_mode':
                    mode = auto_explorer.glass_fusion.set_mode(str(data.get('mode', 'observe')))
                    self._send_json(200, {'status': 'ok', 'mode': mode})
                elif action == 'inject_virtual':
                    dist_m = float(data.get('dist', 1.10))
                    half_w = float(data.get('half_width', 0.45))
                    dur = float(data.get('duration', 15.0))
                    auto_explorer.glass_fusion.inject_virtual_glass(dist_m, half_w, dur)
                    self._send_json(200, {'status': 'ok', 'injected': True, 'dist': dist_m})
                elif action == 'clear_virtual':
                    auto_explorer.glass_fusion.clear_virtual_glass()
                    self._send_json(200, {'status': 'ok', 'cleared': True})
                else:
                    self._send_json(400, {'status': 'error', 'error': f'Unknown glass action: {action}'})
            except Exception as e:
                self._send_json(400, {'status': 'error', 'error': str(e)})
        else:
            self.send_response(404)
            self.end_headers()


class VisionWebMonitor(Node):
    def __init__(self):
        super().__init__('vision_web_monitor')

        self.declare_parameter('port', 8080)
        self.declare_parameter('image_topic', '/dog_vision/debug_image')
        self.declare_parameter('raw_image_topic', '/camera/color/image_raw')
        self.declare_parameter('detections_topic', '/dog_vision/detections')
        self.declare_parameter('target_pose_topic', '/dog_vision/target_pose')
        self.declare_parameter('confirmed_topic', '/dog_vision/target_confirmed')
        self.declare_parameter('lidar_topic', '/livox/lidar')

        port = self.get_parameter('port').value
        img_topic = self.get_parameter('image_topic').value
        raw_img_topic = self.get_parameter('raw_image_topic').value
        det_topic = self.get_parameter('detections_topic').value
        pose_topic = self.get_parameter('target_pose_topic').value
        conf_topic = self.get_parameter('confirmed_topic').value
        lidar_topic = self.get_parameter('lidar_topic').value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.fps_timer = time.time()

        image_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        lidar_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribers
        self.create_subscription(Image, img_topic, self.on_image, image_qos)
        self.create_subscription(Image, raw_img_topic, self.on_raw_image, image_qos)
        self.create_subscription(Detection2DArray, det_topic, self.on_detections, 10)
        self.create_subscription(PoseStamped, pose_topic, self.on_pose, 10)
        self.create_subscription(Bool, conf_topic, self.on_confirmed, 10)
        self.create_subscription(PointCloud2, lidar_topic, self.on_lidar, lidar_qos)
        self.create_subscription(Imu, '/livox/imu', self.on_imu, lidar_qos)

        # Start HTTP server
        self.server = ThreadingHTTPServer(('0.0.0.0', port), MonitorHttpHandler)
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()

        self.get_logger().info(
            f"VisionWebMonitor running! Access UI at http://0.0.0.0:{port} (monitoring {img_topic}, {raw_img_topic}, {lidar_topic})"
        )

    def on_raw_image(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            now_ms = int(time.monotonic() * 1000)
            with shared_state.lock:
                shared_state.latest_raw_bgr = cv_img
                shared_state.raw_frame_seq += 1
                shared_state.raw_frame_ts_ms = now_ms
        except Exception as e:
            self.get_logger().warn(f"Failed to capture raw image: {e}")

    def on_image(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            # Downscale slightly for smooth network streaming (width 800, quality 70)
            h, w = cv_img.shape[:2]
            if w > 800:
                cv_img = cv2.resize(cv_img, (800, int(h * 800 / w)), interpolation=cv2.INTER_LINEAR)
            
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 70]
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
                shared_state.confirm_frames = min(3, shared_state.confirm_frames + 1)
                if len(d.results) > 0:
                    shared_state.target_class = d.results[0].hypothesis.class_id
                    shared_state.confidence = float(d.results[0].hypothesis.score)
            else:
                shared_state.has_detection = False
                shared_state.confidence = 0.0
                shared_state.confirm_frames = 0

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

    def on_lidar(self, msg: PointCloud2):
        pts = extract_xyz_from_pointcloud2(msg)
        if len(pts) > 0:
            with shared_state.lock:
                shared_state.latest_lidar_pts = pts

    def on_imu(self, msg: Imu):
        acc = msg.linear_acceleration
        gyro = msg.angular_velocity
        auto_explorer.dwa_planner.update_imu(
            float(acc.x), float(acc.y), float(acc.z),
            float(gyro.x), float(gyro.y), float(gyro.z)
        )

    def destroy_node(self):
        auto_explorer.stop()
        dog_controller.disconnect()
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
