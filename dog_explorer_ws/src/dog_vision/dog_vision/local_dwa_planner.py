#!/usr/bin/env python3
"""Local Dynamic Window Approach (DWA) Planner with Dynamic Floor Adaptation,
Doorway Passage Clearance & Rolling Blind-Zone Memory.

Key Upgrades for Narrow Doorways & Stepped/Raised Platforms:
1. Dynamic Floor Reference (Robust across different platform heights):
   - Computes floor_z every frame from the lowest 10th-percentile points in the ground candidate window
     (z in [-0.55m, -0.05m]), allowing the floor baseline to dynamically adapt from marble lobby (-0.41m)
     to raised stair landings (-0.18m).
   - Prevents the floor of raised platforms or doorways from being falsely classified as a 0.5m wall!
2. Calibrated Narrow Doorway Clearance:
   - Wanwei ZSL-1 dog body width is ~0.30m. Door opening is ~0.85m wide (y in [-0.35m, +0.50m]).
   - Front clearance check adjusted to half-width 0.24m (total corridor 0.48m) with hard collision distance 0.22m,
     enabling the dog to smoothly march straight through doors without getting scared of the door frames!
3. Target Exclusion & Open Passage Selector:
   - Excludes cone points within 0.38m from obstacles.
   - Evaluates open corridors for frontier hopping.
"""

import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np


def downsample_2d_points(pts_arr: Optional[np.ndarray], max_cnt: int = 70) -> List[List[float]]:
    """Downsample Nx2 numpy array to lightweight Python list for Web JSON streaming."""
    if pts_arr is None or len(pts_arr) == 0:
        return []
    if len(pts_arr) > max_cnt:
        step = max(1, len(pts_arr) // max_cnt)
        pts_arr = pts_arr[::step][:max_cnt]
    return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts_arr]


class LocalDWAPlanner:
    def __init__(
        self,
        robot_radius: float = 0.17,          # Quadruped dog radius (meters) - Wanwei ZSL-1
        safety_margin: float = 0.05,         # Hard safety buffer (total hard clearance = 0.22m)
        max_vx: float = 0.18,                # Max forward speed (m/s)
        max_wz: float = 0.40,                # Max yaw rate (rad/s)
        predict_time: float = 1.0,           # Trajectory simulation horizon (seconds)
        dt: float = 0.12,                    # Simulation time step (seconds)
        corridor_half_width: float = 0.24,   # Forward safety corridor half-width (0.48m total)
        soft_clearance_dist: float = 0.36,   # Soft clearance repulsion threshold (meters)
        min_obs_height_above_floor: float = 0.10,  # Minimum obstacle height above floor (10cm)
        max_obs_height_above_floor: float = 0.85,  # Maximum obstacle height above floor (85cm)
        lidar_pitch_rad: float = 0.3776,     # 21.63 deg mount pitch from /livox/imu
        body_box: Tuple[float, float, float, float] = (-0.28, 0.15, -0.16, 0.16), # Self-body mask
        memory_ttl: float = 5.0,             # Blind-zone obstacle memory retention time (seconds)
        gait_vx_scale: float = 0.75,         # Effective forward displacement ratio for quadruped gait
    ):
        self.robot_radius = robot_radius
        self.safety_margin = safety_margin
        self.hard_collision_dist = robot_radius + safety_margin  # 0.22m (can pass 0.85m door with 0.19m margin on each side)
        self.max_vx = max_vx
        self.max_wz = max_wz
        self.predict_time = predict_time
        self.dt = dt
        self.corridor_half_width = corridor_half_width
        self.soft_clearance_dist = soft_clearance_dist
        self.min_obs_h = min_obs_height_above_floor
        self.max_obs_h = max_obs_height_above_floor
        self.lidar_pitch_rad = lidar_pitch_rad
        self.body_box = body_box
        self.floor_z = -0.25                 # Initial floor Z baseline, dynamically updated
        self.memory_ttl = memory_ttl
        self.gait_vx_scale = gait_vx_scale

        # Rolling obstacle memory: Nx3 array of [x, y, timestamp]
        self.memory_pts = np.empty((0, 3), dtype=np.float64)
        self.last_odom_time: float = time.time()
        self.latest_imu_wz: float = 0.0
        self.last_imu_time: float = 0.0
        self.last_cmd_vx: float = 0.0
        self.last_cmd_wz: float = 0.0

        # Persistent detour state
        self.detour_active: bool = False
        self.locked_detour_dir: float = 0.0  # +1.0 for Left, -1.0 for Right
        self.pass_through_until: float = 0.0 # Timestamp until which robot moves forward to pass obstacle
        self.last_wz: float = 0.0

        # Finer (vx, wz) sampling for smooth arc trajectories
        self.vx_samples = [0.0, 0.08, 0.14, 0.18]
        self.wz_samples = [-0.40, -0.28, -0.16, -0.08, 0.0, 0.08, 0.16, 0.28, 0.40]

    def get_params(self) -> Dict[str, float]:
        """Return configurable planner parameters for Web UI."""
        return {
            'max_vx': round(float(self.max_vx), 2),
            'max_wz': round(float(self.max_wz), 2),
            'robot_radius': round(float(self.robot_radius), 2),
            'safety_margin': round(float(self.safety_margin), 2),
            'corridor_half_width': round(float(self.corridor_half_width), 2),
            'soft_clearance_dist': round(float(self.soft_clearance_dist), 2),
            'min_obs_h': round(float(self.min_obs_h), 2),
            'max_obs_h': round(float(self.max_obs_h), 2),
            'memory_ttl': round(float(self.memory_ttl), 1),
            'gait_vx_scale': round(float(self.gait_vx_scale), 2),
        }

    def update_params(self, params: Dict[str, float]) -> Dict[str, float]:
        """Dynamically update planner parameters in memory."""
        if 'max_vx' in params:
            self.max_vx = max(0.05, min(0.35, float(params['max_vx'])))
            v_mid1 = round(self.max_vx * 0.44, 2)
            v_mid2 = round(self.max_vx * 0.78, 2)
            self.vx_samples = [0.0, v_mid1, v_mid2, round(self.max_vx, 2)]
        if 'max_wz' in params:
            self.max_wz = max(0.15, min(0.80, float(params['max_wz'])))
            w_max = round(self.max_wz, 2)
            self.wz_samples = [
                -w_max, round(-w_max * 0.7, 2), round(-w_max * 0.4, 2), round(-w_max * 0.2, 2),
                0.0,
                round(w_max * 0.2, 2), round(w_max * 0.4, 2), round(w_max * 0.7, 2), w_max
            ]
        if 'robot_radius' in params:
            self.robot_radius = max(0.10, min(0.35, float(params['robot_radius'])))
        if 'safety_margin' in params:
            self.safety_margin = max(0.01, min(0.20, float(params['safety_margin'])))
        self.hard_collision_dist = self.robot_radius + self.safety_margin

        if 'corridor_half_width' in params:
            self.corridor_half_width = max(0.15, min(0.50, float(params['corridor_half_width'])))
        if 'soft_clearance_dist' in params:
            self.soft_clearance_dist = max(0.20, min(0.60, float(params['soft_clearance_dist'])))
        if 'min_obs_h' in params:
            self.min_obs_h = max(0.04, min(0.30, float(params['min_obs_h'])))
        if 'max_obs_h' in params:
            self.max_obs_h = max(0.40, min(1.20, float(params['max_obs_h'])))
        if 'memory_ttl' in params:
            self.memory_ttl = max(0.5, min(15.0, float(params['memory_ttl'])))
        if 'gait_vx_scale' in params:
            self.gait_vx_scale = max(0.40, min(1.20, float(params['gait_vx_scale'])))

        return self.get_params()

    def reset(self):
        """Reset detour state and obstacle memory."""
        self.detour_active = False
        self.locked_detour_dir = 0.0
        self.pass_through_until = 0.0
        self.last_wz = 0.0
        self.last_cmd_vx = 0.0
        self.last_cmd_wz = 0.0
        self.memory_pts = np.empty((0, 3), dtype=np.float64)
        self.last_odom_time = time.time()

    def update_imu(self, ax: float, ay: float, az: float, gx: float = 0.0, gy: float = 0.0, gz: float = 0.0):
        """Update gravity pitch angle AND true vertical yaw rate from /livox/imu."""
        norm = math.hypot(ax, math.hypot(ay, az))
        if 0.80 < norm < 1.20 and az > 0.5:
            measured_pitch = math.atan2(ax, az)
            measured_pitch = max(0.25, min(0.50, measured_pitch))
            self.lidar_pitch_rad = 0.92 * self.lidar_pitch_rad + 0.08 * measured_pitch

        cos_p = math.cos(self.lidar_pitch_rad)
        sin_p = math.sin(self.lidar_pitch_rad)
        self.latest_imu_wz = float(gx * sin_p + gz * cos_p)
        self.last_imu_time = time.time()

    def update_imu_gravity(self, ax: float, ay: float, az: float):
        """Backward-compatible wrapper for gravity update."""
        self.update_imu(ax, ay, az, 0.0, 0.0, 0.0)

    def _propagate_and_merge_memory(self, live_obs_xy: np.ndarray) -> np.ndarray:
        """Propagate rolling obstacle memory using robot motion (vx, wz) and merge with live LiDAR obstacles."""
        now = time.time()
        dt = max(0.0, min(0.5, now - self.last_odom_time))
        self.last_odom_time = now

        # 1. Propagate existing memory points into current robot frame
        if len(self.memory_pts) > 0 and dt > 1e-4:
            if (now - self.last_imu_time) < 0.5:
                eff_wz = self.latest_imu_wz
            else:
                eff_wz = self.last_cmd_wz * 0.80

            eff_vx = self.last_cmd_vx * self.gait_vx_scale
            dx_step = eff_vx * dt
            dtheta = eff_wz * dt

            cos_t = math.cos(dtheta)
            sin_t = math.sin(dtheta)

            old_x = self.memory_pts[:, 0] - dx_step
            old_y = self.memory_pts[:, 1]

            new_x = old_x * cos_t + old_y * sin_t
            new_y = -old_x * sin_t + old_y * cos_t
            self.memory_pts[:, 0] = new_x
            self.memory_pts[:, 1] = new_y

            age = now - self.memory_pts[:, 2]
            r2 = new_x ** 2 + new_y ** 2
            keep_mask = (age <= self.memory_ttl) & (new_x >= -0.15) & (r2 <= 2.0 ** 2)
            self.memory_pts = self.memory_pts[keep_mask]

        # 2. Merge live detected obstacles (within 2.0m)
        if len(live_obs_xy) > 0:
            live_r2 = live_obs_xy[:, 0] ** 2 + live_obs_xy[:, 1] ** 2
            near_live = live_obs_xy[live_r2 <= 2.0 ** 2]
            if len(near_live) > 0:
                ts_col = np.full((len(near_live), 1), now, dtype=np.float64)
                live_with_ts = np.hstack([near_live.astype(np.float64), ts_col])
                if len(self.memory_pts) > 0:
                    combined = np.vstack([live_with_ts, self.memory_pts])
                else:
                    combined = live_with_ts

                grid_res = 0.05
                grid_idx = np.floor(combined[:, :2] / grid_res).astype(np.int32)
                _, unique_idx = np.unique(grid_idx, axis=0, return_index=True)
                self.memory_pts = combined[unique_idx]

        # 3. Combine full-range live obstacles with near-field memory obstacles
        if len(self.memory_pts) > 0 and len(live_obs_xy) > 0:
            all_xy = np.vstack([live_obs_xy, self.memory_pts[:, :2].astype(np.float32)])
            grid_idx = np.floor(all_xy / 0.05).astype(np.int32)
            _, unique_idx = np.unique(grid_idx, axis=0, return_index=True)
            return all_xy[unique_idx]
        elif len(self.memory_pts) > 0:
            return self.memory_pts[:, :2].astype(np.float32)
        else:
            return live_obs_xy

    def extract_obstacle_points(
        self,
        cloud_pts: np.ndarray,
        max_range: float = 3.5,
        extra_obs_xy: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Extract 2D obstacles from 3D LiDAR point cloud, optionally merging virtual visual obstacles."""
        live_xy = np.empty((0, 2), dtype=np.float32)

        if cloud_pts is not None and len(cloud_pts) > 0:
            norm_xy = np.hypot(cloud_pts[:, 0], cloud_pts[:, 1])
            valid_raw = (norm_xy > 0.08) & (norm_xy < max_range)
            pts_valid = cloud_pts[valid_raw]

            if len(pts_valid) > 0:
                xl = pts_valid[:, 0]
                yl = pts_valid[:, 1]
                zl = pts_valid[:, 2]

                # 1. Exact Gravity Leveling to horizontal robot frame
                cos_p = math.cos(self.lidar_pitch_rad)
                sin_p = math.sin(self.lidar_pitch_rad)
                x = -cos_p * xl + sin_p * zl
                y = -yl
                z = +sin_p * xl + cos_p * zl

                # 2. Dynamic Ground Level Estimation across all platform heights:
                #    Search ground points in x in [0.5m, 2.5m], |y| < 1.2m, z in [-0.55m, -0.05m]
                ground_cand = (x > 0.5) & (x < 2.5) & (np.abs(y) < 1.2) & (z > -0.55) & (z < -0.05)
                if np.sum(ground_cand) > 25:
                    measured_floor = float(np.percentile(z[ground_cand], 10))
                    # Clamp to realistic platform height range
                    measured_floor = max(-0.50, min(-0.12, measured_floor))
                    self.floor_z = 0.80 * self.floor_z + 0.20 * measured_floor

                # 3. Height filter: keep points >= 10cm above current floor_z
                z_min_thresh = self.floor_z + self.min_obs_h
                z_max_thresh = self.floor_z + self.max_obs_h
                height_mask = (z >= z_min_thresh) & (z <= z_max_thresh)

                # 4. Horizontal distance filter
                r2 = x ** 2 + y ** 2
                range_mask = (r2 <= max_range ** 2) & (r2 >= 0.04)

                # 5. Robot self-body blind zone mask
                bx_min, bx_max, by_min, by_max = self.body_box
                body_mask = (x >= bx_min) & (x <= bx_max) & (y >= by_min) & (y <= by_max)

                valid_mask = height_mask & range_mask & (~body_mask)
                if np.any(valid_mask):
                    valid_xy = np.stack([x[valid_mask], y[valid_mask]], axis=1)
                    grid_indices = np.floor(valid_xy / 0.05).astype(np.int32)
                    _, unique_idx = np.unique(grid_indices, axis=0, return_index=True)
                    live_xy = valid_xy[unique_idx]

        if extra_obs_xy is not None and len(extra_obs_xy) > 0:
            extra_arr = np.asarray(extra_obs_xy, dtype=np.float32)
            if len(live_xy) > 0:
                live_xy = np.vstack([live_xy, extra_arr])
            else:
                live_xy = extra_arr

        return self._propagate_and_merge_memory(live_xy)

    def find_most_open_passage(self, obstacle_pts: np.ndarray, target_dist: float = 1.8) -> Tuple[float, float]:
        """Find the most open local waypoint (goal_x, goal_y) for frontier hopping."""
        # Candidate angles: -75 deg to +75 deg in steps of 15 deg (11 candidates)
        angles = np.radians(np.linspace(-75.0, 75.0, 11))
        best_angle = 0.0
        best_clearance = -1.0

        for ang in angles:
            rx = math.cos(ang)
            ry = math.sin(ang)

            ray_blocked_dist = 2.5
            if len(obstacle_pts) > 0:
                proj = obstacle_pts[:, 0] * rx + obstacle_pts[:, 1] * ry
                lat = np.abs(-obstacle_pts[:, 0] * ry + obstacle_pts[:, 1] * rx)

                # Passage width: 0.26m half-width (0.52m total corridor)
                in_corridor = (proj > 0.15) & (proj < 2.5) & (lat < 0.26)
                if np.any(in_corridor):
                    ray_blocked_dist = float(np.min(proj[in_corridor]))

            forward_bonus = (1.0 - abs(ang) / math.pi) * 0.4
            score = ray_blocked_dist + forward_bonus

            if score > best_clearance:
                best_clearance = score
                best_angle = ang

        step_dist = max(1.1, min(target_dist, best_clearance - 0.20))
        goal_x = float(step_dist * math.cos(best_angle))
        goal_y = float(step_dist * math.sin(best_angle))
        return goal_x, goal_y

    def _build_debug_data(
        self,
        obstacle_pts: np.ndarray,
        front_blocked: bool,
        goal_x: float,
        goal_y: float,
        goal_type: str,
        trajectories: List,
        best_trajectory: List,
        glass_obs_xy: Optional[np.ndarray] = None,
    ) -> Dict:
        """Assemble lightweight debug telemetry payload for Web Canvas radar."""
        return {
            'obstacles': downsample_2d_points(obstacle_pts, max_cnt=80),
            'memory_obstacles': downsample_2d_points(self.memory_pts[:, :2], max_cnt=40) if len(self.memory_pts) > 0 else [],
            'glass_obstacles': downsample_2d_points(glass_obs_xy, max_cnt=60),
            'trajectories': trajectories,
            'best_trajectory': best_trajectory,
            'corridor': {
                'x_min': 0.05,
                'x_max': 1.30,
                'y_min': -round(float(self.corridor_half_width), 2),
                'y_max': round(float(self.corridor_half_width), 2),
                'blocked': bool(front_blocked)
            },
            'robot': {
                'radius': round(float(self.robot_radius), 2),
                'hard_dist': round(float(self.hard_collision_dist), 2),
                'soft_dist': round(float(self.soft_clearance_dist), 2),
            },
            'goal': {
                'x': round(float(goal_x), 2),
                'y': round(float(goal_y), 2),
                'type': goal_type
            }
        }

    def get_idle_debug_data(
        self,
        obstacle_pts: np.ndarray,
        goal_x: Optional[float] = None,
        goal_y: Optional[float] = None,
        glass_obs_xy: Optional[np.ndarray] = None,
    ) -> Dict:
        """Generate lightweight planner debug data even when robot is idle or scanning."""
        front_blocked = False
        if len(obstacle_pts) > 0:
            front_mask = (obstacle_pts[:, 0] > 0.05) & (obstacle_pts[:, 0] < 1.30) & (np.abs(obstacle_pts[:, 1]) < self.corridor_half_width)
            front_blocked = bool(np.any(front_mask))

        gx = float(goal_x) if goal_x is not None else 1.8
        gy = float(goal_y) if goal_y is not None else 0.0
        return self._build_debug_data(
            obstacle_pts=obstacle_pts,
            front_blocked=front_blocked,
            goal_x=gx,
            goal_y=gy,
            goal_type='cone' if (goal_x is not None) else 'frontier',
            trajectories=[],
            best_trajectory=[],
            glass_obs_xy=glass_obs_xy,
        )

    def plan(
        self,
        goal_x: float,
        goal_y: float,
        obstacle_pts: np.ndarray,
        has_visual_target: bool = True,
        glass_obs_xy: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float, Dict]:
        """Compute the optimal (vx, 0, wz) with calibrated doorway clearance & smooth arc detour."""
        now = time.time()

        # 0. Exclude points belonging to the target traffic cone itself
        if has_visual_target and len(obstacle_pts) > 0:
            dist_to_cone = np.hypot(obstacle_pts[:, 0] - goal_x, obstacle_pts[:, 1] - goal_y)
            obstacle_pts = obstacle_pts[dist_to_cone > 0.38]
            if len(self.memory_pts) > 0:
                mem_dist_to_cone = np.hypot(self.memory_pts[:, 0] - goal_x, self.memory_pts[:, 1] - goal_y)
                self.memory_pts = self.memory_pts[mem_dist_to_cone > 0.38]

        goal_dist = math.hypot(goal_x, goal_y)
        goal_angle = math.atan2(goal_y, goal_x)

        # 1. Front corridor check
        min_front_obs_dist = 99.0
        min_core_obs_dist = 99.0
        front_blocked = False
        left_obs_count = 0
        right_obs_count = 0
        side_obstacle_still_present = False

        if len(obstacle_pts) > 0:
            front_mask = (obstacle_pts[:, 0] > 0.05) & (obstacle_pts[:, 0] < 1.30) & (np.abs(obstacle_pts[:, 1]) < self.corridor_half_width)
            if np.any(front_mask):
                front_pts = obstacle_pts[front_mask]
                min_front_obs_dist = float(np.min(front_pts[:, 0]))
                if min_front_obs_dist < 1.10 and min_front_obs_dist < (goal_dist - 0.20):
                    front_blocked = True

            core_mask = (obstacle_pts[:, 0] > 0.05) & (obstacle_pts[:, 0] < 0.90) & (np.abs(obstacle_pts[:, 1]) < 0.20)
            if np.any(core_mask):
                min_core_obs_dist = float(np.min(obstacle_pts[core_mask, 0]))

            left_mask = (obstacle_pts[:, 0] > 0.0) & (obstacle_pts[:, 0] < 1.4) & (obstacle_pts[:, 1] > 0.0) & (obstacle_pts[:, 1] < 0.75)
            right_mask = (obstacle_pts[:, 0] > 0.0) & (obstacle_pts[:, 0] < 1.4) & (obstacle_pts[:, 1] < 0.0) & (obstacle_pts[:, 1] > -0.75)
            left_obs_count = int(np.sum(left_mask))
            right_obs_count = int(np.sum(right_mask))

            flank_mask = (obstacle_pts[:, 0] > 0.0) & (obstacle_pts[:, 0] < 0.60) & (np.abs(obstacle_pts[:, 1]) < 0.45)
            if np.sum(flank_mask) >= 4:
                side_obstacle_still_present = True

        # 2. Smooth Detour & Pass-Through State Machine
        if front_blocked:
            self.detour_active = True
            self.pass_through_until = 0.0
            if self.locked_detour_dir == 0.0:
                self.locked_detour_dir = 1.0 if left_obs_count < right_obs_count else -1.0
        else:
            if self.detour_active:
                if self.pass_through_until == 0.0:
                    self.pass_through_until = now + 1.5
                elif (now >= self.pass_through_until) and (not side_obstacle_still_present):
                    self.detour_active = False
                    self.pass_through_until = 0.0
                elif has_visual_target and goal_dist < 1.45 and min_front_obs_dist > goal_dist:
                    self.detour_active = False
                    self.pass_through_until = 0.0

        in_pass_through = self.detour_active and (not front_blocked)

        # 3. Direct Visual Alignment when obstacle is cleared and cone is in sight
        if (not self.detour_active) and has_visual_target and abs(goal_angle) > 0.28 and min_core_obs_dist > 0.50:
            align_wz = max(-0.32, min(0.32, 0.85 * goal_angle))
            if abs(align_wz) < 0.16:
                align_wz = math.copysign(0.16, goal_angle)
            align_vx = 0.05 if goal_dist > 1.10 else 0.0

            debug_data = self._build_debug_data(
                obstacle_pts=obstacle_pts,
                front_blocked=front_blocked,
                goal_x=goal_x,
                goal_y=goal_y,
                goal_type='cone' if has_visual_target else 'frontier',
                trajectories=[],
                best_trajectory=[[0.0, 0.0], [round(align_vx * 0.5, 2), round(align_wz * 0.2, 2)]],
                glass_obs_xy=glass_obs_xy,
            )

            info = {
                'min_front_dist': min_front_obs_dist,
                'obstacle_count': len(obstacle_pts),
                'memory_count': len(self.memory_pts),
                'valid_forward_count': 1,
                'is_detouring': False,
                'detour_active': False,
                'in_pass_through': False,
                'side_obs': side_obstacle_still_present,
                'locked_dir': 'None',
                'status': 'normal',
                'planner_debug': debug_data
            }
            self.last_wz = align_wz
            self.last_cmd_vx = align_vx
            self.last_cmd_wz = align_wz
            return align_vx, 0.0, align_wz, info

        if in_pass_through:
            eff_goal_x = 1.5
            eff_goal_y = 0.08 * self.locked_detour_dir
        else:
            eff_goal_x = goal_x
            eff_goal_y = goal_y

        eff_goal_angle = math.atan2(eff_goal_y, eff_goal_x)
        time_steps = np.arange(self.dt, self.predict_time + self.dt, self.dt)

        best_cmd = (0.0, 0.0, 0.0)
        best_cost = float('inf')
        best_traj_pts = []
        valid_forward_count = 0
        candidate_trajs = []

        w_heading = 2.0
        w_dist_to_goal = 2.0
        w_speed = 2.0

        has_obstacles = (len(obstacle_pts) > 0)

        for vx in self.vx_samples:
            for wz in self.wz_samples:
                if vx == 0.0 and abs(wz) < 0.01:
                    continue

                thetas = wz * time_steps
                traj_x = vx * time_steps * np.cos(thetas * 0.5)
                traj_y = vx * time_steps * np.sin(thetas * 0.5)
                traj_pts = np.stack([traj_x, traj_y], axis=1)

                # 下采样轨迹点供前端绘制（保留 5 个点）
                sampled_steps = traj_pts[::2] if len(traj_pts) >= 4 else traj_pts
                simple_traj = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in sampled_steps]
                candidate_trajs.append(simple_traj)

                min_clearance = 99.0

                if has_obstacles:
                    diff = traj_pts[:, np.newaxis, :] - obstacle_pts[np.newaxis, :, :]
                    dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
                    min_clearance = float(np.min(dists))

                    # Hard collision check
                    if min_clearance < self.hard_collision_dist:
                        continue

                if vx > 0.05:
                    valid_forward_count += 1

                end_x, end_y = traj_pts[-1, 0], traj_pts[-1, 1]
                rem_dist = math.hypot(eff_goal_x - end_x, eff_goal_y - end_y)

                end_heading = math.atan2(end_y, end_x) if abs(end_x) > 0.05 else thetas[-1]
                heading_err = abs(math.atan2(math.sin(eff_goal_angle - end_heading), math.cos(eff_goal_angle - end_heading)))

                # Soft clearance penalty
                clearance_penalty = 0.0
                if min_clearance < self.soft_clearance_dist:
                    clearance_penalty = (self.soft_clearance_dist - min_clearance) * 4.5

                detour_cost = 0.0
                if front_blocked and self.locked_detour_dir != 0.0:
                    if wz * self.locked_detour_dir < -0.05:
                        detour_cost += 35.0
                    elif wz * self.locked_detour_dir >= 0.15:
                        detour_cost -= 8.0
                    if abs(wz) < 0.08:
                        detour_cost += 12.0
                elif in_pass_through:
                    if wz * self.locked_detour_dir < -0.10:
                        detour_cost += 20.0
                    if vx >= 0.14:
                        detour_cost -= 6.0

                detour_cost += abs(wz - self.last_wz) * 2.0

                cost = (
                    w_heading * heading_err
                    + w_dist_to_goal * rem_dist
                    + clearance_penalty
                    + detour_cost
                    - w_speed * vx
                )

                if cost < best_cost:
                    best_cost = cost
                    best_cmd = (vx, 0.0, wz)
                    best_traj_pts = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in traj_pts]

        # 4. Only force slow rotation if core is strictly blocked (<0.50m) or 0 forward paths exist
        if front_blocked and (valid_forward_count == 0 or min_core_obs_dist < 0.50):
            turn_dir = 0.30 if self.locked_detour_dir >= 0 else -0.30
            fwd_crawl = 0.06 if min_core_obs_dist > self.hard_collision_dist + 0.10 else 0.0
            best_cmd = (fwd_crawl, 0.0, turn_dir)
            status_str = 'continuous_turning_for_passage'
            # 生成原地旋转的轨迹提示点
            best_traj_pts = [[0.0, 0.0], [0.1, round(turn_dir * 0.2, 2)]]
        elif in_pass_through or self.detour_active:
            status_str = 'detouring_along_passage'
        else:
            if has_visual_target and goal_dist < 1.15:
                best_cmd = (min(best_cmd[0], 0.10), 0.0, best_cmd[2])
            status_str = 'normal'

        # 抽稀候选轨迹数（最多传 20 条），避免前端渲染和网络冗余
        if len(candidate_trajs) > 20:
            c_step = max(1, len(candidate_trajs) // 20)
            candidate_trajs = candidate_trajs[::c_step][:20]

        debug_data = self._build_debug_data(
            obstacle_pts=obstacle_pts,
            front_blocked=front_blocked,
            goal_x=eff_goal_x,
            goal_y=eff_goal_y,
            goal_type='cone' if has_visual_target else 'frontier',
            trajectories=candidate_trajs,
            best_trajectory=best_traj_pts,
            glass_obs_xy=glass_obs_xy,
        )

        info = {
            'min_front_dist': min_front_obs_dist,
            'obstacle_count': len(obstacle_pts),
            'memory_count': len(self.memory_pts),
            'valid_forward_count': valid_forward_count,
            'is_detouring': self.detour_active,
            'detour_active': self.detour_active,
            'in_pass_through': in_pass_through,
            'side_obs': side_obstacle_still_present,
            'locked_dir': 'Left' if self.locked_detour_dir > 0 else ('Right' if self.locked_detour_dir < 0 else 'None'),
            'status': status_str,
            'planner_debug': debug_data
        }

        self.last_wz = best_cmd[2]
        self.last_cmd_vx = best_cmd[0]
        self.last_cmd_wz = best_cmd[2]
        return best_cmd[0], 0.0, best_cmd[2], info
