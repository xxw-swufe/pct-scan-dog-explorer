#!/usr/bin/env python3
"""Glass Risk & LiDAR Geometric Fusion Module for Autonomous Exploration.

Bridges desktop/remote 2D glass segmentation risks (normalized image boxes) with
onboard Livox Mid-360 3D LiDAR point clouds and calibrated camera geometry:
1. Filters high-elevation reflections (e.g. ceiling/counter-top edges above horizon).
2. Cross-checks LiDAR returns inside the risk interval:
   - Dense close returns mean an opaque solid obstacle already handled by LiDAR.
   - Sparse/penetrating returns confirm transparent glass.
3. Estimates metric glass distance from adjacent door-frame LiDAR returns or
   conservative ground-plane projection from the risk bottom edge.
4. Generates virtual 2D glass wall obstacle points in the robot horizontal frame
   for LocalDWAPlanner + Web radar visualization, plus virtual test injection
   and stale-heartbeat safety watchdog.
"""

import math
import threading
import time
from typing import Dict, List, Optional, Tuple
import numpy as np


class GlassFusionManager:
    """Thread-safe glass risk fusion, distance estimation, and virtual obstacle generator."""

    VALID_MODES = ('off', 'observe', 'avoid')

    def __init__(
        self,
        fx: float = 790.0,
        fy: float = 790.0,
        cx: float = 960.0,
        cy: float = 540.0,
        img_w: int = 1920,
        img_h: int = 1080,
        delta_x: float = 0.26,
        delta_y: float = 0.00,
        delta_z: float = -0.12,
    ):
        self._lock = threading.Lock()

        # Camera intrinsics & extrinsics aligned with LidarCameraLocalizer
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.delta_x = float(delta_x)
        self.delta_y = float(delta_y)
        self.delta_z = float(delta_z)

        # Operating mode: 'off' | 'observe' | 'avoid'
        self.mode: str = 'observe'

        # Tunable fusion parameters
        self.max_glass_range: float = 1.85       # Max distance (m) to inject DWA virtual wall
        self.default_glass_dist: float = 1.20    # Conservative fallback distance (m)
        self.confirm_frames: int = 2             # Consecutive detections required to confirm
        self.min_v_bottom: float = 0.46          # Reject detections completely above horizon
        self.min_p90_score: float = 0.847        # Minimum component P90 confidence
        self.stale_timeout_s: float = 1.20       # Heartbeat watchdog threshold in 'avoid' mode
        self.fail_closed_on_timeout: bool = True # Pause forward exploration if stream drops in 'avoid'

        # Telemetry & heartbeat state
        self.last_msg_time: float = 0.0
        self.ever_received_stream: bool = False
        self.last_source: str = '--'
        self.last_session_id: str = ''
        self.last_seq: int = 0
        self.last_frame_age_ms: Optional[float] = None
        self.raw_components: List[Dict] = []

        # Temporal confirmation & hold state (direction bucket -> streak count)
        self._sector_streaks: Dict[int, int] = {}
        self._active_glass_walls: List[Dict] = []
        self._active_until: float = 0.0

        # Virtual test glass wall injection (for testing in glass-free rooms)
        self._virtual_wall: Optional[Dict] = None  # {'dist': m, 'half_width': m, 'until': ts}

    def set_mode(self, mode: str) -> str:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid glass fusion mode: {mode}")
        with self._lock:
            self.mode = mode
            if mode == 'off':
                self._sector_streaks.clear()
                self._active_glass_walls = []
                self._active_until = 0.0
        return self.mode

    def get_params(self) -> Dict[str, float]:
        with self._lock:
            return {
                'glass_max_range': round(self.max_glass_range, 2),
                'glass_default_dist': round(self.default_glass_dist, 2),
                'glass_confirm_frames': int(self.confirm_frames),
                'glass_min_v_bottom': round(self.min_v_bottom, 2),
                'glass_stale_timeout_s': round(self.stale_timeout_s, 2),
            }

    def update_params(self, params: Dict) -> Dict[str, float]:
        with self._lock:
            if 'glass_max_range' in params:
                self.max_glass_range = max(0.8, min(3.5, float(params['glass_max_range'])))
            if 'glass_default_dist' in params:
                self.default_glass_dist = max(0.6, min(2.5, float(params['glass_default_dist'])))
            if 'glass_confirm_frames' in params:
                self.confirm_frames = max(1, min(6, int(round(float(params['glass_confirm_frames'])))))
            if 'glass_min_v_bottom' in params:
                self.min_v_bottom = max(0.25, min(0.80, float(params['glass_min_v_bottom'])))
            if 'glass_stale_timeout_s' in params:
                self.stale_timeout_s = max(0.4, min(5.0, float(params['glass_stale_timeout_s'])))
        return self.get_params()

    def inject_virtual_glass(self, dist_m: float = 1.10, half_width_m: float = 0.45, duration_s: float = 15.0):
        """Inject a synthetic glass wall straight ahead for glass-free indoor validation."""
        now = time.time()
        with self._lock:
            self._virtual_wall = {
                'dist': max(0.5, min(2.5, float(dist_m))),
                'half_width': max(0.15, min(1.2, float(half_width_m))),
                'until': now + max(1.0, float(duration_s)),
            }

    def clear_virtual_glass(self):
        with self._lock:
            self._virtual_wall = None

    def ingest_risk(self, payload: Dict, receive_ts: Optional[float] = None):
        """Ingest glass risk JSON pushed from desktop CUDA inference bridge."""
        now = receive_ts if receive_ts is not None else time.time()
        comps = payload.get('components', [])
        if not isinstance(comps, list):
            comps = []

        cleaned: List[Dict] = []
        for c in comps:
            try:
                u_min = max(0.0, min(1.0, float(c['u_min'])))
                u_max = max(0.0, min(1.0, float(c['u_max'])))
                v_min = max(0.0, min(1.0, float(c.get('v_min', 0.0))))
                v_max = max(0.0, min(1.0, float(c.get('v_max', 1.0))))
                p90 = float(c.get('p90', 1.0))
                area_frac = float(c.get('area_frac', 0.01))
                if u_max > u_min and v_max > v_min:
                    cleaned.append({
                        'u_min': u_min,
                        'u_max': u_max,
                        'v_min': v_min,
                        'v_max': v_max,
                        'p90': p90,
                        'area_frac': area_frac,
                    })
            except (KeyError, TypeError, ValueError):
                continue

        with self._lock:
            self.last_msg_time = now
            self.ever_received_stream = True
            self.last_source = str(payload.get('source', 'desktop_cuda'))
            self.last_session_id = str(payload.get('session_id', ''))
            self.last_seq = int(payload.get('seq', 0))
            age_ms = payload.get('frame_age_ms')
            self.last_frame_age_ms = float(age_ms) if age_ms is not None else None
            self.raw_components = cleaned

            # Update per-bucket streak counts (~10 deg horizontal buckets across image)
            current_buckets = set()
            for c in cleaned:
                if c['v_max'] < self.min_v_bottom or c['p90'] < self.min_p90_score:
                    continue
                u_mid = 0.5 * (c['u_min'] + c['u_max'])
                bucket = int(u_mid * 8.0)
                current_buckets.add(bucket)

            new_streaks: Dict[int, int] = {}
            for b in current_buckets:
                new_streaks[b] = min(20, self._sector_streaks.get(b, 0) + 1)
            self._sector_streaks = new_streaks

    def _project_lidar_horizontal(
        self, cloud_pts: Optional[np.ndarray], lidar_pitch_rad: float, floor_z: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project leveled LiDAR obstacle points into normalized camera u_norm [0, 1] and horizontal (x, y)."""
        if cloud_pts is None or len(cloud_pts) == 0:
            empty = np.empty((0,), dtype=np.float32)
            return empty, empty, empty

        xl = cloud_pts[:, 0]
        yl = cloud_pts[:, 1]
        zl = cloud_pts[:, 2]

        cos_p = math.cos(lidar_pitch_rad)
        sin_p = math.sin(lidar_pitch_rad)
        x = -cos_p * xl + sin_p * zl
        y = -yl
        z = +sin_p * xl + cos_p * zl

        # Keep valid forward points above floor (excluding ceiling/floor)
        mask = (
            (x > 0.35) & (x < 4.5)
            & (z >= floor_z + 0.12) & (z <= floor_z + 0.95)
        )
        if not np.any(mask):
            empty = np.empty((0,), dtype=np.float32)
            return empty, empty, empty

        x_v = x[mask]
        y_v = y[mask]

        dx = x_v - self.delta_x
        dy = y_v - self.delta_y
        valid_dx = dx > 0.25
        if not np.any(valid_dx):
            empty = np.empty((0,), dtype=np.float32)
            return empty, empty, empty

        x_v = x_v[valid_dx]
        y_v = y_v[valid_dx]
        dx = dx[valid_dx]
        dy = dy[valid_dx]

        # x_opt = -y_body -> u = cx - fx * (dy / dx)
        u_norm = (self.cx - self.fx * (dy / dx)) / float(self.img_w)
        in_fov = (u_norm >= -0.08) & (u_norm <= 1.08)
        return u_norm[in_fov], dx[in_fov], dy[in_fov]

    def _estimate_component_distance(
        self,
        comp: Dict,
        u_pts: np.ndarray,
        dx_pts: np.ndarray,
        dy_pts: np.ndarray,
        floor_z: float,
    ) -> Tuple[Optional[float], str]:
        """Estimate camera-relative distance to risk component; returns (None, reason) if filtered as opaque solid."""
        u_min, u_max, v_max = comp['u_min'], comp['u_max'], comp['v_max']

        if len(u_pts) > 0:
            # 1. Check dense opaque obstacle already visible to LiDAR inside risk span
            span = max(0.02, u_max - u_min)
            inner_lo = u_min + 0.15 * span
            inner_hi = u_max - 0.15 * span
            inner_mask = (u_pts >= inner_lo) & (u_pts <= inner_hi)
            if int(np.sum(inner_mask)) >= 5:
                inner_dists = np.hypot(dx_pts[inner_mask], dy_pts[inner_mask])
                near_d = float(np.percentile(inner_dists, 25))
                if near_d < 1.65:
                    # Solid obstacle already seen by LiDAR (e.g. counter/wall reflection)
                    return None, 'filtered_solid_lidar'

            # 2. Estimate glass plane distance from left/right adjacent frame edges
            left_edge = (u_pts >= max(-0.05, u_min - 0.08)) & (u_pts <= u_min + 0.02)
            right_edge = (u_pts >= u_max - 0.02) & (u_pts <= min(1.05, u_max + 0.08))
            edge_mask = left_edge | right_edge
            if int(np.sum(edge_mask)) >= 3:
                edge_dists = np.hypot(dx_pts[edge_mask], dy_pts[edge_mask])
                valid_edge = edge_dists[(edge_dists >= 0.35) & (edge_dists <= 3.60)]
                if len(valid_edge) >= 3:
                    d_frame = float(np.percentile(valid_edge, 20))
                    return d_frame, 'frame_lidar'

        # 3. Ground-plane projection fallback from bottom edge of glass mask
        v_px = v_max * float(self.img_h)
        if v_px > (self.cy + 25.0):
            cam_height = max(0.16, min(0.55, -floor_z + self.delta_z))
            d_ground = (cam_height * self.fy) / (v_px - self.cy)
            d_ground = max(0.65, min(3.50, d_ground))
            return float(d_ground), 'ground_proj'

        return float(self.default_glass_dist), 'conservative_default'

    def _sample_glass_arc(self, theta_left: float, theta_right: float, dist_m: float, step_m: float = 0.06) -> List[List[float]]:
        """Generate virtual obstacle points along the glass chord/arc in body frame."""
        # Ensure theta_right <= theta_left (left is +theta, right is -theta)
        t_lo = min(theta_left, theta_right)
        t_hi = max(theta_left, theta_right)
        arc_len = max(0.10, dist_m * (t_hi - t_lo))
        n_pts = max(3, min(40, int(math.ceil(arc_len / step_m)) + 1))

        pts = []
        for th in np.linspace(t_lo, t_hi, n_pts):
            gx = self.delta_x + dist_m * math.cos(th)
            gy = self.delta_y + dist_m * math.sin(th)
            pts.append([float(gx), float(gy)])
        return pts

    def evaluate(
        self,
        cloud_pts: Optional[np.ndarray],
        lidar_pitch_rad: float,
        floor_z: float,
    ) -> Dict:
        """Compute active virtual glass obstacle points and telemetry status."""
        now = time.time()
        with self._lock:
            mode = self.mode
            raw_comps = list(self.raw_components)
            streaks = dict(self._sector_streaks)
            last_msg = self.last_msg_time
            ever_recv = self.ever_received_stream
            virtual_wall = dict(self._virtual_wall) if self._virtual_wall else None
            max_range = self.max_glass_range
            min_v_bot = self.min_v_bottom
            min_p90 = self.min_p90_score
            confirm_req = self.confirm_frames
            stale_lim = self.stale_timeout_s
            fail_closed = self.fail_closed_on_timeout
            last_age_ms = self.last_frame_age_ms
            last_src = self.last_source
            last_seq = self.last_seq

        if mode == 'off':
            return {
                'mode': 'off',
                'virtual_points': np.empty((0, 2), dtype=np.float32),
                'inject_to_dwa': False,
                'stale_stop': False,
                'stream_online': False,
                'stream_age_s': None,
                'last_frame_age_ms': None,
                'walls': [],
                'filtered_count': 0,
                'source': '--',
                'seq': 0,
            }

        pts_list: List[List[float]] = []
        walls_meta: List[Dict] = []
        filtered_count = 0

        # Check active virtual test wall first (works even without desktop stream)
        if virtual_wall is not None:
            if now <= virtual_wall['until']:
                dist_v = virtual_wall['dist']
                hw_v = virtual_wall['half_width']
                n_v = max(5, int(math.ceil((2.0 * hw_v) / 0.05)) + 1)
                for yy in np.linspace(-hw_v, hw_v, n_v):
                    pts_list.append([dist_v, float(yy)])
                walls_meta.append({
                    'dist': round(dist_v, 2),
                    'theta_left': round(math.atan2(hw_v, dist_v), 2),
                    'theta_right': round(math.atan2(-hw_v, dist_v), 2),
                    'source': 'virtual_test',
                })
            else:
                with self._lock:
                    self._virtual_wall = None

        stream_age = (now - last_msg) if last_msg > 0 else None
        stream_fresh = (stream_age is not None) and (stream_age <= stale_lim)

        # Evaluate real desktop detections if stream is fresh
        if stream_fresh and len(raw_comps) > 0:
            u_pts, x_pts, y_pts = self._project_lidar_horizontal(cloud_pts, lidar_pitch_rad, floor_z)
            for c in raw_comps:
                if c['v_max'] < min_v_bot or c['p90'] < min_p90:
                    filtered_count += 1
                    continue

                u_mid = 0.5 * (c['u_min'] + c['u_max'])
                bucket = int(u_mid * 8.0)
                if streaks.get(bucket, 0) < confirm_req:
                    continue

                est_dist, dist_src = self._estimate_component_distance(c, u_pts, x_pts, y_pts, floor_z)
                if est_dist is None:
                    filtered_count += 1
                    continue

                # Convert horizontal pixel interval [u_min, u_max] -> robot bearing [theta_left, theta_right]
                u_l_px = c['u_min'] * float(self.img_w)
                u_r_px = c['u_max'] * float(self.img_w)
                theta_left = math.atan2(self.cx - u_l_px, self.fx)
                theta_right = math.atan2(self.cx - u_r_px, self.fx)

                walls_meta.append({
                    'dist': round(est_dist, 2),
                    'theta_left': round(theta_left, 2),
                    'theta_right': round(theta_right, 2),
                    'source': dist_src,
                    'in_range': est_dist <= max_range,
                })

                if est_dist <= max_range:
                    pts_list.extend(self._sample_glass_arc(theta_left, theta_right, est_dist))

        virtual_pts = (
            np.array(pts_list, dtype=np.float32)
            if len(pts_list) > 0
            else np.empty((0, 2), dtype=np.float32)
        )

        # Fail-closed stop only triggers in 'avoid' mode if desktop stream went stale
        # (does NOT trigger if virtual wall test is active without desktop stream)
        stale_stop = (
            mode == 'avoid'
            and fail_closed
            and (virtual_wall is None)
            and (not stream_fresh)
            and ever_recv
        )

        return {
            'mode': mode,
            'virtual_points': virtual_pts,
            'inject_to_dwa': (mode in ('avoid',)) and len(virtual_pts) > 0,
            'stale_stop': stale_stop,
            'stream_online': stream_fresh,
            'stream_age_s': round(stream_age, 2) if stream_age is not None else None,
            'last_frame_age_ms': round(last_age_ms, 1) if last_age_ms is not None else None,
            'walls': walls_meta,
            'filtered_count': filtered_count,
            'source': last_src,
            'seq': last_seq,
        }
