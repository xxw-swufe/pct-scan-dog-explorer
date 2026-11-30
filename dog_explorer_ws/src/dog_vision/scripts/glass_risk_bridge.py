#!/usr/bin/env python3
"""Desktop CUDA Glass Risk Bridge for ZSL-1 Autonomous Exploration.

Runs ZSL-GLASS-RISK-v1 (frozen R55 GlassSemNet + R53_C head) on the desktop RTX GPU,
fetches clean camera frames from the robot's /api/raw_snapshot (or replays a local
video/image for indoor glass-free testing), extracts verified risk bounding components,
and pushes lightweight fusion telemetry back to /api/glass_risk.

Does NOT modify any file inside /home/w/桌面/ZSL-GLASS-RISK-v1.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_GLASS_PKG_DIR = Path('/home/w/桌面/ZSL-GLASS-RISK-v1')


def load_risk_model_and_config(pkg_dir: Path):
    """Import frozen RiskModel and config.json from ZSL-GLASS-RISK-v1 without modifying it."""
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"Glass package directory not found: {pkg_dir}")
    pkg_str = str(pkg_dir.resolve())
    if pkg_str not in sys.path:
        sys.path.insert(0, pkg_str)

    from zsl_glass_v1.model import RiskModel

    cfg_path = pkg_dir / 'zsl_glass_v1' / 'config.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    model = RiskModel()
    # Warmup CUDA/TF32 kernels
    dummy = np.zeros((540, 960, 3), dtype=np.uint8)
    for _ in range(3):
        model.scores(dummy)
    return model, cfg


def extract_glass_components(scores: np.ndarray, cfg: Dict) -> List[Dict]:
    """Apply frozen R55 component thresholds to scores[0] and return normalized boxes."""
    prob = np.asarray(scores[0], dtype=np.float32)
    h, w = prob.shape
    raw_mask = (prob >= 0.5).astype(np.uint8)
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, 8)

    min_area = float(cfg.get('minimum_area_fraction', 0.002))
    min_w = float(cfg.get('minimum_width_fraction', 0.025))
    min_h = float(cfg.get('minimum_height_fraction', 0.05))
    min_mean = float(cfg.get('minimum_mean_raw_sigmoid', 0.60))
    min_p90 = float(cfg.get('minimum_p90_raw_sigmoid', 0.847))

    components: List[Dict] = []
    for idx in range(1, n_comp):
        x, y, bw, bh, area = map(int, stats[idx])
        area_frac = area / float(w * h)
        w_frac = bw / float(w)
        h_frac = bh / float(h)
        if area_frac < min_area or w_frac < min_w or h_frac < min_h:
            continue

        comp_pixels = prob[labels == idx]
        mean_val = float(comp_pixels.mean())
        p90_val = float(np.percentile(comp_pixels, 90))
        if mean_val < min_mean or p90_val < min_p90:
            continue

        components.append({
            'u_min': round(x / float(w), 4),
            'u_max': round((x + bw) / float(w), 4),
            'v_min': round(y / float(h), 4),
            'v_max': round((y + bh) / float(h), 4),
            'area_frac': round(area_frac, 4),
            'p90': round(p90_val, 4),
        })

    return components


def fetch_robot_raw_frame(robot_url: str, timeout: float = 0.8) -> Tuple[Optional[np.ndarray], int]:
    """Fetch clean latest BGR->RGB frame and its frame sequence from /api/raw_snapshot."""
    url = robot_url.rstrip('/') + '/api/raw_snapshot?t=' + str(int(time.time() * 1000))
    req = urllib.request.Request(url, method='GET')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 204:
                return None, 0
            seq = int(resp.headers.get('X-Frame-Seq', '0'))
            buf = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        return None, -1

    if not buf:
        return None, 0
    bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None, 0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, seq


def post_glass_risk(robot_url: str, payload: Dict, timeout: float = 0.5) -> bool:
    """Push glass fusion JSON payload to robot /api/glass_risk."""
    url = robot_url.rstrip('/') + '/api/glass_risk'
    data = json.dumps(payload, separators=(',', ':')).encode('utf-8')
    req = urllib.request.Request(
        url, data=data, method='POST', headers={'Content-Type': 'application/json'}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def run_live_robot_loop(model, cfg: Dict, robot_url: str, max_hz: float = 8.0):
    """Continuously pull latest clean camera frame from robot, infer, and push back."""
    session_id = uuid.uuid4().hex[:12]
    seq_out = 0
    last_frame_seq = 0
    min_period = 1.0 / max(1.0, max_hz)
    print(f"[GlassBridge] Live bridge started -> {robot_url} (session={session_id})")

    while True:
        t0 = time.monotonic()
        rgb, frame_seq = fetch_robot_raw_frame(robot_url)
        if rgb is None:
            # No new frame or robot temporarily unreachable
            time.sleep(0.08 if frame_seq == 0 else 0.30)
            continue

        if frame_seq > 0 and frame_seq == last_frame_seq:
            time.sleep(0.025)
            continue
        last_frame_seq = frame_seq

        scores = model.scores(rgb)
        comps = extract_glass_components(scores, cfg)
        infer_ms = (time.monotonic() - t0) * 1000.0
        seq_out += 1

        payload = {
            'schema': 'zsl.glass_fusion.v1',
            'session_id': session_id,
            'seq': seq_out,
            'frame_seq': frame_seq,
            'frame_age_ms': round(infer_ms, 1),
            'components': comps,
            'source': 'desktop_cuda_live',
        }
        ok = post_glass_risk(robot_url, payload)
        if seq_out % 10 == 0 or len(comps) > 0:
            print(
                f"[GlassBridge] seq={seq_out} frame={frame_seq} infer={infer_ms:.1f}ms "
                f"comps={len(comps)} push={'OK' if ok else 'FAIL'}"
            )

        elapsed = time.monotonic() - t0
        if elapsed < min_period:
            time.sleep(min_period - elapsed)


def run_video_replay_loop(model, cfg: Dict, video_path: Path, robot_url: Optional[str], loop: bool, max_hz: float):
    """Replay a recorded glass video and push real detections to robot for indoor fusion testing."""
    session_id = uuid.uuid4().hex[:12]
    seq_out = 0
    min_period = 1.0 / max(1.0, max_hz)
    print(f"[GlassBridge] Video replay started: {video_path} -> {robot_url or 'DRY_RUN'}")

    while True:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        try:
            frame_idx = 0
            while True:
                t0 = time.monotonic()
                ok, bgr = cap.read()
                if not ok:
                    break
                frame_idx += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                scores = model.scores(rgb)
                comps = extract_glass_components(scores, cfg)
                infer_ms = (time.monotonic() - t0) * 1000.0
                seq_out += 1

                payload = {
                    'schema': 'zsl.glass_fusion.v1',
                    'session_id': session_id,
                    'seq': seq_out,
                    'frame_seq': frame_idx,
                    'frame_age_ms': round(infer_ms, 1),
                    'components': comps,
                    'source': 'desktop_video_replay',
                }
                pushed = post_glass_risk(robot_url, payload) if robot_url else True
                if seq_out % 10 == 0 or len(comps) > 0:
                    print(
                        f"[GlassBridge-Replay] seq={seq_out} vid_frame={frame_idx} infer={infer_ms:.1f}ms "
                        f"comps={len(comps)} push={'OK' if pushed else 'FAIL'}"
                    )
                elapsed = time.monotonic() - t0
                if elapsed < min_period:
                    time.sleep(min_period - elapsed)
        finally:
            cap.release()
        if not loop:
            break


def main():
    parser = argparse.ArgumentParser(description='Desktop CUDA Glass Risk Bridge for dog_vision')
    parser.add_argument('--glass-pkg', type=Path, default=DEFAULT_GLASS_PKG_DIR)
    parser.add_argument('--robot-url', type=str, default='http://192.168.113.203:8088')
    parser.add_argument('--video', type=Path, default=None, help='Optional local video replay into robot')
    parser.add_argument('--image', type=Path, default=None, help='Single image dry-run check')
    parser.add_argument('--loop', action='store_true', help='Loop video replay continuously')
    parser.add_argument('--hz', type=float, default=8.0, help='Max inference frequency')
    parser.add_argument('--dry-run', action='store_true', help='Run inference without pushing to robot')
    args = parser.parse_args()

    model, cfg = load_risk_model_and_config(args.glass_pkg)
    print(f"[GlassBridge] Loaded frozen RiskModel (P90 >= {cfg['minimum_p90_raw_sigmoid']})")

    if args.image:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            raise RuntimeError(f"Cannot read image: {args.image}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.monotonic()
        scores = model.scores(rgb)
        comps = extract_glass_components(scores, cfg)
        ms = (time.monotonic() - t0) * 1000.0
        print(f"[GlassBridge-Image] {args.image.name}: {ms:.1f}ms -> {len(comps)} components: {comps}")
        return

    target_url = None if args.dry_run else args.robot_url
    if args.video:
        run_video_replay_loop(model, cfg, args.video, target_url, args.loop, args.hz)
    else:
        run_live_robot_loop(model, cfg, args.robot_url, args.hz)


if __name__ == '__main__':
    main()
