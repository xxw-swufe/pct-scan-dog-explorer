import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import numpy as np
import pytest
from unittest.mock import MagicMock

from dog_vision.rtsp_camera_node import FreshRTSPCapture, numpy_to_imgmsg


def test_numpy_to_imgmsg_performance():
    # Test 1080p frame conversion speed
    h, w = 1080, 1920
    dummy_frame = np.zeros((h, w, 3), dtype=np.uint8)

    t0 = time.perf_counter()
    msg = numpy_to_imgmsg(dummy_frame, encoding='bgr8')
    dt_ms = (time.perf_counter() - t0) * 1000.0

    assert msg.height == 1080
    assert msg.width == 1920
    assert msg.encoding == 'bgr8'
    assert len(msg.data) == h * w * 3
    # Must be fast (< 50ms on any machine, definitely not 1000ms assertion loop)
    assert dt_ms < 50.0, f"numpy_to_imgmsg took {dt_ms:.1f}ms, expected < 50ms"


def test_fresh_rtsp_capture_mock():
    capture = FreshRTSPCapture("rtsp://mock_stream")

    # Mock cv2.VideoCapture with continuous frames
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    test_frame = np.ones((100, 100, 3), dtype=np.uint8) * 42
    mock_cap.read.return_value = (True, test_frame)

    capture.cap = mock_cap
    capture.start()

    time.sleep(0.05)
    latest = capture.get_latest_frame(max_age_sec=1.0)
    assert latest is not None
    assert np.array_equal(latest, test_frame)

    capture.release()
    assert not capture.running
