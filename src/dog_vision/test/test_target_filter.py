import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from dog_vision.target_filter import DetectionBox, TargetFilter


def test_target_filter_confidence_and_size():
    tf = TargetFilter(min_confidence=0.60, min_box_pixels=10)
    # Low confidence
    b1 = DetectionBox(10, 10, 50, 50, 0.40, "orange_box")
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    assert tf.validate(b1, img) is None

    # Too small
    b2 = DetectionBox(10, 10, 15, 15, 0.85, "orange_box")
    assert tf.validate(b2, img) is None


def test_target_filter_color_discrimination():
    tf = TargetFilter(min_confidence=0.60, min_orange_ratio=0.30)
    img_orange = np.zeros((100, 100, 3), dtype=np.uint8)
    # BGR for orange: B=0, G=140, R=255
    img_orange[:] = [0, 140, 255]

    box = DetectionBox(10, 10, 80, 80, 0.85, "orange_box")
    val_box = tf.validate(box, img_orange)
    assert val_box is not None
    assert val_box.orange_ratio > 0.50

    # Distractor: grey box / wall
    img_grey = np.full((100, 100, 3), 128, dtype=np.uint8)
    assert tf.validate(box, img_grey) is None


def test_target_filter_traffic_cone():
    tf = TargetFilter(min_confidence=0.60)
    # Synthesize traffic cone pattern: 100 high x 40 wide (aspect ratio 2.5)
    # 50% orange (BGR: 0, 100, 240), 50% white stripe (BGR: 240, 240, 240)
    img_cone = np.zeros((100, 40, 3), dtype=np.uint8)
    img_cone[0:30, :] = [0, 100, 240]    # orange top
    img_cone[30:60, :] = [240, 240, 240] # white stripe
    img_cone[60:100, :] = [0, 100, 240]  # orange bottom

    box = DetectionBox(0, 0, 40, 100, 0.88, "traffic_cone")
    val = tf.validate(box, img_cone)
    assert val is not None
    assert val.class_name == "traffic_cone"
    assert val.orange_ratio > 0.40

    # Distractor: square green box
    img_square_green = np.zeros((100, 100, 3), dtype=np.uint8)
    img_square_green[:] = [0, 255, 0]
    box_bad = DetectionBox(0, 0, 100, 100, 0.88, "traffic_cone")
    assert tf.validate(box_bad, img_square_green) is None
