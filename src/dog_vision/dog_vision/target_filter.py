#!/usr/bin/env python3
"""Target filter and validation module for visual detection."""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class DetectionBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    confidence: float
    class_name: str
    orange_ratio: float = 0.0

    @property
    def width(self) -> int:
        return max(0, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        return max(0, self.ymax - self.ymin)

    @property
    def center(self) -> Tuple[int, int]:
        return (self.xmin + self.width // 2, self.ymin + self.height // 2)


class TargetFilter:
    def __init__(
        self,
        min_confidence: float = 0.60,
        hsv_h_min: int = 5,
        hsv_h_max: int = 25,
        hsv_s_min: int = 100,
        hsv_s_max: int = 255,
        hsv_v_min: int = 80,
        hsv_v_max: int = 255,
        min_orange_ratio: float = 0.30,
        min_box_pixels: int = 15,
    ):
        self.min_confidence = min_confidence
        self.hsv_lower = np.array([hsv_h_min, hsv_s_min, hsv_v_min], dtype=np.uint8)
        self.hsv_upper = np.array([hsv_h_max, hsv_s_max, hsv_v_max], dtype=np.uint8)
        self.min_orange_ratio = min_orange_ratio
        self.min_box_pixels = min_box_pixels

    def verify_orange_color(self, bgr_image: np.ndarray, xmin: int, ymin: int, xmax: int, ymax: int) -> float:
        """Compute the ratio of pixels matching target orange HSV range within bbox."""
        h, w = bgr_image.shape[:2]
        x1 = max(0, min(xmin, w - 1))
        x2 = max(0, min(xmax, w))
        y1 = max(0, min(ymin, h - 1))
        y2 = max(0, min(ymax, h))

        if x2 - x1 < 5 or y2 - y1 < 5:
            return 0.0

        crop = bgr_image[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        total_pixels = mask.size
        if total_pixels == 0:
            return 0.0

        orange_pixels = cv2.countNonZero(mask)
        return float(orange_pixels) / float(total_pixels)

    def validate(self, box: DetectionBox, bgr_image: np.ndarray) -> Optional[DetectionBox]:
        """Validate detection confidence, size, and orange color signature."""
        if box.confidence < self.min_confidence:
            return None

        if box.width < self.min_box_pixels or box.height < self.min_box_pixels:
            return None

        # Verify orange chromaticity inside box to strictly reject non-target distractors
        orange_ratio = self.verify_orange_color(bgr_image, box.xmin, box.ymin, box.xmax, box.ymax)
        box.orange_ratio = orange_ratio

        if orange_ratio < self.min_orange_ratio:
            return None

        return box
