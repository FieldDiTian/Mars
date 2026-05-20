#!/usr/bin/env python3
"""
Shared vision utilities for cube pickup and basket drop skills.

The helpers use only local OpenCV heuristics so the robot can run fully on the
Jetson without a network dependency.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None


@dataclass
class VisionDetection:
    label: str
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float
    source: str

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def x_error(self) -> float:
        return self.x_center - 0.5

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "x_center": round(self.x_center, 3),
            "y_center": round(self.y_center, 3),
            "width": round(self.width, 3),
            "height": round(self.height, 3),
            "source": self.source,
        }


def decode_b64_image(image_b64: str | None) -> np.ndarray | None:
    if cv2 is None or np is None:
        return None
    if not image_b64:
        return None
    try:
        image_bytes = base64.b64decode(image_b64)
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def encode_b64_image(image: np.ndarray) -> str | None:
    if cv2 is None:
        return None
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def annotate_detection(image_b64: str | None, detection: VisionDetection | None) -> str | None:
    image = decode_b64_image(image_b64)
    if image is None:
        return None
    if detection is not None:
        h, w = image.shape[:2]
        x1 = int((detection.x_center - detection.width / 2.0) * w)
        y1 = int((detection.y_center - detection.height / 2.0) * h)
        x2 = int((detection.x_center + detection.width / 2.0) * w)
        y2 = int((detection.y_center + detection.height / 2.0) * h)
        cv2.rectangle(image, (max(0, x1), max(0, y1)), (min(w - 1, x2), min(h - 1, y2)), (0, 255, 0), 3)
        cv2.circle(image, (int(detection.x_center * w), int(detection.y_center * h)), 8, (0, 0, 255), -1)
        cv2.putText(
            image,
            f"{detection.label} {detection.confidence:.2f}",
            (max(5, x1), max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
    return encode_b64_image(image)


def detect_cube(image_b64: str | None) -> VisionDetection | None:
    image = decode_b64_image(image_b64)
    if image is None:
        return None
    local = _detect_cube_local(image)
    return local


def detect_basket(image_b64: str | None) -> VisionDetection | None:
    image = decode_b64_image(image_b64)
    if image is None:
        return None
    local = _detect_basket_local(image)
    return local


def _detect_cube_local(image: np.ndarray) -> VisionDetection | None:
    h, w = image.shape[:2]
    roi_top = int(h * 0.20)
    roi = image[roi_top:h, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Color-independent enough for red/green/blue/yellow/orange/purple cubes,
    # while excluding most gray floor pixels.
    saturated = cv2.inRange(hsv, np.array([0, 35, 45]), np.array([179, 255, 255]))

    # Add edge-supported regions for pale cubes that have low saturation.
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    mask = cv2.bitwise_or(saturated, edges)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, VisionDetection] | None = None

    for contour in contours:
        area_px = cv2.contourArea(contour)
        if area_px < (w * h * 0.00045):
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw <= 0 or bh <= 0:
            continue
        aspect = bw / float(bh)
        if aspect < 0.45 or aspect > 2.4:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0:
            continue
        solidity = min(1.0, area_px / hull_area)
        fill = min(1.0, area_px / float(bw * bh))
        x_center = (x + bw / 2.0) / w
        y_center = (roi_top + y + bh / 2.0) / h
        if y_center < 0.22:
            continue

        sat_patch = saturated[max(0, y) : min(roi.shape[0], y + bh), max(0, x) : min(w, x + bw)]
        color_ratio = float(cv2.countNonZero(sat_patch)) / max(1, bw * bh)
        square_score = 1.0 - min(1.0, abs(math.log(max(aspect, 1e-3))))
        size_score = min(1.0, (bw * bh) / float(w * h * 0.04))
        lower_score = min(1.0, max(0.0, (y_center - 0.22) / 0.65))
        center_score = 1.0 - min(1.0, abs(x_center - 0.5) * 1.4)
        score = (
            0.28 * square_score
            + 0.24 * solidity
            + 0.18 * fill
            + 0.16 * color_ratio
            + 0.08 * size_score
            + 0.04 * lower_score
            + 0.02 * center_score
        )
        detection = VisionDetection(
            label="cube",
            confidence=float(max(0.0, min(0.92, score))),
            x_center=float(x_center),
            y_center=float(y_center),
            width=float(bw / w),
            height=float(bh / h),
            source="opencv",
        )
        if best is None or score > best[0]:
            best = (score, detection)

    return best[1] if best else None


def _detect_basket_local(image: np.ndarray) -> VisionDetection | None:
    h, w = image.shape[:2]
    roi_top = int(h * 0.10)
    roi = image[roi_top:h, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 45, 130)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, VisionDetection] | None = None

    for contour in contours:
        area_px = cv2.contourArea(contour)
        if area_px < (w * h * 0.0025):
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw <= 0 or bh <= 0:
            continue
        aspect = bw / float(bh)
        if aspect < 0.65 or aspect > 3.3:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0:
            continue
        solidity = min(1.0, area_px / hull_area)
        x_center = (x + bw / 2.0) / w
        y_center = (roi_top + y + bh / 2.0) / h
        if y_center < 0.18:
            continue

        approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        polygon_score = 1.0 if 4 <= len(approx) <= 9 else 0.55
        size_score = min(1.0, (bw * bh) / float(w * h * 0.16))
        center_score = 1.0 - min(1.0, abs(x_center - 0.5) * 1.2)
        score = 0.30 * solidity + 0.26 * polygon_score + 0.25 * size_score + 0.11 * center_score + 0.08 * min(1.0, y_center)

        detection = VisionDetection(
            label="basket",
            confidence=float(max(0.0, min(0.88, score))),
            x_center=float(x_center),
            y_center=float(y_center),
            width=float(bw / w),
            height=float(bh / h),
            source="opencv",
        )
        if best is None or score > best[0]:
            best = (score, detection)

    return best[1] if best else None
