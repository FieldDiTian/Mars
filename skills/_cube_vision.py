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
    candidates = _detect_cube_candidates_local(image)
    return candidates[0] if candidates else None


def detect_cubes(image_b64: str | None, max_candidates: int = 8) -> list[VisionDetection]:
    image = decode_b64_image(image_b64)
    if image is None:
        return []
    return _detect_cube_candidates_local(image)[:max(1, int(max_candidates))]


def detect_basket(image_b64: str | None) -> VisionDetection | None:
    image = decode_b64_image(image_b64)
    if image is None:
        return None
    wooden = _detect_wooden_basket_local(image)
    if wooden is not None:
        return wooden
    return _detect_basket_local(image)


def detect_wooden_basket(image_b64: str | None) -> VisionDetection | None:
    image = decode_b64_image(image_b64)
    if image is None:
        return None
    return _detect_wooden_basket_local(image)


def _detect_cube_local(image: np.ndarray) -> VisionDetection | None:
    candidates = _detect_cube_candidates_local(image)
    return candidates[0] if candidates else None


def _detect_cube_candidates_local(image: np.ndarray) -> list[VisionDetection]:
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
    color_masks = _color_separated_cube_masks(hsv, saturated)

    edges = cv2.Canny(gray, 60, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    edge_mask = cv2.bitwise_or(saturated, edges)
    edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    self_occluders = _large_dark_occluder_boxes(hsv, image_h=h, image_w=w, roi_top=roi_top)
    candidates: list[tuple[float, VisionDetection]] = []
    masks: list[tuple[np.ndarray, str]] = [*color_masks, (edge_mask, "edge")]
    for mask, source_kind in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            candidate = _cube_detection_from_contour(
                contour=contour,
                source_kind=source_kind,
                image_h=h,
                image_w=w,
                roi_top=roi_top,
                roi_shape=roi.shape,
                hsv=hsv,
                saturated=saturated,
                self_occluders=self_occluders,
            )
            if candidate is None:
                continue
            target_score = _cube_target_score(candidate, candidate.confidence)
            candidates.append((target_score, candidate))

    deduped = _dedupe_cube_candidates(candidates)
    deduped.sort(key=lambda item: item[0], reverse=True)
    return [detection for _, detection in deduped]


def _color_separated_cube_masks(hsv: np.ndarray, saturated: np.ndarray) -> list[tuple[np.ndarray, str]]:
    masks: list[tuple[np.ndarray, str]] = []
    hue_ranges = (
        ("red", [(0, 10), (170, 179)]),
        ("orange", [(11, 24)]),
        ("yellow", [(25, 38)]),
        ("green", [(39, 82)]),
        ("cyan", [(83, 100)]),
        ("blue", [(101, 125)]),
        ("purple", [(126, 156)]),
        ("pink", [(157, 169)]),
    )
    hue = hsv[:, :, 0]
    kernel = np.ones((3, 3), np.uint8)
    for name, ranges in hue_ranges:
        mask = np.zeros(hue.shape, dtype=np.uint8)
        for low, high in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hue, low, high))
        mask = cv2.bitwise_and(mask, saturated)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        masks.append((mask, f"color:{name}"))
    return masks


def _cube_detection_from_contour(
    contour,
    source_kind: str,
    image_h: int,
    image_w: int,
    roi_top: int,
    roi_shape: tuple[int, ...],
    hsv: np.ndarray,
    saturated: np.ndarray,
    self_occluders: list[tuple[float, float, float, float]],
) -> VisionDetection | None:
    area_px = cv2.contourArea(contour)
    if area_px < (image_w * image_h * 0.00035):
        return None
    # Large foreground blobs are usually the arm/gripper, floor shadows, or
    # merged cube clusters. They destabilize target choice and should not be
    # treated as a single graspable cube.
    if area_px > (image_w * image_h * 0.10):
        return None
    x, y, bw, bh = cv2.boundingRect(contour)
    if bw <= 0 or bh <= 0:
        return None
    x1_norm = x / float(image_w)
    x2_norm = (x + bw) / float(image_w)
    y1_norm = (roi_top + y) / float(image_h)
    y2_norm = (roi_top + y + bh) / float(image_h)
    # A cube clipped by the image border is not reliable enough for pose
    # estimation. This also prevents the arm/gripper from creating a
    # partial "cube" at the bottom or right edge of the frame.
    if x1_norm <= 0.015 or x2_norm >= 0.985 or y1_norm <= 0.205 or y2_norm >= 0.940:
        return None
    # A single small cube should not occupy a third of the main camera image.
    # Larger blobs here are usually the robot body, gripper, basket edge, or
    # a merged cluster/background region.
    if bw > image_w * 0.28 or bh > image_h * 0.30:
        return None
    if _touches_large_self_occluder((x1_norm, y1_norm, x2_norm, y2_norm), self_occluders):
        return None
    aspect = bw / float(bh)
    if aspect < 0.45 or aspect > 2.4:
        return None
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if hull_area <= 0:
        return None
    solidity = min(1.0, area_px / hull_area)
    fill = min(1.0, area_px / float(bw * bh))
    x_center = (x + bw / 2.0) / image_w
    y_center = (roi_top + y + bh / 2.0) / image_h
    if y_center < 0.22:
        return None

    sat_patch = saturated[max(0, y) : min(roi_shape[0], y + bh), max(0, x) : min(image_w, x + bw)]
    color_ratio = float(cv2.countNonZero(sat_patch)) / max(1, bw * bh)
    hsv_patch = hsv[max(0, y) : min(roi_shape[0], y + bh), max(0, x) : min(image_w, x + bw)]
    mean_saturation = float(np.mean(hsv_patch[:, :, 1])) if hsv_patch.size else 0.0
    mean_value = float(np.mean(hsv_patch[:, :, 2])) if hsv_patch.size else 0.0
    hue_peak_ratio = 0.0
    if hsv_patch.size:
        bright_colored = (hsv_patch[:, :, 1] >= 55) & (hsv_patch[:, :, 2] >= 80)
        hue_values = hsv_patch[:, :, 0][bright_colored]
        if hue_values.size:
            histogram, _ = np.histogram(hue_values, bins=18, range=(0, 180))
            hue_peak_ratio = float(histogram.max()) / float(hue_values.size)
    if mean_value < 55.0 and mean_saturation < 45.0 and color_ratio < 0.08:
        return None
    if source_kind.startswith("color") and color_ratio >= 0.18 and hue_peak_ratio < 0.42:
        return None
    if source_kind == "edge" and color_ratio < 0.04 and fill < 0.25:
        return None

    square_score = 1.0 - min(1.0, abs(math.log(max(aspect, 1e-3))))
    size_score = min(1.0, (bw * bh) / float(image_w * image_h * 0.04))
    lower_score = min(1.0, max(0.0, (y_center - 0.22) / 0.65))
    center_score = 1.0 - min(1.0, abs(x_center - 0.5) * 1.4)
    score = (
        0.28 * square_score
        + 0.22 * solidity
        + 0.18 * fill
        + 0.18 * color_ratio
        + 0.07 * size_score
        + 0.04 * lower_score
        + 0.03 * center_score
    )
    return VisionDetection(
        label="cube",
        confidence=float(max(0.0, min(0.92, score))),
        x_center=float(x_center),
        y_center=float(y_center),
        width=float(bw / image_w),
        height=float(bh / image_h),
        source=f"opencv:{source_kind}",
    )


def _large_dark_occluder_boxes(hsv: np.ndarray, image_h: int, image_w: int, roi_top: int) -> list[tuple[float, float, float, float]]:
    dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 95, 95]))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[float, float, float, float]] = []
    for contour in contours:
        area_px = cv2.contourArea(contour)
        if area_px < image_w * image_h * 0.012:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        x1 = x / float(image_w)
        x2 = (x + bw) / float(image_w)
        y1 = (roi_top + y) / float(image_h)
        y2 = (roi_top + y + bh) / float(image_h)
        vertical = bh > image_h * 0.22 and bh > bw * 1.25
        in_robot_view_zone = x2 > 0.45 and y2 > 0.52
        if vertical and in_robot_view_zone:
            boxes.append((x1, y1, x2, y2))
    return boxes


def _touches_large_self_occluder(
    box: tuple[float, float, float, float],
    occluders: list[tuple[float, float, float, float]],
) -> bool:
    x1, y1, x2, y2 = box
    area = max(1e-6, (x2 - x1) * (y2 - y1))
    for ox1, oy1, ox2, oy2 in occluders:
        ix1 = max(x1, ox1)
        iy1 = max(y1, oy1)
        ix2 = min(x2, ox2)
        iy2 = min(y2, oy2)
        overlap = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        vertical_overlap = max(0.0, min(y2, oy2) - max(y1, oy1))
        vertical_ratio = vertical_overlap / max(1e-6, y2 - y1)
        horizontal_gap = max(0.0, max(ox1 - x2, x1 - ox2))
        if overlap / area > 0.08:
            return True
        if horizontal_gap < 0.025 and vertical_ratio > 0.45:
            return True
    return False


def _dedupe_cube_candidates(candidates: list[tuple[float, VisionDetection]]) -> list[tuple[float, VisionDetection]]:
    deduped: list[tuple[float, VisionDetection]] = []
    for score, detection in sorted(candidates, key=lambda item: item[0], reverse=True):
        duplicate = False
        for _, existing in deduped:
            if _detection_iou(detection, existing) > 0.35:
                duplicate = True
                break
        if not duplicate:
            deduped.append((score, detection))
    return deduped


def _detection_iou(a: VisionDetection, b: VisionDetection) -> float:
    ax1 = a.x_center - a.width / 2.0
    ay1 = a.y_center - a.height / 2.0
    ax2 = a.x_center + a.width / 2.0
    ay2 = a.y_center + a.height / 2.0
    bx1 = b.x_center - b.width / 2.0
    by1 = b.y_center - b.height / 2.0
    bx2 = b.x_center + b.width / 2.0
    by2 = b.y_center + b.height / 2.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    if union <= 0:
        return 0.0
    return inter / union


def _cube_target_score(detection: VisionDetection, confidence_score: float) -> float:
    center_score = 1.0 - min(1.0, abs(detection.x_center - 0.5) * 2.0)
    lower_score = min(1.0, max(0.0, (detection.y_center - 0.22) / 0.65))
    apparent_size = max(detection.width, detection.height)
    size_score = min(1.0, apparent_size / 0.12)
    area_score = min(1.0, detection.area / 0.012)
    return 0.24 * confidence_score + 0.19 * size_score + 0.30 * lower_score + 0.22 * center_score + 0.05 * area_score


def _detect_wooden_basket_local(image: np.ndarray) -> VisionDetection | None:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 60, 90]), np.array([38, 210, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, VisionDetection] | None = None
    for contour in contours:
        area_px = cv2.contourArea(contour)
        if area_px < w * h * 0.004:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw <= 0 or bh <= 0:
            continue
        width_norm = bw / float(w)
        height_norm = bh / float(h)
        if width_norm < 0.10 or height_norm < 0.09:
            continue
        if width_norm > 0.72 or height_norm > 0.72:
            continue
        x_top = x / float(w)
        y_top = y / float(h)
        x_center = (x + bw / 2.0) / float(w)
        y_center = (y + bh / 2.0) / float(h)
        y_bottom = (y + bh) / float(h)
        if y_top < 0.33 or y_center < 0.38 or y_center > 0.90 or y_bottom < 0.48 or y_bottom > 1.01:
            continue
        aspect = bw / float(bh)
        if aspect < 0.45 or aspect > 3.5:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0:
            continue
        solidity = min(1.0, area_px / hull_area)
        hsv_patch = hsv[y : y + bh, x : x + bw]
        raw_wood = (
            (hsv_patch[:, :, 0] >= 5)
            & (hsv_patch[:, :, 0] <= 38)
            & (hsv_patch[:, :, 1] >= 60)
            & (hsv_patch[:, :, 1] <= 210)
            & (hsv_patch[:, :, 2] >= 90)
        )
        raw_wood_ratio = float(np.count_nonzero(raw_wood)) / max(1, bw * bh)
        mean_value = float(np.mean(hsv_patch[:, :, 2])) if hsv_patch.size else 0.0
        if raw_wood_ratio < 0.12:
            continue
        if y_top >= 0.58 and mean_value < 130.0 and raw_wood_ratio < 0.24:
            continue
        approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        polygon_score = 1.0 if 4 <= len(approx) <= 10 else 0.55
        size_score = min(1.0, area_px / float(w * h * 0.08))
        lower_score = min(1.0, max(0.0, (y_bottom - 0.46) / 0.42))
        center_score = 1.0 - min(1.0, abs(x_center - 0.5) * 1.5)
        left_table_score = 1.0 - min(1.0, max(0.0, x_top - 0.55) / 0.30)
        score = (
            0.24 * solidity
            + 0.18 * polygon_score
            + 0.30 * size_score
            + 0.16 * lower_score
            + 0.10 * center_score
            + 0.02 * left_table_score
        )
        detection = VisionDetection(
            label="basket",
            confidence=float(max(0.0, min(0.90, score))),
            x_center=float(x_center),
            y_center=float(y_center),
            width=float(width_norm),
            height=float(height_norm),
            source="opencv:wood",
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
        width_norm = bw / float(w)
        height_norm = bh / float(h)
        # Reject room/table-edge contours that span most of the image. A basket
        # can be large when close, but it should not look like a full-width
        # background band.
        if width_norm > 0.72 or height_norm > 0.58:
            continue
        if x <= 2 and x + bw >= w - 2:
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
        y_bottom = (roi_top + y + bh) / h
        if y_center < 0.18 or y_center > 0.88 or y_bottom >= 0.965:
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
