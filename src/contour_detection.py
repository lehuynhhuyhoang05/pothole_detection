from __future__ import annotations

"""Xử lý contour và bounding box cho các mask nhị phân."""

import cv2
import numpy as np

from src.utils import box_from_record


Box = tuple[int, int, int, int]
BoxRecord = dict[str, object]


def find_contours(binary_mask: np.ndarray) -> list[np.ndarray]:
    """Tìm contour ngoài cùng từ mask nhị phân."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def contour_solidity(contour: np.ndarray) -> float:
    """Tỷ lệ diện tích contour so với convex hull, dùng để bỏ vùng quá rời rạc."""
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return 0.0
    return float(area / hull_area)


def filter_contours(
    contours: list[np.ndarray],
    min_area: float,
    max_area: float,
    min_solidity: float,
    min_aspect_ratio: float = 0.2,
    max_aspect_ratio: float = 5.0,
) -> list[np.ndarray]:
    """Lọc contour bằng diện tích, tỷ lệ cạnh và solidity."""
    kept = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if h <= 0:
            continue
        aspect_ratio = w / h
        if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
            continue
        if contour_solidity(contour) < min_solidity:
            continue
        kept.append(contour)
    return kept


def contours_to_boxes(contours: list[np.ndarray]) -> list[Box]:
    """Đổi contour thành bounding box dạng `(x_min, y_min, x_max, y_max)`."""
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append((x, y, x + w, y + h))
    return boxes


def merge_candidate_boxes(
    boxes_a: list[Box],
    boxes_b: list[Box],
    iou_threshold: float = 0.3,
) -> list[BoxRecord]:
    """Gộp box từ nhánh edge và threshold nếu chúng chồng lấn đủ lớn."""
    merged: list[BoxRecord] = [{"box": box, "source": "edge"} for box in boxes_a]
    for box_b in boxes_b:
        match_index = None
        best_iou = 0.0
        for index, record in enumerate(merged):
            iou = box_iou(box_from_record(record), box_b)
            if iou > best_iou:
                best_iou = iou
                match_index = index
        if match_index is not None and best_iou >= iou_threshold:
            current = box_from_record(merged[match_index])
            merged[match_index]["box"] = union_box(current, box_b)
            merged[match_index]["source"] = "both"
        else:
            merged.append({"box": box_b, "source": "threshold"})
    return merged


def box_iou(box_a: Box, box_b: Box) -> float:
    """IoU nhẹ dùng nội bộ cho merge/NMS."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return 0.0 if union <= 0 else inter_area / union


def union_box(box_a: Box, box_b: Box) -> Box:
    """Tạo box bao phủ cả hai box đầu vào."""
    return (
        min(box_a[0], box_b[0]),
        min(box_a[1], box_b[1]),
        max(box_a[2], box_b[2]),
        max(box_a[3], box_b[3]),
    )
