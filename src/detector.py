from __future__ import annotations

"""Các detector/proposal cổ điển ngoài nhánh contour chính.

File này chứa những cách sinh candidate bổ sung: sliding window, MSER và
texture/edge-density window. Chúng đều là classical CV, không phải deep learning.
"""

from typing import Any

import numpy as np
import cv2

from src.classification import extract_features
from src.contour_detection import box_iou
from src.preprocessing import to_gray
from src.utils import clip_box


def sliding_window_detect(
    image: np.ndarray,
    model: Any,
    patch_size: tuple[int, int] = (64, 64),
    window_sizes: list[tuple[int, int]] | None = None,
    stride: int = 32,
    y_start_ratio: float = 0.2,
    decision_threshold: float = 0.0,
    nms_iou_threshold: float = 0.3,
    max_detections: int = 30,
) -> list[dict[str, Any]]:
    """Quét cửa sổ đa tỉ lệ rồi dùng SVM chấm điểm từng patch.

    Biến thể này dễ hiểu nhưng chậm và nhiều false positive, nên giữ như baseline
    mở rộng thay vì dùng làm final mặc định.
    """
    if window_sizes is None:
        window_sizes = [(64, 64), (96, 64), (128, 96), (160, 120)]

    height, width = image.shape[:2]
    y_start = int(height * y_start_ratio)
    candidates = []
    features = []
    boxes = []

    # Chỉ quét từ một tỷ lệ y nhất định vì ổ gà thường nằm trên mặt đường phía dưới ảnh.
    for window_w, window_h in window_sizes:
        if window_w >= width or window_h >= height:
            continue
        for y in range(y_start, height - window_h + 1, stride):
            for x in range(0, width - window_w + 1, stride):
                patch = image[y : y + window_h, x : x + window_w]
                features.append(extract_features(patch, patch_size))
                boxes.append((x, y, x + window_w, y + window_h))

    if not features:
        return []

    x_features = np.vstack(features)
    labels = model.predict(x_features)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x_features)
    elif hasattr(model, "predict_proba"):
        scores = model.predict_proba(x_features)[:, 1]
    else:
        scores = labels.astype(float)

    for box, label, score in zip(boxes, labels, scores):
        if int(label) == 1 and float(score) >= decision_threshold:
            candidates.append({"box": box, "source": "sliding_svm", "score": float(score)})

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return non_max_suppression(candidates, nms_iou_threshold, max_detections)


def non_max_suppression(
    candidates: list[dict[str, Any]],
    iou_threshold: float = 0.3,
    max_detections: int = 30,
) -> list[dict[str, Any]]:
    """Loại box trùng lặp bằng Non-Maximum Suppression đơn giản.

    Các nhánh edge, threshold, MSER và texture có thể cùng sinh nhiều box quanh
    một vùng ổ gà. NMS giữ box score cao nhất và bỏ các box chồng lấn quá nhiều.
    Nếu ngưỡng IoU quá thấp, NMS có thể bỏ các ổ gà gần nhau; nếu quá cao, ảnh
    kết quả sẽ bị nhiều box trùng.
    """
    kept = []
    for candidate in candidates:
        if all(box_iou(candidate["box"], item["box"]) < iou_threshold for item in kept):
            kept.append(candidate)
        if len(kept) >= max_detections:
            break
    return kept


def refine_candidate_boxes(
    candidates: list[dict[str, Any]],
    image: np.ndarray,
    *,
    enabled: bool = True,
    apply_to_sources: list[str] | None = None,
    min_width: int = 48,
    min_height: int = 32,
    expand_x: float = 2.0,
    expand_y: float = 1.8,
    padding: int = 6,
    max_area_ratio: float = 0.25,
    use_dark_component: bool = True,
) -> list[dict[str, Any]]:
    """Tinh chỉnh box sau khi detector đã chọn candidate.

    Lỗi hay gặp của MSER là chỉ bắt được một mảnh nhỏ ở mép ổ gà. Hàm này giữ
    score/classifier ban đầu, nhưng thử mở rộng box bằng vùng tối lân cận trong
    một ROI lớn hơn. Nếu không tìm được vùng hỗ trợ rõ ràng thì dùng mở rộng
    hình học có giới hạn. Đây vẫn là hậu xử lý classical CV, không dùng nhãn test.
    """
    if not enabled or not candidates:
        return candidates

    target_sources = set(apply_to_sources or ["mser_svm"])
    height, width = image.shape[:2]
    max_area = int(width * height * max_area_ratio)
    refined: list[dict[str, Any]] = []

    for record in candidates:
        source = str(record.get("source", ""))
        box = clip_box(record["box"], width, height)
        if box is None:
            continue
        if source not in target_sources:
            refined.append({**record, "box": box})
            continue

        box_w = box[2] - box[0]
        box_h = box[3] - box[1]
        if box_w >= min_width and box_h >= min_height:
            refined.append({**record, "box": box})
            continue

        expanded = _expand_box(
            box,
            width,
            height,
            min_width=min_width,
            min_height=min_height,
            expand_x=expand_x,
            expand_y=expand_y,
            padding=padding,
        )
        if expanded is None:
            refined.append({**record, "box": box})
            continue

        refined_box = expanded
        if use_dark_component:
            component_box = _dark_component_box(image, box, expanded)
            if component_box is not None:
                refined_box = component_box

        refined_area = (refined_box[2] - refined_box[0]) * (refined_box[3] - refined_box[1])
        if refined_area <= max_area:
            refined.append({**record, "box": refined_box, "refined_from": box})
        else:
            refined.append({**record, "box": expanded, "refined_from": box})

    return refined


def _expand_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    *,
    min_width: int,
    min_height: int,
    expand_x: float,
    expand_y: float,
    padding: int,
) -> tuple[int, int, int, int] | None:
    x_min, y_min, x_max, y_max = box
    box_w = x_max - x_min
    box_h = y_max - y_min
    target_w = max(min_width, int(round(box_w * expand_x))) + 2 * padding
    target_h = max(min_height, int(round(box_h * expand_y))) + 2 * padding
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    return clip_box(
        (
            int(round(center_x - target_w / 2.0)),
            int(round(center_y - target_h / 2.0)),
            int(round(center_x + target_w / 2.0)),
            int(round(center_y + target_h / 2.0)),
        ),
        width,
        height,
    )


def _dark_component_box(
    image: np.ndarray,
    original_box: tuple[int, int, int, int],
    search_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """Tìm component tối xung quanh một box nhỏ để mở rộng box.

    Hàm này phục vụ `refine_candidate_boxes`. Nó không dùng ground truth; chỉ dựa
    vào mask Otsu đảo sáng/tối trong một vùng lân cận. Vì vậy đây là hậu xử lý
    classical CV, dùng để sửa lỗi MSER bắt quá nhỏ một phần ổ gà.
    """
    sx1, sy1, sx2, sy2 = search_box
    roi = image[sy1:sy2, sx1:sx2]
    if roi.size == 0:
        return None

    gray = to_gray(roi)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    ox1, oy1, ox2, oy2 = original_box
    local_original = (ox1 - sx1, oy1 - sy1, ox2 - sx1, oy2 - sy1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    support_boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 40:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        local_box = (x, y, x + w, y + h)
        if box_iou(local_original, local_box) > 0 or _box_intersects(local_original, local_box):
            support_boxes.append(local_box)

    if not support_boxes:
        return None

    x_min = min(box[0] for box in support_boxes)
    y_min = min(box[1] for box in support_boxes)
    x_max = max(box[2] for box in support_boxes)
    y_max = max(box[3] for box in support_boxes)
    return clip_box((sx1 + x_min - 4, sy1 + y_min - 4, sx1 + x_max + 4, sy1 + y_max + 4), image.shape[1], image.shape[0])


def _box_intersects(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> bool:
    return min(box_a[2], box_b[2]) > max(box_a[0], box_b[0]) and min(box_a[3], box_b[3]) > max(box_a[1], box_b[1])


def mser_svm_candidates(
    image: np.ndarray,
    model: Any,
    patch_size: tuple[int, int] = (64, 64),
    delta: int = 3,
    min_area: int = 300,
    max_area: int = 50000,
    min_aspect_ratio: float = 0.25,
    max_aspect_ratio: float = 6.0,
    decision_threshold: float = 0.75,
    nms_iou_threshold: float = 0.3,
    max_detections: int = 2,
) -> list[dict[str, Any]]:
    """Sinh MSER region rồi dùng SVM lọc lại.

    MSER tìm vùng ổn định theo cường độ. Với ổ gà, ta đảo ảnh xám để vùng tối trở
    thành vùng sáng, giúp MSER bắt các cấu trúc tối/ẩm trên mặt đường.
    Các region MSER sau đó vẫn phải qua SVM, vì MSER cũng bắt vũng nước, bóng,
    vết vá và các mảng texture ổn định không phải ổ gà.
    """
    gray = to_gray(image)
    inverted = 255 - gray
    mser = cv2.MSER_create(delta=delta, min_area=min_area, max_area=max_area)
    _, boxes = mser.detectRegions(inverted)
    height, width = image.shape[:2]
    features = []
    candidate_boxes = []

    for x, y, box_w, box_h in boxes:
        if box_h <= 0:
            continue
        aspect_ratio = box_w / box_h
        if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
            continue
        box = clip_box((x, y, x + box_w, y + box_h), width, height)
        if box is None:
            continue
        x_min, y_min, x_max, y_max = box
        patch = image[y_min:y_max, x_min:x_max]
        if patch.size == 0:
            continue
        features.append(extract_features(patch, patch_size))
        candidate_boxes.append(box)

    if not features:
        return []

    x_features = np.vstack(features)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x_features)
    elif hasattr(model, "predict_proba"):
        scores = model.predict_proba(x_features)[:, 1]
    else:
        scores = model.predict(x_features).astype(float)

    candidates = []
    for box, score in zip(candidate_boxes, scores):
        score = float(score)
        if score >= decision_threshold:
            candidates.append({"box": box, "source": "mser_svm", "score": score, "label": "pothole"})

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return non_max_suppression(candidates, nms_iou_threshold, max_detections)


def texture_window_proposals(
    image: np.ndarray,
    window_sizes: list[tuple[int, int]] | None = None,
    stride: int = 32,
    y_start_ratio: float = 0.15,
    min_score: float = 0.45,
    nms_iou_threshold: float = 0.3,
    max_detections: int = 30,
) -> list[dict[str, Any]]:
    """Sinh proposal bằng score thủ công từ biên, texture và độ tối.

    Đây là một nhánh cổ điển nhằm tăng recall. Nó không "hiểu" ổ gà, mà chỉ ưu
    tiên các cửa sổ có nhiều cạnh, độ biến thiên texture cao và hơi tối.
    Vì nhánh này dễ sinh false positive, output của nó tiếp tục được SVM chấm điểm
    trong `pipeline.py` thay vì đưa thẳng ra final.
    """
    if window_sizes is None:
        window_sizes = [(48, 32), (64, 48), (96, 64), (128, 96)]

    gray = to_gray(image)
    edges = cv2.Canny(gray, 60, 160)
    height, width = gray.shape[:2]
    y_start = int(height * y_start_ratio)
    candidates: list[dict[str, Any]] = []

    for window_w, window_h in window_sizes:
        if window_w >= width or window_h >= height:
            continue
        for y in range(y_start, height - window_h + 1, stride):
            for x in range(0, width - window_w + 1, stride):
                patch = gray[y : y + window_h, x : x + window_w]
                edge_patch = edges[y : y + window_h, x : x + window_w]
                edge_density = float(np.count_nonzero(edge_patch)) / float(edge_patch.size)
                texture_std = float(np.std(patch)) / 64.0
                darkness = float(255.0 - np.mean(patch)) / 255.0
                # Trọng số được chọn thực nghiệm: edge/texture quan trọng hơn độ tối thuần.
                score = 0.45 * min(edge_density / 0.20, 1.0) + 0.35 * min(texture_std, 1.0) + 0.20 * darkness
                if score >= min_score:
                    candidates.append(
                        {
                            "box": (x, y, x + window_w, y + window_h),
                            "source": "texture_window",
                            "score": score,
                        }
                    )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return non_max_suppression(candidates, nms_iou_threshold, max_detections)


def mser_region_proposals(
    image: np.ndarray,
    delta: int = 3,
    min_area: int = 300,
    max_area: int = 50000,
    min_aspect_ratio: float = 0.25,
    max_aspect_ratio: float = 6.0,
    nms_iou_threshold: float = 0.3,
    max_detections: int = 80,
) -> list[dict[str, Any]]:
    """Sinh MSER box thô dùng cho hard-negative mining khi train.

    Khi train, ta cố tình lấy cả các proposal MSER sai để làm negative. Điều này
    giúp SVM học các lỗi thật của detector, thay vì chỉ học negative ngẫu nhiên
    quá dễ.
    """
    gray = to_gray(image)
    inverted = 255 - gray
    mser = cv2.MSER_create(delta=delta, min_area=min_area, max_area=max_area)
    _, boxes = mser.detectRegions(inverted)
    height, width = image.shape[:2]
    candidates = []

    for x, y, box_w, box_h in boxes:
        if box_h <= 0:
            continue
        aspect_ratio = box_w / box_h
        if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
            continue
        box = clip_box((x, y, x + box_w, y + box_h), width, height)
        if box is None:
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        candidates.append({"box": box, "source": "mser", "score": float(area)})

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return non_max_suppression(candidates, nms_iou_threshold, max_detections)
