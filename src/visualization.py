from __future__ import annotations

"""Hàm vẽ ảnh minh họa cho report/notebook/demo."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils import box_from_record, ensure_dir, save_image


def draw_boxes(
    image: np.ndarray,
    boxes: list[Any],
    color: tuple[int, int, int] = (0, 255, 0),
    label: str | None = None,
) -> np.ndarray:
    """Vẽ danh sách bounding box lên ảnh."""
    output = image.copy()
    for item in boxes:
        x_min, y_min, x_max, y_max = box_from_record(item)
        cv2.rectangle(output, (x_min, y_min), (x_max, y_max), color, 2)
        text = label
        if isinstance(item, dict):
            text = str(item.get("label") or item.get("source") or label or "")
        if text:
            cv2.putText(
                output,
                text,
                (x_min, max(15, y_min - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return output


def save_pipeline_steps(steps: dict[str, np.ndarray], output_dir: str | Path) -> None:
    """Lưu toàn bộ ảnh trung gian của pipeline ra thư mục."""
    root = ensure_dir(output_dir)
    for name, image in steps.items():
        save_image(root / f"{name}.png", _as_bgr_for_save(image))


def make_comparison_grid(images: list[np.ndarray], titles: list[str]) -> np.ndarray:
    """Ghép nhiều ảnh thành một hàng có tiêu đề để so sánh tham số."""
    if not images:
        raise ValueError("No images provided for comparison grid")
    normalized = [_resize_for_grid(_as_bgr_for_save(img), width=360) for img in images]
    labeled = [_add_title(img, title) for img, title in zip(normalized, titles)]
    max_height = max(img.shape[0] for img in labeled)
    padded = [_pad_to_height(img, max_height) for img in labeled]
    return cv2.hconcat(padded)


def save_ground_truth_preview(image: np.ndarray, annotation: dict[str, Any], output_path: str | Path) -> None:
    """Lưu ảnh preview ground truth box."""
    preview = draw_boxes(image, annotation.get("boxes", []), color=(0, 255, 0), label="gt")
    save_image(output_path, preview)


def draw_gt_pred_overlay(
    image: np.ndarray,
    gt_boxes: list[Any],
    pred_boxes: list[Any],
) -> np.ndarray:
    """Vẽ GT màu xanh và prediction màu đỏ trên cùng một ảnh."""
    output = draw_boxes(image, gt_boxes, color=(0, 255, 0), label="gt")
    return draw_boxes(output, pred_boxes, color=(0, 0, 255), label="pred")


def _as_bgr_for_save(image: np.ndarray) -> np.ndarray:
    """Đảm bảo ảnh grayscale cũng lưu được dưới dạng BGR."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def _resize_for_grid(image: np.ndarray, width: int = 360) -> np.ndarray:
    h, w = image.shape[:2]
    if w == width:
        return image
    scale = width / w
    return cv2.resize(image, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def _add_title(image: np.ndarray, title: str) -> np.ndarray:
    title_bar = np.full((34, image.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(title_bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.vconcat([title_bar, image])


def _pad_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    pad = np.full((height - image.shape[0], image.shape[1], 3), 255, dtype=np.uint8)
    return cv2.vconcat([image, pad])
