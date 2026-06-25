from __future__ import annotations

"""Các bước tiền xử lý ảnh trước khi sinh candidate."""

from typing import Literal

import cv2
import numpy as np


def resize_image(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize ảnh về kích thước chuẩn của pipeline."""
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Tăng tương phản cục bộ trên kênh L của không gian LAB."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def denoise(
    image: np.ndarray,
    method: Literal["gaussian", "median"] = "gaussian",
    kernel_size: int = 5,
) -> np.ndarray:
    """Giảm nhiễu bằng Gaussian hoặc Median filter."""
    kernel_size = _ensure_odd(kernel_size)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    if method == "median":
        return cv2.medianBlur(image, kernel_size)
    raise ValueError(f"Unsupported denoise method: {method}")


def to_gray(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR sang grayscale nếu cần."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _ensure_odd(value: int) -> int:
    """Kernel của blur phải là số lẻ và tối thiểu bằng 1."""
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1
