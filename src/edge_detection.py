from __future__ import annotations

"""Phát hiện biên bằng Canny/Sobel và hậu xử lý edge map."""

import cv2
import numpy as np


def apply_canny(gray_image: np.ndarray, threshold1: int, threshold2: int) -> np.ndarray:
    """Chạy Canny trên ảnh xám với hai ngưỡng hysteresis."""
    return cv2.Canny(gray_image, threshold1, threshold2)


def apply_sobel(gray_image: np.ndarray) -> np.ndarray:
    """Tính độ lớn gradient Sobel để minh họa/feature analysis."""
    grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return cv2.convertScaleAbs(magnitude)


def close_edges(edge_map: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Morphology close để nối các đoạn biên bị đứt."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    return cv2.morphologyEx(edge_map, cv2.MORPH_CLOSE, kernel)
