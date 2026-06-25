from __future__ import annotations

"""Nhánh phân đoạn vùng tối độc lập với Canny."""

from typing import Literal

import cv2
import numpy as np


def compute_darkness_map(image: np.ndarray) -> np.ndarray:
    """Tạo bản đồ độ tối bằng cách đảo kênh Value trong HSV.

    Ý tưởng: ổ gà/vùng lõm thường tối hơn nền đường. Khi đảo kênh V, vùng tối
    trở thành vùng sáng trên map, giúp threshold dễ tách hơn. Hạn chế: bóng và
    vũng nước cũng tối, nên map này chỉ là tín hiệu đề xuất candidate, không phải
    bằng chứng chắc chắn đó là ổ gà.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    return cv2.bitwise_not(value)


def otsu_threshold(gray_or_map: np.ndarray) -> np.ndarray:
    """Threshold Otsu toàn cục, giữ để so sánh với adaptive threshold.

    Otsu tự chọn một ngưỡng cho toàn ảnh. Cách này dễ giải thích nhưng kém ổn
    khi ảnh đường phố có ánh sáng không đều, vì vùng sáng/tối thay đổi theo vị trí.
    """
    _, binary = cv2.threshold(gray_or_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def adaptive_threshold(gray_image: np.ndarray, block_size: int = 11, c: int = 2) -> np.ndarray:
    """Adaptive threshold cục bộ, phù hợp hơn khi ánh sáng không đều.

    Mỗi pixel được so với trung bình có trọng số trong một vùng lân cận thay vì
    một ngưỡng toàn ảnh. `block_size` càng lớn thì quyết định càng "toàn cục";
    càng nhỏ thì mask nhạy hơn với texture/nhiễu mặt đường. Đây là lý do đồ án
    có parameter sweep cho block size.
    """
    block_size = _ensure_odd_at_least_3(block_size)
    return cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def apply_morphology(
    binary_mask: np.ndarray,
    operation: Literal["open", "close"] = "close",
    kernel_size: int = 5,
) -> np.ndarray:
    """Làm mượt mask nhị phân bằng morphology open/close.

    - Open: bỏ các đốm nhỏ rời rạc.
    - Close: nối các lỗ/đứt đoạn nhỏ trong vùng foreground.
    Pipeline dùng close nhiều hơn vì ổ gà thường bị phân đoạn thành nhiều mảnh
    do nước, bóng hoặc texture mặt đường.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    op = cv2.MORPH_OPEN if operation == "open" else cv2.MORPH_CLOSE
    return cv2.morphologyEx(binary_mask, op, kernel)


def _ensure_odd_at_least_3(value: int) -> int:
    """Adaptive threshold yêu cầu block size là số lẻ và >= 3."""
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1
