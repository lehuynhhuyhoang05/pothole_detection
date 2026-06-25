from __future__ import annotations

"""ROI mặt đường và suppression vùng dễ gây false positive.

Các hàm trong file này vẫn là classical CV/rule-based. Mục tiêu không phải
"hiểu cảnh" như deep learning, mà là giảm vùng tìm kiếm ngoài mặt đường và loại
bớt các mảng quá trơn do bóng/vũng nước thường đánh lừa Canny/MSER.
"""

from typing import Any

import cv2
import numpy as np

from src.utils import box_from_record, clip_box


def estimate_road_surface_mask(
    image: np.ndarray,
    *,
    enabled: bool = True,
    y_start_ratio: float = 0.22,
    top_width_ratio: float = 0.55,
    bottom_width_ratio: float = 1.0,
) -> np.ndarray:
    """Ước lượng ROI mặt đường bằng hình thang phối cảnh.

    Với ảnh đường phố một camera, mặt đường thường nằm nửa dưới ảnh và mở rộng
    dần về đáy ảnh. Cách này đơn giản nhưng giải thích được trong báo cáo, đồng
    thời tránh phụ thuộc vào pretrained segmentation model.
    """
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    if not enabled:
        mask[:, :] = 255
        return mask

    y_top = int(round(height * y_start_ratio))
    center_x = width / 2.0
    top_half = width * top_width_ratio / 2.0
    bottom_half = width * bottom_width_ratio / 2.0
    polygon = np.array(
        [
            [int(round(center_x - top_half)), y_top],
            [int(round(center_x + top_half)), y_top],
            [int(round(center_x + bottom_half)), height - 1],
            [int(round(center_x - bottom_half)), height - 1],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def estimate_wet_shadow_mask(
    image: np.ndarray,
    *,
    enabled: bool = True,
    local_kernel_size: int = 21,
    shadow_v_max: int = 55,
    shadow_s_max: int = 90,
    puddle_s_max: int = 80,
    puddle_v_min: int = 95,
    smooth_std_max: float = 18.0,
    edge_density_max: float = 0.10,
) -> np.ndarray:
    """Tạo mask vùng bóng/vũng nước có nguy cơ gây false positive.

    Heuristic:
    - bóng: tối, saturation thấp, ít texture;
    - vũng nước/ướt: saturation thấp-vừa, sáng hơn, bề mặt trơn/ít texture.

    Mask này không khẳng định pixel chắc chắn là nước/bóng. Nó chỉ dùng để lọc
    những candidate có tỷ lệ phủ vùng nghi nhiễu quá lớn.
    """
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    if not enabled:
        return mask

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    kernel = _odd_kernel(local_kernel_size)
    gray_f = gray.astype(np.float32)
    mean = cv2.blur(gray_f, (kernel, kernel))
    mean_sq = cv2.blur(gray_f * gray_f, (kernel, kernel))
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))

    edges = cv2.Canny(gray, 60, 160)
    edge_density = cv2.blur((edges > 0).astype(np.float32), (kernel, kernel))

    smooth = (local_std <= smooth_std_max) & (edge_density <= edge_density_max)
    shadow = (value <= shadow_v_max) & (saturation <= shadow_s_max) & smooth
    puddle = (value >= puddle_v_min) & (saturation <= puddle_s_max) & smooth
    combined = (shadow | puddle).astype(np.uint8) * 255

    morph_kernel = np.ones((5, 5), dtype=np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, morph_kernel, iterations=1)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, morph_kernel, iterations=1)
    return combined


def apply_binary_mask(image_or_mask: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Giữ lại vùng nằm trong mask nhị phân."""
    if image_or_mask.ndim == 2:
        return cv2.bitwise_and(image_or_mask, image_or_mask, mask=mask)
    return cv2.bitwise_and(image_or_mask, image_or_mask, mask=mask)


def make_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.35,
) -> np.ndarray:
    """Tạo ảnh overlay mask để đưa vào UI/report."""
    output = image.copy()
    layer = np.zeros_like(output)
    layer[mask > 0] = color
    return cv2.addWeighted(layer, alpha, output, 1.0 - alpha, 0)


def filter_boxes_by_masks(
    boxes: list[dict[str, Any]],
    *,
    image_shape: tuple[int, ...],
    road_mask: np.ndarray | None = None,
    suppression_mask: np.ndarray | None = None,
    min_road_coverage: float = 0.45,
    max_suppression_coverage: float = 0.55,
    enabled: bool = True,
) -> list[dict[str, Any]]:
    """Lọc box theo tỷ lệ nằm trong ROI mặt đường và vùng bị suppress.

    Hàm này chỉ quyết định "giữ hay bỏ" các box đã có. Nó không sinh candidate
    mới, nên có thể tăng precision bằng cách giảm FP nhưng không thể tự tăng TP
    nếu ổ gà đã bị bỏ sót ở bước candidate generation.
    """
    if not enabled:
        return boxes

    height, width = image_shape[:2]
    filtered: list[dict[str, Any]] = []
    for record in boxes:
        box = clip_box(box_from_record(record), width, height)
        if box is None:
            continue
        area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
        road_coverage = _mask_coverage(road_mask, box, area) if road_mask is not None else 1.0
        suppression_coverage = _mask_coverage(suppression_mask, box, area) if suppression_mask is not None else 0.0
        # road_coverage thấp: box nằm ngoài vùng mặt đường dự kiến.
        # suppression_coverage cao: box phủ nhiều lên vùng nghi bóng/vũng nước/trơn.
        if road_coverage < min_road_coverage:
            continue
        if suppression_coverage > max_suppression_coverage:
            continue
        filtered.append({**record, "box": box})
    return filtered


def _mask_coverage(mask: np.ndarray | None, box: tuple[int, int, int, int], area: int) -> float:
    if mask is None:
        return 0.0
    x_min, y_min, x_max, y_max = box
    roi = mask[y_min:y_max, x_min:x_max]
    if roi.size == 0:
        return 0.0
    return float(np.count_nonzero(roi)) / float(area)


def _odd_kernel(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1
