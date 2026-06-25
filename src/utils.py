from __future__ import annotations

"""Hàm tiện ích dùng chung cho dataset, annotation, ảnh và bounding box."""

import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_dir(path: str | Path) -> Path:
    """Tạo thư mục nếu chưa tồn tại và trả về `Path`."""
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Đọc file cấu hình YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_image(path: str | Path) -> Any:
    """Đọc ảnh bằng OpenCV và báo lỗi rõ nếu đường dẫn sai."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def save_image(path: str | Path, image: Any) -> None:
    """Lưu ảnh, tự tạo thư mục cha nếu cần."""
    output = Path(path)
    ensure_dir(output.parent)
    if not cv2.imwrite(str(output), image):
        raise OSError(f"Could not write image: {output}")


def list_images(image_dir: str | Path) -> list[Path]:
    """Liệt kê ảnh theo extension được hỗ trợ."""
    root = Path(image_dir)
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def annotation_path_for_image(image_path: str | Path, annotation_dir: str | Path) -> Path:
    """Suy ra file JSON annotation từ tên ảnh."""
    return Path(annotation_dir) / f"{Path(image_path).stem}.json"


def load_annotation(path: str | Path) -> dict[str, Any]:
    """Đọc annotation JSON đã chuẩn hóa."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("boxes", [])
    return data


def save_annotation(path: str | Path, annotation: dict[str, Any]) -> None:
    """Lưu annotation JSON với UTF-8 để giữ tiếng Việt nếu có."""
    output = Path(path)
    ensure_dir(output.parent)
    with output.open("w", encoding="utf-8") as f:
        json.dump(annotation, f, ensure_ascii=False, indent=2)


def scale_annotation(
    annotation: dict[str, Any],
    target_size: tuple[int, int],
) -> dict[str, Any]:
    """Scale annotation theo kích thước ảnh target của pipeline."""
    source_width = annotation.get("width")
    source_height = annotation.get("height")
    target_width, target_height = target_size
    if not source_width or not source_height:
        return annotation
    scale_x = target_width / float(source_width)
    scale_y = target_height / float(source_height)
    scaled = dict(annotation)
    scaled["width"] = target_width
    scaled["height"] = target_height
    scaled["boxes"] = []
    for box in annotation.get("boxes", []):
        scaled_box = dict(box)
        scaled_box["x_min"] = int(round(box["x_min"] * scale_x))
        scaled_box["x_max"] = int(round(box["x_max"] * scale_x))
        scaled_box["y_min"] = int(round(box["y_min"] * scale_y))
        scaled_box["y_max"] = int(round(box["y_max"] * scale_y))
        scaled["boxes"].append(scaled_box)
    return scaled


def box_from_record(record: dict[str, Any] | Iterable[float]) -> tuple[int, int, int, int]:
    """Chuẩn hóa nhiều dạng box về tuple `(x_min, y_min, x_max, y_max)`."""
    if isinstance(record, dict):
        if "box" in record:
            return box_from_record(record["box"])
        return (
            int(round(record["x_min"])),
            int(round(record["y_min"])),
            int(round(record["x_max"])),
            int(round(record["y_max"])),
        )
    x_min, y_min, x_max, y_max = record
    return int(round(x_min)), int(round(y_min)), int(round(x_max)), int(round(y_max))


def clip_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Cắt box vào biên ảnh; trả `None` nếu box không còn hợp lệ."""
    x_min, y_min, x_max, y_max = box
    x_min = max(0, min(width - 1, x_min))
    y_min = max(0, min(height - 1, y_min))
    x_max = max(0, min(width, x_max))
    y_max = max(0, min(height, y_max))
    if x_max <= x_min or y_max <= y_min:
        return None
    return x_min, y_min, x_max, y_max


def iter_dataset(image_dir: str | Path, annotation_dir: str | Path):
    """Duyệt các cặp ảnh/annotation tồn tại trong dataset."""
    for image_path in list_images(image_dir):
        ann_path = annotation_path_for_image(image_path, annotation_dir)
        if ann_path.exists():
            yield image_path, ann_path
