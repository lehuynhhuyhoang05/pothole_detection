from __future__ import annotations

"""Helper backend cho UI test ảnh ngoài dataset.

Module này không phụ thuộc Streamlit, nên có thể test bằng Python thường. UI chỉ
lo phần upload/hiển thị; toàn bộ logic chạy model nằm ở đây.
"""

import copy
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.pipeline import run_full_pipeline
from src.runtime_profiles import apply_runtime_profile
from src.utils import box_from_record, ensure_dir, load_config, save_image


PROFILE_LABELS = {
    "recall": "Final tối ưu hiện tại: recall + score filter 0.5",
    "external_recall": "Ảnh ngoài high-recall: bắt nhiều hơn, FP cao hơn",
    "balanced": "Balanced: ít FP hơn recall, recall thấp hơn",
    "precision": "Precision: ít box nhất, FP thấp hơn",
    "config": "Config gốc trong config.yaml",
}


def prepare_ui_config(
    config_path: str | Path = "config.yaml",
    profile: str = "recall",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load config, áp profile và override tham số từ UI."""
    config = copy.deepcopy(load_config(config_path))
    apply_runtime_profile(config, profile)
    if overrides:
        _apply_overrides(config, overrides)
    return config


def decode_uploaded_image(file_bytes: bytes) -> np.ndarray:
    """Đổi bytes từ upload thành ảnh BGR cho OpenCV."""
    data = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Không đọc được ảnh upload. Hãy dùng PNG/JPG/JPEG/WebP hợp lệ.")
    return image


def run_ui_prediction(
    image: np.ndarray,
    config: dict[str, Any],
    model_path: str | Path,
) -> dict[str, Any]:
    """Chạy pipeline final cho một ảnh ngoài dataset."""
    return run_full_pipeline(image, config, model_path=model_path, use_classifier=True, candidate_source=None)


def boxes_to_dataframe(boxes: list[dict[str, Any]]) -> pd.DataFrame:
    """Đổi final boxes thành bảng dễ đọc trong UI."""
    rows = []
    for index, record in enumerate(boxes, start=1):
        x_min, y_min, x_max, y_max = box_from_record(record)
        rows.append(
            {
                "idx": index,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "width": x_max - x_min,
                "height": y_max - y_min,
                "source": record.get("source", ""),
                "score": float(record.get("score", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def save_ui_outputs(
    result: dict[str, Any],
    original_image: np.ndarray,
    image_name: str,
    output_dir: str | Path = "outputs/ui_predictions",
) -> dict[str, str]:
    """Lưu prediction, ảnh gốc, ảnh trung gian và JSON box cho lần test UI."""
    root = ensure_dir(output_dir)
    stem = Path(image_name).stem or "uploaded_image"
    run_dir = ensure_dir(root / stem)
    steps_dir = ensure_dir(run_dir / "intermediate")

    paths: dict[str, str] = {}
    original_path = run_dir / f"{stem}_original.png"
    prediction_path = run_dir / f"{stem}_prediction.png"
    boxes_path = run_dir / f"{stem}_boxes.json"

    save_image(original_path, original_image)
    save_image(prediction_path, result["output_image"])
    for step_name, step_image in result.get("steps", {}).items():
        save_image(steps_dir / f"{step_name}.png", _as_bgr(step_image))

    box_records = []
    for record in result.get("final_boxes", []):
        x_min, y_min, x_max, y_max = box_from_record(record)
        box_records.append(
            {
                "box": [x_min, y_min, x_max, y_max],
                "source": record.get("source"),
                "score": float(record.get("score", 0.0)),
            }
        )
    boxes_path.write_text(json.dumps(box_records, ensure_ascii=False, indent=2), encoding="utf-8")

    paths["run_dir"] = str(run_dir)
    paths["original"] = str(original_path)
    paths["prediction"] = str(prediction_path)
    paths["boxes_json"] = str(boxes_path)
    paths["intermediate_dir"] = str(steps_dir)
    return paths


def _apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Ghi các tham số từ UI vào config trong bộ nhớ."""
    cls_cfg = config.setdefault("classifier", {})
    edge_cfg = config.setdefault("edge", {})
    seg_cfg = config.setdefault("segmentation", {})
    mser_cfg = config.setdefault("mser_candidate", {})
    texture_cfg = config.setdefault("texture_candidate", {})
    refine_cfg = config.setdefault("candidate_refinement", {})
    final_filter_cfg = config.setdefault("final_box_filter", {})
    road_cfg = config.setdefault("road_roi", {})
    suppress_cfg = config.setdefault("wet_shadow_suppression", {})
    mask_filter_cfg = config.setdefault("mask_candidate_filter", {})
    pipeline_cfg = config.setdefault("pipeline", {})

    for key, value in overrides.items():
        if value is None:
            continue
        if key == "classifier_threshold":
            cls_cfg["decision_threshold"] = float(value)
        elif key == "final_score_threshold":
            if value == "off":
                pipeline_cfg.pop("final_score_threshold", None)
            else:
                pipeline_cfg["final_score_threshold"] = float(value)
        elif key == "mser_threshold":
            mser_cfg["decision_threshold"] = float(value)
        elif key == "mser_max_detections":
            mser_cfg["max_detections"] = int(value)
        elif key == "texture_min_score":
            texture_cfg["min_score"] = float(value)
        elif key == "texture_max_proposals":
            texture_cfg["max_proposals"] = int(value)
        elif key == "refine_boxes":
            refine_cfg["enabled"] = bool(value)
        elif key == "refine_min_width":
            refine_cfg["min_width"] = int(value)
        elif key == "refine_min_height":
            refine_cfg["min_height"] = int(value)
        elif key == "refine_expand_x":
            refine_cfg["expand_x"] = float(value)
        elif key == "refine_expand_y":
            refine_cfg["expand_y"] = float(value)
        elif key == "final_geometry_filter":
            final_filter_cfg["enabled"] = bool(value)
        elif key == "final_min_area":
            final_filter_cfg["min_area"] = int(value)
        elif key == "final_max_aspect_ratio":
            final_filter_cfg["max_aspect_ratio"] = float(value)
        elif key == "road_roi_enabled":
            road_cfg["enabled"] = bool(value)
        elif key == "road_roi_y_start":
            road_cfg["y_start_ratio"] = float(value)
        elif key == "road_roi_top_width":
            road_cfg["top_width_ratio"] = float(value)
        elif key == "wet_shadow_enabled":
            suppress_cfg["enabled"] = bool(value)
        elif key == "wet_shadow_max_coverage":
            mask_filter_cfg["max_suppression_coverage"] = float(value)
        elif key == "wet_shadow_smooth_std":
            suppress_cfg["smooth_std_max"] = float(value)
        elif key == "canny_threshold1":
            edge_cfg["canny_threshold1"] = int(value)
        elif key == "canny_threshold2":
            edge_cfg["canny_threshold2"] = int(value)
        elif key == "adaptive_block_size":
            seg_cfg["adaptive_block_size"] = _ensure_odd_at_least_3(int(value))
        elif key == "adaptive_c":
            seg_cfg["adaptive_c"] = int(value)


def _ensure_odd_at_least_3(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image
