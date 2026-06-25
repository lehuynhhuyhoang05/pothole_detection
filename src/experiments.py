from __future__ import annotations

"""Các thí nghiệm so sánh biến thể pipeline.

Module này phục vụ phần ablation: baseline tiền xử lý, nhánh edge/threshold,
và classifier/hybrid proposal. Kết quả giúp giải thích phần nào trong pipeline
thật sự đóng góp vào metric final.
"""

import copy
from pathlib import Path
from typing import Any, Callable

import cv2
import pandas as pd

from src.contour_detection import contours_to_boxes, filter_contours, find_contours
from src.edge_detection import apply_canny, close_edges
from src.evaluation import evaluate_dataset
from src.pipeline import run_full_pipeline
from src.preprocessing import apply_clahe, denoise, resize_image, to_gray
from src.utils import ensure_dir, iter_dataset, load_annotation, load_image, save_image, scale_annotation
from src.visualization import draw_gt_pred_overlay


def evaluate_prediction_fn(
    name: str,
    prediction_fn: Callable[[Any], dict[str, Any]],
    image_dir: str | Path,
    annotation_dir: str | Path,
    config: dict[str, Any],
    output_dir: str | Path,
    save_overlay_limit: int = 10,
) -> pd.DataFrame:
    """Đánh giá một hàm predict bất kỳ trên dataset và lưu CSV/overlay mẫu."""
    predictions: dict[str, list[Any]] = {}
    ground_truths: dict[str, list[Any]] = {}
    overlay_dir = ensure_dir(Path(output_dir) / "overlays" / name)
    target_size = tuple(config["image"]["target_size"])

    for index, (image_path, ann_path) in enumerate(iter_dataset(image_dir, annotation_dir)):
        image = load_image(image_path)
        annotation = scale_annotation(load_annotation(ann_path), target_size)
        result = prediction_fn(image)
        predictions[image_path.name] = result["boxes"]
        ground_truths[image_path.name] = annotation.get("boxes", [])
        if index < save_overlay_limit:
            overlay = draw_gt_pred_overlay(result["image"], annotation.get("boxes", []), result["boxes"])
            save_image(overlay_dir / f"{image_path.stem}_{name}.png", overlay)

    table = evaluate_dataset(predictions, ground_truths, config["evaluation"]["iou_threshold"])
    ensure_dir(output_dir)
    table.to_csv(Path(output_dir) / f"{name}.csv", index=False)
    return table


def run_baseline_experiments(
    image_dir: str | Path,
    annotation_dir: str | Path,
    config: dict[str, Any],
    output_dir: str | Path,
) -> pd.DataFrame:
    """So sánh baseline Canny/Contour với các mức tiền xử lý khác nhau."""
    variants = {
        "baseline_gray_canny_contour": lambda image: _edge_baseline(image, config, use_blur=False, use_clahe=False, use_morphology=False),
        "blur_canny_contour": lambda image: _edge_baseline(image, config, use_blur=True, use_clahe=False, use_morphology=False),
        "clahe_blur_canny_morph_contour": lambda image: _edge_baseline(image, config, use_blur=True, use_clahe=True, use_morphology=True),
    }
    return _run_variant_group(variants, image_dir, annotation_dir, config, Path(output_dir) / "baseline")


def run_branch_experiments(
    image_dir: str | Path,
    annotation_dir: str | Path,
    config: dict[str, Any],
    output_dir: str | Path,
) -> pd.DataFrame:
    """So sánh nhánh edge, nhánh threshold và bản merge khi chưa dùng classifier."""
    variants = {
        "edge_only": lambda image: _full_pipeline_boxes(image, config, candidate_source="edge", use_classifier=False),
        "threshold_only": lambda image: _full_pipeline_boxes(image, config, candidate_source="threshold", use_classifier=False),
        "merged_edge_threshold": lambda image: _full_pipeline_boxes(image, config, candidate_source="merged", use_classifier=False),
    }
    return _run_variant_group(variants, image_dir, annotation_dir, config, Path(output_dir) / "branches")


def run_classifier_experiments(
    image_dir: str | Path,
    annotation_dir: str | Path,
    config: dict[str, Any],
    output_dir: str | Path,
) -> pd.DataFrame:
    """So sánh geometry-only, SVM trên contour và hybrid MSER/SVM."""
    svm_config = copy.deepcopy(config)
    svm_config["classifier"]["model_type"] = "svm"
    variants = {
        "geometry_only": lambda image: _full_pipeline_boxes(image, config, candidate_source="merged", use_classifier=False),
        "contour_svm_classifier": lambda image: _full_pipeline_boxes(image, svm_config, candidate_source="merged", use_classifier=True),
        "hybrid_mser_svm": lambda image: _full_pipeline_boxes(image, svm_config, candidate_source="hybrid_mser", use_classifier=True),
    }
    if config.get("sliding_detector", {}).get("include_in_experiments", False):
        variants["sliding_hog_svm"] = lambda image: _full_pipeline_boxes(
            image,
            svm_config,
            candidate_source="sliding",
            use_classifier=True,
        )
    return _run_variant_group(variants, image_dir, annotation_dir, config, Path(output_dir) / "classifier")


def _run_variant_group(
    variants: dict[str, Callable[[Any], dict[str, Any]]],
    image_dir: str | Path,
    annotation_dir: str | Path,
    config: dict[str, Any],
    output_dir: Path,
) -> pd.DataFrame:
    """Chạy một nhóm biến thể và tạo file summary.csv."""
    rows = []
    ensure_dir(output_dir)
    for name, fn in variants.items():
        table = evaluate_prediction_fn(name, fn, image_dir, annotation_dir, config, output_dir)
        mean_row = table[table["image_id"] == "MEAN"].iloc[0].to_dict()
        mean_row["variant"] = name
        rows.append(mean_row)
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    return summary


def _edge_baseline(
    image: Any,
    config: dict[str, Any],
    use_blur: bool,
    use_clahe: bool,
    use_morphology: bool,
) -> dict[str, Any]:
    """Baseline edge/contour tối giản để thấy lợi ích của tiền xử lý."""
    resized = resize_image(image, tuple(config["image"]["target_size"]))
    working = resized
    if use_clahe:
        prep_cfg = config["preprocessing"]
        working = apply_clahe(
            working,
            clip_limit=prep_cfg["clahe_clip_limit"],
            tile_grid_size=tuple(prep_cfg["clahe_tile_grid_size"]),
        )
    gray = to_gray(working)
    if use_blur:
        kernel_size = config["preprocessing"]["blur_kernel_size"]
        gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    edge_cfg = config["edge"]
    contour_cfg = config["contours"]
    edge_map = apply_canny(gray, edge_cfg["canny_threshold1"], edge_cfg["canny_threshold2"])
    if use_morphology:
        edge_map = close_edges(edge_map, edge_cfg["morphology_kernel_size"])
    contours = find_contours(edge_map)
    contours = filter_contours(
        contours,
        contour_cfg["min_area"],
        contour_cfg["max_area"],
        contour_cfg["min_solidity"],
        contour_cfg["min_aspect_ratio"],
        contour_cfg["max_aspect_ratio"],
    )
    boxes = [{"box": box, "source": "baseline"} for box in contours_to_boxes(contours)]
    return {"image": resized, "boxes": boxes}


def _full_pipeline_boxes(
    image: Any,
    config: dict[str, Any],
    candidate_source: str,
    use_classifier: bool,
) -> dict[str, Any]:
    """Wrapper lấy output box từ pipeline chính cho từng biến thể."""
    result = run_full_pipeline(
        image,
        config,
        use_classifier=use_classifier,
        candidate_source=candidate_source,
    )
    return {"image": result["image"], "boxes": result["final_boxes"]}
