from __future__ import annotations

"""Chạy khảo sát tham số và sinh bảng/hình cho lab report."""

import copy
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.classification import save_model, train_validate_classifier
from src.data_sampling import build_training_dataset
from src.evaluation import evaluate_dataset
from src.pipeline import run_full_pipeline
from src.utils import ensure_dir, iter_dataset, load_annotation, load_image, save_image, scale_annotation
from src.visualization import make_comparison_grid


def run_single_image_sweep(
    stage_fn: Callable[..., Any],
    param_name: str,
    param_values: list[Any],
    sample_image: Any,
    **fixed_kwargs: Any,
) -> dict[Any, Any]:
    """Chạy một hàm xử lý trên một ảnh với nhiều giá trị tham số."""
    results = {}
    for value in param_values:
        kwargs = dict(fixed_kwargs)
        kwargs[param_name] = value
        results[value] = stage_fn(sample_image, **kwargs)
    return results


def run_dataset_sweep(
    pipeline_fn: Callable[..., list[Any]],
    param_name: str,
    param_values: list[Any],
    test_images: list[Path],
    ground_truths: dict[str, list[Any]],
    **fixed_kwargs: Any,
) -> pd.DataFrame:
    """Đánh giá một tham số trên cả dataset và trả bảng metric."""
    rows = []
    for value in param_values:
        predictions = {}
        for image_path in test_images:
            predictions[image_path.name] = pipeline_fn(image_path, **{**fixed_kwargs, param_name: value})
        metrics = evaluate_dataset(predictions, ground_truths, fixed_kwargs.get("iou_threshold", 0.5))
        mean_row = metrics[metrics["image_id"] == "MEAN"].iloc[0].to_dict()
        mean_row[param_name] = value
        rows.append(mean_row)
    return pd.DataFrame(rows)


def generate_sweep_report(
    param_name: str,
    image_results: dict[Any, Any],
    metric_table: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Lưu comparison grid, metrics.csv và notes.md cho một sweep.

    `notes.md` được tạo để nhóm có chỗ ghi nhận xét theo yêu cầu lab report:
    tham số làm ảnh thay đổi ra sao, metric thay đổi ra sao và vì sao chọn giá
    trị cuối. Nếu file đã tồn tại thì không ghi đè, tránh mất nhận xét thủ công.
    """
    root = ensure_dir(Path(output_dir) / param_name)
    titles = [f"{param_name}={value}" for value in image_results.keys()]
    grid = make_comparison_grid(list(image_results.values()), titles)
    save_image(root / "comparison_grid.png", grid)
    metric_table.to_csv(root / "metrics.csv", index=False)
    notes_path = root / "notes.md"
    if not notes_path.exists():
        notes_path.write_text(
            "\n".join(
                [
                    f"# Khảo sát {param_name}",
                    "",
                    "## Ảnh thay đổi như thế nào",
                    "- Quan sát `comparison_grid.png` để so sánh mức nhiễu, độ liền mạch của biên/mask và số vùng ứng viên khi thay đổi tham số.",
                    "",
                    "## Metric thay đổi như thế nào",
                    "- Đọc `metrics.csv`, ưu tiên so sánh Precision, Recall, F1 và mean_IoU. Tham số tốt không chỉ nhìn ảnh đẹp mà phải cải thiện metric hoặc giảm lỗi rõ ràng.",
                    "",
                    "## Giá trị chọn làm mặc định",
                    "- Chọn giá trị cân bằng giữa recall và false positive. Nếu metric thấp, ghi rõ đây là giới hạn của kỹ thuật trên dataset thay vì che kết quả.",
                    "",
                ]
            ),
            encoding="utf-8",
        )


def sweep_pipeline_parameter(
    config: dict[str, Any],
    image_dir: str | Path,
    annotation_dir: str | Path,
    param_name: str,
    param_values: list[Any],
    output_dir: str | Path,
    sample_image_path: str | Path | None = None,
) -> pd.DataFrame:
    """Sweep tham số thuộc pipeline ảnh như Canny/adaptive threshold."""
    image_paths = [image for image, _ in iter_dataset(image_dir, annotation_dir)]
    if not image_paths:
        raise FileNotFoundError(f"No image/annotation pairs found in {image_dir} and {annotation_dir}")

    sample_path = Path(sample_image_path) if sample_image_path else image_paths[0]
    image_results = {}
    metric_rows = []

    for value in param_values:
        value_key = tuple(value) if isinstance(value, list) else value
        trial_config = copy.deepcopy(config)
        _set_config_param(trial_config, param_name, value)

        sample_image = load_image(sample_path)
        sample_result = run_full_pipeline(sample_image, trial_config, use_classifier=False)
        image_results[value_key] = _select_step_for_param(sample_result, param_name)

        predictions = {}
        ground_truths = {}
        for image_path, ann_path in iter_dataset(image_dir, annotation_dir):
            image = load_image(image_path)
            result = run_full_pipeline(image, trial_config, use_classifier=False)
            annotation = scale_annotation(load_annotation(ann_path), tuple(trial_config["image"]["target_size"]))
            predictions[image_path.name] = result["final_boxes"]
            ground_truths[image_path.name] = annotation.get("boxes", [])

        table = evaluate_dataset(predictions, ground_truths, trial_config["evaluation"]["iou_threshold"])
        mean_row = table[table["image_id"] == "MEAN"].iloc[0].to_dict()
        mean_row["param_name"] = param_name
        mean_row["param_value"] = str(value_key)
        metric_rows.append(mean_row)

    metric_table = pd.DataFrame(metric_rows)
    generate_sweep_report(param_name, image_results, metric_table, output_dir)
    return metric_table


def sweep_classifier_parameter(
    config: dict[str, Any],
    image_dir: str | Path,
    annotation_dir: str | Path,
    param_name: str,
    param_values: list[Any],
    output_dir: str | Path,
    sample_image_path: str | Path | None = None,
) -> pd.DataFrame:
    """Sweep tham số classifier như SVM C hoặc KNN k."""
    image_paths = [image for image, _ in iter_dataset(image_dir, annotation_dir)]
    if not image_paths:
        raise FileNotFoundError(f"No image/annotation pairs found in {image_dir} and {annotation_dir}")

    patches, labels = build_training_dataset(image_dir, annotation_dir, config)
    if not patches:
        raise ValueError("No classifier patches extracted for sweep")

    sample_path = Path(sample_image_path) if sample_image_path else image_paths[0]
    image_results = {}
    metric_rows = []
    temp_dir = ensure_dir(Path(output_dir) / param_name / "models")

    for value in param_values:
        trial_config = copy.deepcopy(config)
        if param_name == "svm_c":
            trial_config["classifier"]["model_type"] = "svm"
            trial_config["classifier"]["svm_c"] = float(value)
        elif param_name == "knn_k":
            trial_config["classifier"]["model_type"] = "knn"
            trial_config["classifier"]["knn_k"] = int(value)
        else:
            raise ValueError(f"Unsupported classifier sweep parameter: {param_name}")

        model, cls_metrics = train_validate_classifier(
            patches,
            labels,
            model_type=trial_config["classifier"]["model_type"],
            patch_size=tuple(trial_config["classifier"]["patch_size"]),
            svm_c=trial_config["classifier"]["svm_c"],
            knn_k=trial_config["classifier"]["knn_k"],
            random_state=trial_config["classifier"]["random_state"],
        )
        model_path = temp_dir / f"{param_name}_{value}.pkl"
        save_model(model, model_path)

        sample_result = run_full_pipeline(load_image(sample_path), trial_config, model_path=model_path, use_classifier=True)
        image_results[value] = sample_result["output_image"]

        predictions = {}
        ground_truths = {}
        for image_path, ann_path in iter_dataset(image_dir, annotation_dir):
            image = load_image(image_path)
            result = run_full_pipeline(image, trial_config, model_path=model_path, use_classifier=True)
            annotation = scale_annotation(load_annotation(ann_path), tuple(trial_config["image"]["target_size"]))
            predictions[image_path.name] = result["final_boxes"]
            ground_truths[image_path.name] = annotation.get("boxes", [])

        detection_table = evaluate_dataset(predictions, ground_truths, trial_config["evaluation"]["iou_threshold"])
        mean_row = detection_table[detection_table["image_id"] == "MEAN"].iloc[0].to_dict()
        mean_row["param_name"] = param_name
        mean_row["param_value"] = str(value)
        for metric_name, metric_value in cls_metrics.items():
            mean_row[f"classifier_{metric_name}"] = metric_value
        metric_rows.append(mean_row)

    metric_table = pd.DataFrame(metric_rows)
    generate_sweep_report(param_name, image_results, metric_table, output_dir)
    return metric_table


def _set_config_param(config: dict[str, Any], param_name: str, value: Any) -> None:
    """Ghi một giá trị sweep vào đúng nhánh config."""
    if param_name == "canny_threshold":
        config["edge"]["canny_threshold1"] = int(value[0])
        config["edge"]["canny_threshold2"] = int(value[1])
    elif param_name == "adaptive_block_size":
        config["segmentation"]["method"] = "adaptive"
        config["segmentation"]["adaptive_block_size"] = int(value)
    elif param_name == "morphology_kernel":
        config["edge"]["morphology_kernel_size"] = int(value)
        config["segmentation"]["morphology_kernel_size"] = int(value)
    else:
        raise ValueError(f"Unsupported pipeline sweep parameter: {param_name}")


def _select_step_for_param(result: dict[str, Any], param_name: str) -> Any:
    """Chọn ảnh trung gian phù hợp để đưa vào comparison grid."""
    if param_name == "canny_threshold":
        return result["steps"]["05_canny"]
    if param_name == "adaptive_block_size":
        return result["steps"]["09_threshold_mask"]
    return result["steps"]["13_final_predictions"]
