from __future__ import annotations

"""CLI chính để train, predict, evaluate, visualize và chạy sweep.

Các script phụ trong `scripts/` chủ yếu gom artifact/báo cáo. Còn file này là
điểm vào chính của pipeline khi cần chạy mô hình trên dữ liệu.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.classification import save_model, train_validate_classifier
from src.data_sampling import build_training_dataset
from src.evaluation import evaluate_dataset
from src.parameter_sweep import sweep_classifier_parameter, sweep_pipeline_parameter
from src.pipeline import run_full_pipeline
from src.runtime_profiles import apply_runtime_profile
from src.utils import (
    annotation_path_for_image,
    ensure_dir,
    iter_dataset,
    load_annotation,
    load_config,
    load_image,
    save_image,
    scale_annotation,
    box_from_record,
)
from src.visualization import draw_gt_pred_overlay, save_ground_truth_preview, save_pipeline_steps


VALID_CANDIDATE_SOURCES = ["edge", "threshold", "merged", "hybrid_mser", "sliding"]


def main() -> None:
    """Parse tham số CLI và chuyển sang đúng mode xử lý."""
    parser = argparse.ArgumentParser(description="Classical CV pothole detection pipeline.")
    parser.add_argument("--mode", choices=["predict", "evaluate", "visualize-gt", "train", "sweep"], default="predict")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--profile",
        choices=["config", "precision", "balanced", "recall", "external_recall"],
        default="config",
        help="Runtime preset without editing config.yaml. external_recall is for out-of-dataset demo images and may increase FP.",
    )
    parser.add_argument(
        "--candidate_source",
        choices=VALID_CANDIDATE_SOURCES,
        help="Override final candidate source for predict/evaluate.",
    )
    parser.add_argument("--image")
    parser.add_argument("--image_dir")
    parser.add_argument("--annotation_dir")
    parser.add_argument("--dataset_dir")
    parser.add_argument("--output_dir")
    parser.add_argument("--prediction_dir", help="Directory for saved prediction/overlay images during evaluation.")
    parser.add_argument("--model_path", help="Override classifier model path for predict/evaluate.")
    parser.add_argument("--iou_thresholds", nargs="+", type=float, help="IoU thresholds for evaluation, e.g. 0.5 0.3.")
    parser.add_argument("--save_intermediate", action="store_true")
    parser.add_argument("--no_classifier", action="store_true", help="Disable trained classifier and evaluate geometry candidates only.")
    parser.add_argument("--disable_texture", action="store_true", help="Disable texture/edge-density window proposals at runtime.")
    parser.add_argument("--sweep", choices=["canny", "adaptive", "classifier", "all"], default="all")
    args = parser.parse_args()

    config = load_config(args.config)
    apply_runtime_profile(config, args.profile)
    if args.disable_texture:
        config.setdefault("texture_candidate", {})["enabled"] = False
    image_dir, annotation_dir = _resolve_dataset_dirs(args, config)

    if args.mode == "predict":
        if not args.image:
            raise ValueError("--image is required for predict mode")
        run_predict(
            Path(args.image),
            config,
            args.output_dir,
            args.save_intermediate,
            not args.no_classifier,
            args.candidate_source,
            args.model_path,
        )
    elif args.mode == "evaluate":
        run_evaluate(
            image_dir,
            annotation_dir,
            config,
            args.output_dir,
            args.prediction_dir,
            not args.no_classifier,
            args.candidate_source,
            args.model_path,
            args.iou_thresholds,
        )
    elif args.mode == "visualize-gt":
        run_visualize_gt(image_dir, annotation_dir, config, args.output_dir)
    elif args.mode == "train":
        run_train(image_dir, annotation_dir, config, args.output_dir)
    elif args.mode == "sweep":
        run_sweep(image_dir, annotation_dir, config, args.sweep)


def run_predict(
    image_path: Path,
    config: dict,
    output_dir: str | None,
    save_intermediate: bool,
    use_classifier: bool,
    candidate_source: str | None,
    model_path: str | None,
) -> None:
    """Chạy pipeline trên một ảnh và lưu ảnh prediction.

    Khi bật `--save_intermediate`, các ảnh từ từng bước xử lý được lưu để đưa
    vào report/notebook.
    """
    image = load_image(image_path)
    result = run_full_pipeline(image, config, model_path=model_path, use_classifier=use_classifier, candidate_source=candidate_source)
    output_root = ensure_dir(output_dir or config["paths"]["predictions"])
    save_image(output_root / f"{image_path.stem}_prediction.png", result["output_image"])
    if save_intermediate:
        save_pipeline_steps(result["steps"], Path(config["paths"]["intermediate"]) / image_path.stem)
    print(f"Saved prediction to {output_root / f'{image_path.stem}_prediction.png'}")


def run_evaluate(
    image_dir: Path,
    annotation_dir: Path,
    config: dict,
    output_dir: str | None,
    prediction_dir: str | None,
    use_classifier: bool,
    candidate_source: str | None,
    model_path: str | None,
    iou_thresholds: list[float] | None,
) -> None:
    """Chạy detector trên cả dataset và lưu metric/prediction.

    Hàm này tạo:
    - ảnh prediction và overlay trong `prediction_dir`;
    - `final_results*.csv` theo từng IoU threshold;
    - `predictions.json` và `ground_truths.json` để sweep score hậu kỳ.
    """
    predictions = {}
    ground_truths = {}
    pred_dir = ensure_dir(prediction_dir or config["paths"]["predictions"])
    for image_path, ann_path in iter_dataset(image_dir, annotation_dir):
        image = load_image(image_path)
        result = run_full_pipeline(image, config, model_path=model_path, use_classifier=use_classifier, candidate_source=candidate_source)
        annotation = scale_annotation(load_annotation(ann_path), tuple(config["image"]["target_size"]))
        predictions[image_path.name] = result["final_boxes"]
        ground_truths[image_path.name] = annotation.get("boxes", [])
        save_image(pred_dir / f"{image_path.stem}_prediction.png", result["output_image"])
        overlay = draw_gt_pred_overlay(result["image"], annotation.get("boxes", []), result["final_boxes"])
        save_image(pred_dir / f"{image_path.stem}_overlay.png", overlay)

    output_root = ensure_dir(output_dir or config["paths"]["metrics"])
    # Có thể ghi nhiều CSV cùng lúc, ví dụ IoU=0.5 là chính và IoU=0.3 là phân tích phụ.
    thresholds = iou_thresholds or [float(config["evaluation"]["iou_threshold"])]
    for index, threshold in enumerate(thresholds):
        table = evaluate_dataset(predictions, ground_truths, threshold)
        suffix = "" if index == 0 else f"_iou_{str(threshold).replace('.', '_')}"
        output_path = output_root / f"final_results{suffix}.csv"
        table.to_csv(output_path, index=False)
        print(f"IoU threshold = {threshold}")
        print(table.tail(1).to_string(index=False))
        print(f"Saved metrics to {output_path}")
    (output_root / "predictions.json").write_text(json.dumps(_boxes_for_json(predictions), indent=2), encoding="utf-8")
    (output_root / "ground_truths.json").write_text(json.dumps(_boxes_for_json(ground_truths), indent=2), encoding="utf-8")
    print(f"Saved predictions to {pred_dir}")


def run_visualize_gt(image_dir: Path, annotation_dir: Path, config: dict, output_dir: str | None) -> None:
    """Vẽ nhanh ground-truth boxes để kiểm tra annotation."""
    output_root = ensure_dir(output_dir or Path(config["paths"]["intermediate"]) / "ground_truth")
    count = 0
    for image_path, ann_path in iter_dataset(image_dir, annotation_dir):
        image = load_image(image_path)
        annotation = load_annotation(ann_path)
        save_ground_truth_preview(image, annotation, output_root / f"{image_path.stem}_gt.png")
        count += 1
    print(f"Saved {count} ground-truth previews to {output_root}")


def run_train(image_dir: Path, annotation_dir: Path, config: dict, output_dir: str | None) -> None:
    """Trích patch từ split train và huấn luyện SVM/KNN."""
    patches, labels = build_training_dataset(image_dir, annotation_dir, config)
    if not patches:
        raise ValueError("No training patches were extracted. Check dataset and annotations.")
    cls_cfg = config["classifier"]
    model, metrics = train_validate_classifier(
        patches,
        labels,
        model_type=cls_cfg["model_type"],
        patch_size=tuple(cls_cfg["patch_size"]),
        svm_c=cls_cfg["svm_c"],
        knn_k=cls_cfg["knn_k"],
        random_state=cls_cfg["random_state"],
    )
    save_model(model, config["paths"]["model"])
    output_root = ensure_dir(output_dir or config["paths"]["metrics"])
    metrics_path = output_root / "classifier_metrics.csv"
    pd.DataFrame([{**metrics, "n_patches": len(patches), "n_positive": sum(labels), "n_negative": len(labels) - sum(labels)}]).to_csv(
        metrics_path,
        index=False,
    )
    print(f"Saved model to {config['paths']['model']}")
    print(f"Saved classifier metrics to {metrics_path}")


def run_sweep(image_dir: Path, annotation_dir: Path, config: dict, sweep: str) -> None:
    """Chạy khảo sát tham số bắt buộc cho report/lab notebook."""
    output_dir = config["paths"]["parameter_sweep"]
    if sweep in {"canny", "all"}:
        sweep_pipeline_parameter(
            config,
            image_dir,
            annotation_dir,
            "canny_threshold",
            config["parameter_sweep"]["canny_thresholds"],
            output_dir,
        )
    if sweep in {"adaptive", "all"}:
        sweep_pipeline_parameter(
            config,
            image_dir,
            annotation_dir,
            "adaptive_block_size",
            config["parameter_sweep"]["adaptive_block_sizes"],
            output_dir,
        )
    if sweep in {"classifier", "all"}:
        cls_cfg = config["classifier"]
        if cls_cfg["model_type"] == "knn":
            sweep_classifier_parameter(
                config,
                image_dir,
                annotation_dir,
                "knn_k",
                config["parameter_sweep"]["knn_k_values"],
                output_dir,
            )
        else:
            sweep_classifier_parameter(
                config,
                image_dir,
                annotation_dir,
                "svm_c",
                config["parameter_sweep"]["svm_c_values"],
                output_dir,
            )
    print(f"Saved sweep outputs to {output_dir}")


def _resolve_dataset_dirs(args: argparse.Namespace, config: dict) -> tuple[Path, Path]:
    """Ưu tiên CLI args; nếu không có thì dùng sample dataset trong config."""
    if args.dataset_dir:
        root = Path(args.dataset_dir)
        return root / "images", root / "annotations"
    image_dir = Path(args.image_dir or config["paths"]["sample_images"])
    annotation_dir = Path(args.annotation_dir or config["paths"]["sample_annotations"])
    return image_dir, annotation_dir


def _boxes_for_json(items: dict[str, list]) -> dict[str, list[dict]]:
    """Chuẩn hóa box record trước khi ghi JSON để dễ tái đánh giá."""
    cleaned = {}
    for image_id, boxes in items.items():
        cleaned[image_id] = []
        for record in boxes:
            if isinstance(record, dict):
                box = record.get("box", record)
                source = record.get("source")
                score = record.get("score")
            else:
                box = record
                source = None
                score = None
            x_min, y_min, x_max, y_max = box_from_record(box)
            item = {"box": [x_min, y_min, x_max, y_max]}
            if source is not None:
                item["source"] = str(source)
            if score is not None:
                item["score"] = float(score)
            cleaned[image_id].append(item)
    return cleaned


if __name__ == "__main__":
    main()
