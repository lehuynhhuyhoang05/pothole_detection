from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import apply_runtime_profile
from src.classification import save_model, train_validate_classifier
from src.data_sampling import build_training_dataset
from src.evaluation import evaluate_dataset
from src.pipeline import run_full_pipeline
from src.utils import ensure_dir, iter_dataset, load_annotation, load_config, load_image, save_image, scale_annotation
from src.visualization import make_comparison_grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Run split-aware SVM C sweep: train split -> validation split.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--train_image_dir", default="data/splits/train/images")
    parser.add_argument("--train_annotation_dir", default="data/splits/train/annotations")
    parser.add_argument("--eval_image_dir", default="data/splits/val/images")
    parser.add_argument("--eval_annotation_dir", default="data/splits/val/annotations")
    parser.add_argument("--output_dir", default="outputs/parameter_sweep/svm_c_split")
    parser.add_argument("--values", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    parser.add_argument("--profile", choices=["precision", "balanced"], default="balanced")
    parser.add_argument("--disable_texture", action="store_true")
    args = parser.parse_args()

    base_config = load_config(args.config)
    apply_runtime_profile(base_config, args.profile)
    if args.disable_texture:
        base_config.setdefault("texture_candidate", {})["enabled"] = False

    output_dir = ensure_dir(args.output_dir)
    model_dir = ensure_dir(output_dir / "models")
    patches, labels = build_training_dataset(args.train_image_dir, args.train_annotation_dir, base_config)
    if not patches:
        raise ValueError("No training patches extracted")

    rows: list[dict[str, Any]] = []
    image_results: dict[str, Any] = {}
    sample_image_path = next(iter_dataset(args.eval_image_dir, args.eval_annotation_dir))[0]

    for value in args.values:
        config = copy.deepcopy(base_config)
        config["classifier"]["model_type"] = "svm"
        config["classifier"]["svm_c"] = float(value)
        model, classifier_metrics = train_validate_classifier(
            patches,
            labels,
            model_type="svm",
            patch_size=tuple(config["classifier"]["patch_size"]),
            svm_c=float(value),
            knn_k=config["classifier"]["knn_k"],
            random_state=config["classifier"]["random_state"],
        )
        model_path = model_dir / f"svm_c_{value}.pkl"
        save_model(model, model_path)

        sample_result = run_full_pipeline(load_image(sample_image_path), config, model_path=model_path, use_classifier=True)
        image_results[f"C={value}"] = sample_result["output_image"]

        detection_metrics = _evaluate_model(args.eval_image_dir, args.eval_annotation_dir, config, model_path)
        mean_row = detection_metrics[detection_metrics["image_id"] == "MEAN"].iloc[0].to_dict()
        mean_row["param_name"] = "svm_c"
        mean_row["param_value"] = value
        for metric_name, metric_value in classifier_metrics.items():
            mean_row[f"classifier_{metric_name}"] = metric_value
        rows.append(mean_row)
        detection_metrics.to_csv(output_dir / f"svm_c_{value}_per_image.csv", index=False)

    metric_table = pd.DataFrame(rows)
    metric_table.to_csv(output_dir / "metrics.csv", index=False)
    grid = make_comparison_grid(list(image_results.values()), list(image_results.keys()))
    save_image(output_dir / "comparison_grid.png", grid)
    print(metric_table.to_string(index=False))
    print(f"Saved split-aware classifier sweep to {output_dir}")


def _evaluate_model(image_dir: str | Path, annotation_dir: str | Path, config: dict[str, Any], model_path: Path) -> pd.DataFrame:
    predictions = {}
    ground_truths = {}
    for image_path, ann_path in iter_dataset(image_dir, annotation_dir):
        image = load_image(image_path)
        result = run_full_pipeline(image, config, model_path=model_path, use_classifier=True)
        annotation = scale_annotation(load_annotation(ann_path), tuple(config["image"]["target_size"]))
        predictions[image_path.name] = result["final_boxes"]
        ground_truths[image_path.name] = annotation.get("boxes", [])
    return evaluate_dataset(predictions, ground_truths, config["evaluation"]["iou_threshold"])


if __name__ == "__main__":
    main()
