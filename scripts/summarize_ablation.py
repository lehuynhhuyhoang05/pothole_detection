from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


SOURCES = [
    (
        "01_raw_gray_canny_contour",
        "Raw grayscale + Canny + contour",
        Path("outputs/metrics/ablation_test/baseline/baseline_gray_canny_contour.csv"),
    ),
    (
        "02_blur_canny_contour",
        "Gaussian blur + Canny + contour",
        Path("outputs/metrics/ablation_test/baseline/blur_canny_contour.csv"),
    ),
    (
        "03_clahe_blur_canny_morph_contour",
        "CLAHE + blur + Canny + morphology + contour",
        Path("outputs/metrics/ablation_test/baseline/clahe_blur_canny_morph_contour.csv"),
    ),
    (
        "04_edge_only",
        "Edge branch only, no classifier",
        Path("outputs/metrics/ablation_test/branches/edge_only.csv"),
    ),
    (
        "05_threshold_only",
        "Threshold branch only, no classifier",
        Path("outputs/metrics/ablation_test/branches/threshold_only.csv"),
    ),
    (
        "06_edge_threshold_merged",
        "Merged edge + threshold candidates, no classifier",
        Path("outputs/metrics/ablation_test/branches/merged_edge_threshold.csv"),
    ),
    (
        "07_merged_svm",
        "Merged candidates + HOG/LBP/HSV SVM",
        Path("outputs/metrics/ablation_test/classifier/contour_svm_classifier.csv"),
    ),
    (
        "08_hybrid_no_texture",
        "Hybrid MSER + SVM, texture disabled",
        Path("outputs/metrics/split_test_balanced_no_texture/final_results.csv"),
    ),
    (
        "09_hybrid_texture_balanced",
        "Hybrid MSER + texture + SVM, balanced profile",
        Path("outputs/metrics/split_test_balanced_texture/final_results.csv"),
    ),
    (
        "10_recall_profile_raw",
        "Recall profile before score filter",
        Path("outputs/metrics/split_test_recall_texture/final_results.csv"),
    ),
    (
        "11_final_recall_score_filter",
        "Final recall profile + score >= 0.5",
        Path("outputs/metrics/split_test_recall_score05_pipeline/final_results.csv"),
    ),
    (
        "12_final_score_geometry_filter",
        "Final score >= 0.5 + geometry filter",
        Path("outputs/metrics/split_test_final_geometry_filter/final_results.csv"),
    ),
    (
        "13_final_wet_shadow_filter",
        "Final geometry + wet/shadow suppression",
        Path("outputs/metrics/split_test_wet_shadow_filter/final_results.csv"),
    ),
]


def main() -> None:
    output_dir = Path("outputs/metrics/ablation_summary")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, description, path in SOURCES:
        if not path.exists():
            raise FileNotFoundError(f"Missing ablation source: {path}")
        row = _mean_row(path)
        rows.append(
            {
                "variant": variant,
                "description": description,
                "tp": int(float(row["tp"])),
                "fp": int(float(row["fp"])),
                "fn": int(float(row["fn"])),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
                "mean_iou": float(row["mean_iou"]),
                "source": str(path).replace("\\", "/"),
            }
        )
    _write_csv(output_dir / "ablation_summary.csv", rows)
    _write_markdown(output_dir / "ablation_summary.md", rows)
    print(f"Saved ablation summary to {output_dir}")


def _mean_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["image_id"] == "MEAN":
            return row
    raise ValueError(f"No MEAN row in {path}")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "# Ablation summary on official test split",
        "",
        "| Variant | Description | TP | FP | FN | Precision | Recall | F1 | mean IoU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {variant} | {description} | {tp} | {fp} | {fn} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {mean_iou:.3f} |".format(
                **row
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
