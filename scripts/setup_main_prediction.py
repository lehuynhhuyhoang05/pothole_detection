from __future__ import annotations

"""Gom các artifact quan trọng nhất vào `outputs/main_prediction`.

Thư mục prediction đầy đủ của final test run có 200 ảnh nên khá nặng. Script này
tạo một output chính gọn hơn để demo/báo cáo: metric final, manifest, README và
một số ảnh đại diện. Full prediction vẫn nằm ở
`outputs/predictions/split_test_wet_shadow_filter/`.
"""

import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ensure_dir


FINAL_METRICS_DIR = Path("outputs/metrics/split_test_wet_shadow_filter")
FINAL_PREDICTION_DIR = Path("outputs/predictions/split_test_wet_shadow_filter")
FAILURE_GALLERY_DIR = Path("report/figures/failure_gallery")
OUTPUT_DIR = Path("outputs/main_prediction")

SELECTED_CASES = [
    "potholes249",
    "potholes408",
    "potholes468",
    "potholes520",
    "potholes662",
    "potholes120",
]


def main() -> None:
    if not FINAL_METRICS_DIR.exists():
        raise FileNotFoundError(f"Missing final metrics folder: {FINAL_METRICS_DIR}")
    if not FINAL_PREDICTION_DIR.exists():
        raise FileNotFoundError(f"Missing final prediction folder: {FINAL_PREDICTION_DIR}")

    metrics_dir = ensure_dir(OUTPUT_DIR / "metrics")
    examples_dir = ensure_dir(OUTPUT_DIR / "selected_examples")
    ensure_dir(OUTPUT_DIR)

    copied_metrics = _copy_metrics(metrics_dir)
    copied_examples = _copy_selected_examples(examples_dir)
    summary = _read_mean_metrics(FINAL_METRICS_DIR / "final_results.csv")
    supplementary = _read_mean_metrics(FINAL_METRICS_DIR / "final_results_iou_0_3.csv")

    manifest = {
        "purpose": "Main prediction output for report/demo",
        "full_prediction_dir": str(FINAL_PREDICTION_DIR).replace("\\", "/"),
        "metrics_dir": str(metrics_dir).replace("\\", "/"),
        "selected_examples_dir": str(examples_dir).replace("\\", "/"),
        "iou_0_5_mean": summary,
        "iou_0_3_mean": supplementary,
        "copied_metrics": copied_metrics,
        "selected_examples": copied_examples,
    }
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readme(summary, supplementary, copied_examples)
    print(f"Prepared main prediction output at {OUTPUT_DIR}")


def _copy_metrics(metrics_dir: Path) -> list[str]:
    copied = []
    for name in ["final_results.csv", "final_results_iou_0_3.csv", "predictions.json", "ground_truths.json"]:
        source = FINAL_METRICS_DIR / name
        if source.exists():
            destination = metrics_dir / name
            shutil.copy2(source, destination)
            copied.append(str(destination).replace("\\", "/"))
    if (FAILURE_GALLERY_DIR / "failure_gallery_cases.csv").exists():
        destination = metrics_dir / "failure_gallery_cases.csv"
        shutil.copy2(FAILURE_GALLERY_DIR / "failure_gallery_cases.csv", destination)
        copied.append(str(destination).replace("\\", "/"))
    return copied


def _copy_selected_examples(examples_dir: Path) -> list[str]:
    copied = []
    for stem in SELECTED_CASES:
        for suffix in ["prediction", "overlay"]:
            source = FINAL_PREDICTION_DIR / f"{stem}_{suffix}.png"
            if not source.exists():
                continue
            destination = examples_dir / source.name
            shutil.copy2(source, destination)
            copied.append(str(destination).replace("\\", "/"))
    if (FAILURE_GALLERY_DIR / "failure_gallery_grid.png").exists():
        destination = examples_dir / "failure_gallery_grid.png"
        shutil.copy2(FAILURE_GALLERY_DIR / "failure_gallery_grid.png", destination)
        copied.append(str(destination).replace("\\", "/"))
    return copied


def _read_mean_metrics(path: Path) -> dict[str, float | int | str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    mean = next(row for row in rows if row["image_id"] == "MEAN")
    parsed: dict[str, float | int | str] = {"image_id": mean["image_id"]}
    for key in ["tp", "fp", "fn"]:
        parsed[key] = int(float(mean[key]))
    for key in ["precision", "recall", "f1", "mean_iou"]:
        parsed[key] = float(mean[key])
    return parsed


def _write_readme(
    summary: dict[str, float | int | str],
    supplementary: dict[str, float | int | str],
    copied_examples: list[str],
) -> None:
    lines = [
        "# Main Prediction Output",
        "",
        "Thư mục này là output chính để mở nhanh khi demo hoặc viết báo cáo.",
        "",
        "Full prediction gồm 200 ảnh vẫn nằm ở:",
        "",
        "```text",
        str(FINAL_PREDICTION_DIR).replace("\\", "/"),
        "```",
        "",
        "## Final metric",
        "",
        "| IoU | TP | FP | FN | Precision | Recall | F1 | mean IoU |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| 0.5 | {tp} | {fp} | {fn} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {mean_iou:.3f} |".format(
            **summary
        ),
        "| 0.3 | {tp} | {fp} | {fn} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {mean_iou:.3f} |".format(
            **supplementary
        ),
        "",
        "## Selected examples",
        "",
    ]
    for path in copied_examples:
        lines.append(f"- `{path}`")
    lines.extend(
        [
            "",
            "## Recreate",
            "",
            "```powershell",
            "python -B scripts/setup_main_prediction.py",
            "```",
        ]
    )
    (OUTPUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
