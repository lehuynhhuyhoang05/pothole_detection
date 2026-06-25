from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ensure_dir, save_image


CASES = [
    ("success", "potholes249.png", "Success: one clear pothole, tight box"),
    ("minor_fp", "potholes408.png", "Mostly correct: one TP plus one FP"),
    ("partial_multi", "potholes468.png", "Partial multi-object detection"),
    ("low_recall", "potholes520.png", "Low recall: many potholes missed"),
    ("false_positive", "potholes662.png", "False-positive dominant case"),
    ("false_negative", "potholes120.png", "False negative: all GT missed"),
]


def main() -> None:
    metrics_path = Path("outputs/metrics/split_test_recall_score05_pipeline/final_results.csv")
    prediction_dir = Path("outputs/predictions/split_test_recall_score05_pipeline")
    output_dir = ensure_dir("report/figures/failure_gallery")

    metrics = _read_metrics(metrics_path)
    cells = []
    rows = []

    for case_type, image_id, note in CASES:
        stem = Path(image_id).stem
        source = prediction_dir / f"{stem}_overlay.png"
        if not source.exists():
            raise FileNotFoundError(f"Missing overlay image: {source}")

        metric = metrics[image_id]
        copied = output_dir / f"{case_type}_{stem}_overlay.png"
        shutil.copy2(source, copied)
        title = (
            f"{case_type}: TP={metric['tp']} FP={metric['fp']} FN={metric['fn']} "
            f"F1={float(metric['f1']):.3f}"
        )
        cells.append(_resize_and_title(cv2.imread(str(source)), title, 420))
        rows.append(
            {
                "case_type": case_type,
                "image_id": image_id,
                "tp": metric["tp"],
                "fp": metric["fp"],
                "fn": metric["fn"],
                "precision": metric["precision"],
                "recall": metric["recall"],
                "f1": metric["f1"],
                "mean_iou": metric["mean_iou"],
                "note": note,
                "figure": str(copied).replace("\\", "/"),
            }
        )

    grid = _make_grid(cells, columns=2)
    save_image(output_dir / "failure_gallery_grid.png", grid)
    _write_csv(output_dir / "failure_gallery_cases.csv", rows)
    _write_markdown(output_dir / "failure_gallery_notes.md", rows)
    print(f"Saved failure gallery to {output_dir}")


def _read_metrics(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {row["image_id"]: row for row in rows if row["image_id"] != "MEAN"}


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        "# Failure gallery cases",
        "",
        "| Case | Image | TP | FP | FN | Precision | Recall | F1 | mean IoU | Note |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {case_type} | `{image_id}` | {tp} | {fp} | {fn} | {precision:.3f} | {recall:.3f} | "
            "{f1:.3f} | {mean_iou:.3f} | {note} |".format(
                case_type=row["case_type"],
                image_id=row["image_id"],
                tp=row["tp"],
                fp=row["fp"],
                fn=row["fn"],
                precision=float(row["precision"]),
                recall=float(row["recall"]),
                f1=float(row["f1"]),
                mean_iou=float(row["mean_iou"]),
                note=row["note"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_grid(cells: list[np.ndarray], columns: int) -> np.ndarray:
    rows = []
    for start in range(0, len(cells), columns):
        row_cells = cells[start : start + columns]
        max_h = max(cell.shape[0] for cell in row_cells)
        row_cells = [_pad_to_height(cell, max_h) for cell in row_cells]
        rows.append(cv2.hconcat(row_cells))
    max_w = max(row.shape[1] for row in rows)
    rows = [_pad_to_width(row, max_w) for row in rows]
    return cv2.vconcat(rows)


def _resize_and_title(image: np.ndarray, title: str, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = width / float(w)
    resized = cv2.resize(image, (width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    bar = np.full((38, width, 3), 255, dtype=np.uint8)
    cv2.putText(bar, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.vconcat([bar, resized])


def _pad_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    pad = np.full((height - image.shape[0], image.shape[1], 3), 255, dtype=np.uint8)
    return cv2.vconcat([image, pad])


def _pad_to_width(image: np.ndarray, width: int) -> np.ndarray:
    if image.shape[1] == width:
        return image
    pad = np.full((image.shape[0], width - image.shape[1], 3), 255, dtype=np.uint8)
    return cv2.hconcat([image, pad])


if __name__ == "__main__":
    main()
