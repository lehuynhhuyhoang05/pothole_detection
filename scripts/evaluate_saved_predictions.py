from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import evaluate_dataset
from src.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved prediction JSON with optional score filtering.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground_truths", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--score_thresholds", nargs="+", type=float, default=[-999.0])
    parser.add_argument("--iou_thresholds", nargs="+", type=float, default=[0.5, 0.3])
    args = parser.parse_args()

    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    ground_truths = json.loads(Path(args.ground_truths).read_text(encoding="utf-8"))
    output_dir = ensure_dir(args.output_dir)
    summary_rows = []

    for score_threshold in args.score_thresholds:
        filtered = _filter_predictions(predictions, score_threshold)
        for iou_threshold in args.iou_thresholds:
            table = evaluate_dataset(filtered, ground_truths, iou_threshold)
            mean_row = table[table["image_id"] == "MEAN"].iloc[0].to_dict()
            mean_row["score_threshold"] = score_threshold
            mean_row["iou_threshold"] = iou_threshold
            summary_rows.append(mean_row)
            suffix = f"score_{_safe(score_threshold)}_iou_{_safe(iou_threshold)}"
            table.to_csv(output_dir / f"{suffix}.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved filtered evaluation to {output_dir}")


def _filter_predictions(predictions: dict[str, list[dict]], score_threshold: float) -> dict[str, list[dict]]:
    filtered = {}
    for image_id, boxes in predictions.items():
        filtered[image_id] = [
            item
            for item in boxes
            if float(item.get("score", 0.0)) >= score_threshold
        ]
    return filtered


def _safe(value: float) -> str:
    return str(value).replace("-", "m").replace(".", "_")


if __name__ == "__main__":
    main()
