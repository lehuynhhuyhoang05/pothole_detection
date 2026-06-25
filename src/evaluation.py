from __future__ import annotations

"""Tính metric object detection cho bounding boxes."""

from typing import Any

import pandas as pd

from src.utils import box_from_record


def compute_iou(box_a: Any, box_b: Any) -> float:
    """Tính Intersection over Union giữa hai bounding box."""
    ax1, ay1, ax2, ay2 = box_from_record(box_a)
    bx1, by1, bx2, by2 = box_from_record(box_b)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return 0.0 if union <= 0 else float(inter_area / union)


def match_predictions(pred_boxes: list[Any], gt_boxes: list[Any], iou_threshold: float = 0.5) -> dict[str, Any]:
    """Ghép prediction với ground truth theo IoU giảm dần.

    Mỗi prediction và mỗi ground-truth chỉ được match một lần. Cách này tránh
    trường hợp nhiều prediction cùng ăn điểm trên một ổ gà.
    """
    candidates = []
    for pred_index, pred in enumerate(pred_boxes):
        for gt_index, gt in enumerate(gt_boxes):
            iou = compute_iou(pred, gt)
            if iou >= iou_threshold:
                candidates.append((iou, pred_index, gt_index))
    candidates.sort(reverse=True)

    matched_preds = set()
    matched_gts = set()
    matched_ious = []
    for iou, pred_index, gt_index in candidates:
        if pred_index in matched_preds or gt_index in matched_gts:
            continue
        matched_preds.add(pred_index)
        matched_gts.add(gt_index)
        matched_ious.append(iou)

    tp = len(matched_ious)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "matched_ious": matched_ious,
        "mean_iou": sum(matched_ious) / tp if tp else 0.0,
    }


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Tính Precision/Recall/F1 từ tổng TP, FP, FN."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_dataset(
    predictions: dict[str, list[Any]],
    ground_truths: dict[str, list[Any]],
    iou_threshold: float = 0.5,
) -> pd.DataFrame:
    """Đánh giá toàn bộ dataset và thêm dòng MEAN/tổng ở cuối CSV."""
    rows = []
    total_tp = total_fp = total_fn = 0
    image_ious = []
    for image_id in sorted(set(predictions) | set(ground_truths)):
        pred_boxes = predictions.get(image_id, [])
        gt_boxes = ground_truths.get(image_id, [])
        matched = match_predictions(pred_boxes, gt_boxes, iou_threshold)
        metrics = compute_precision_recall_f1(matched["tp"], matched["fp"], matched["fn"])
        rows.append(
            {
                "image_id": image_id,
                "tp": matched["tp"],
                "fp": matched["fp"],
                "fn": matched["fn"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "mean_iou": matched["mean_iou"],
            }
        )
        total_tp += matched["tp"]
        total_fp += matched["fp"]
        total_fn += matched["fn"]
        image_ious.append(matched["mean_iou"])

    summary = compute_precision_recall_f1(total_tp, total_fp, total_fn)
    rows.append(
        {
            "image_id": "MEAN",
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": summary["precision"],
            "recall": summary["recall"],
            "f1": summary["f1"],
            "mean_iou": sum(image_ious) / len(image_ious) if image_ious else 0.0,
        }
    )
    return pd.DataFrame(rows)
