from __future__ import annotations

"""Tạo dữ liệu train cho classifier từ annotation và candidate box.

Classifier không học trực tiếp từ toàn ảnh, mà học từ các patch:
- positive: crop theo ground-truth box hoặc proposal chồng khớp GT.
- negative: crop ngẫu nhiên hoặc hard negative từ các candidate nhìn giống ổ gà.
"""

import random
from pathlib import Path
from typing import Any

import numpy as np

from src.detector import mser_region_proposals, texture_window_proposals
from src.evaluation import compute_iou
from src.pipeline import run_candidate_generation
from src.utils import box_from_record, clip_box, iter_dataset, load_annotation, load_image, scale_annotation


def extract_positive_patches(image: np.ndarray, gt_boxes: list[Any]) -> list[np.ndarray]:
    """Crop các vùng ground truth làm mẫu dương cho classifier.

    Positive lấy trực tiếp từ annotation, nên chất lượng annotation quyết định
    rất nhiều đến classifier. Nếu box GT quá rộng/hẹp không nhất quán, patch
    positive cũng sẽ nhiễu.
    """
    patches = []
    height, width = image.shape[:2]
    for item in gt_boxes:
        box = clip_box(box_from_record(item), width, height)
        if box is None:
            continue
        x_min, y_min, x_max, y_max = box
        patches.append(image[y_min:y_max, x_min:x_max].copy())
    return patches


def extract_negative_patches(
    image: np.ndarray,
    gt_boxes: list[Any],
    candidate_boxes: list[Any],
    n_random: int = 5,
    random_state: int = 42,
    max_hard_negatives: int | None = None,
) -> list[np.ndarray]:
    """Tạo mẫu âm, ưu tiên hard negative trước rồi mới lấy random negative.

    Hard negative là candidate có vẻ giống ổ gà nhưng IoU thấp với mọi GT. Đây là
    loại mẫu quan trọng nhất để SVM học cách bỏ qua vết vá đường, bóng tối, vệt dầu.
    """
    rng = random.Random(random_state)
    height, width = image.shape[:2]
    negatives = []

    # Hard negatives: các candidate do pipeline sinh ra nhưng không trùng ổ gà thật.
    for candidate in candidate_boxes:
        box = clip_box(box_from_record(candidate), width, height)
        if box is None:
            continue
        if all(compute_iou(box, gt) < 0.1 for gt in gt_boxes):
            x_min, y_min, x_max, y_max = box
            negatives.append(image[y_min:y_max, x_min:x_max].copy())
            if max_hard_negatives is not None and len(negatives) >= max_hard_negatives:
                break

    # Random negatives có kích thước gần với GT để classifier không học mẹo "box nhỏ/lớn".
    gt_sizes = [
        (max(16, box_from_record(gt)[2] - box_from_record(gt)[0]), max(16, box_from_record(gt)[3] - box_from_record(gt)[1]))
        for gt in gt_boxes
    ] or [(64, 64)]
    attempts = 0
    while len(negatives) < n_random + len(candidate_boxes) and attempts < n_random * 30:
        attempts += 1
        patch_w, patch_h = rng.choice(gt_sizes)
        if patch_w >= width or patch_h >= height:
            continue
        x_min = rng.randint(0, width - patch_w)
        y_min = rng.randint(0, height - patch_h)
        box = (x_min, y_min, x_min + patch_w, y_min + patch_h)
        if all(compute_iou(box, gt) < 0.1 for gt in gt_boxes):
            negatives.append(image[y_min : y_min + patch_h, x_min : x_min + patch_w].copy())
        if len(negatives) >= n_random:
            break
    return negatives


def extract_proposal_training_patches(
    image: np.ndarray,
    gt_boxes: list[Any],
    candidate_boxes: list[Any],
    positive_iou: float = 0.5,
    negative_iou: float = 0.1,
    max_negatives: int = 20,
) -> tuple[list[np.ndarray], list[int]]:
    """Gán nhãn proposal bằng IoU để tăng dữ liệu train gần với lúc predict.

    Candidate có IoU cao với GT được xem là positive, IoU thấp là negative. Các
    vùng lưng chừng bị bỏ qua để tránh dạy model bằng nhãn quá nhiễu.
    """
    height, width = image.shape[:2]
    positives: list[np.ndarray] = []
    negatives: list[np.ndarray] = []

    for candidate in candidate_boxes:
        box = clip_box(box_from_record(candidate), width, height)
        if box is None:
            continue
        best_iou = max([compute_iou(box, gt) for gt in gt_boxes] or [0.0])
        x_min, y_min, x_max, y_max = box
        patch = image[y_min:y_max, x_min:x_max].copy()
        if patch.size == 0:
            continue
        if best_iou >= positive_iou:
            positives.append(patch)
        elif best_iou < negative_iou and len(negatives) < max_negatives:
            negatives.append(patch)

    patches = positives + negatives
    labels = [1] * len(positives) + [0] * len(negatives)
    return patches, labels


def build_training_dataset(
    image_dir: str | Path,
    annotation_dir: str | Path,
    config: dict[str, Any],
) -> tuple[list[np.ndarray], list[int]]:
    """Duyệt toàn bộ split train và gom patch/label cho classifier.

    Hàm này cố tình dùng cùng candidate generation với pipeline predict để tập
    train phản ánh đúng các lỗi thật mà detector sẽ gặp khi chạy trên test.
    """
    patches: list[np.ndarray] = []
    labels: list[int] = []
    target_size = tuple(config["image"]["target_size"])

    for image_path, ann_path in iter_dataset(image_dir, annotation_dir):
        image = load_image(image_path)
        candidate_result = run_candidate_generation(image, config)
        processed = candidate_result["processed"]
        annotation = scale_annotation(load_annotation(ann_path), target_size)
        gt_boxes = annotation.get("boxes", [])

        # Positive cơ bản: crop trực tiếp từ GT sau khi ảnh đã tiền xử lý.
        # Dùng `processed` thay vì ảnh gốc để feature lúc train giống lúc predict.
        positives = extract_positive_patches(processed, gt_boxes)
        candidate_boxes = list(candidate_result["boxes"])
        cls_cfg = config["classifier"]

        if cls_cfg.get("include_mser_hard_negatives", True):
            # MSER proposal được đưa vào tập train để SVM học cả lỗi từ nhánh bổ sung.
            mser_cfg = config.get("mser_candidate", {})
            candidate_boxes.extend(
                mser_region_proposals(
                    processed,
                    delta=mser_cfg.get("delta", 3),
                    min_area=mser_cfg.get("min_area", 300),
                    max_area=mser_cfg.get("max_area", 50000),
                    min_aspect_ratio=mser_cfg.get("min_aspect_ratio", 0.25),
                    max_aspect_ratio=mser_cfg.get("max_aspect_ratio", 6.0),
                    nms_iou_threshold=mser_cfg.get("nms_iou_threshold", 0.3),
                    max_detections=mser_cfg.get("training_max_proposals", 80),
                )
            )
        if cls_cfg.get("include_texture_hard_negatives", True) and config.get("texture_candidate", {}).get("enabled", False):
            # Texture windows thường bắt nhầm vân mặt đường, nên cũng cần hard negatives.
            texture_cfg = config.get("texture_candidate", {})
            candidate_boxes.extend(
                texture_window_proposals(
                    processed,
                    window_sizes=[tuple(item) for item in texture_cfg.get("window_sizes", [(64, 48), (96, 64)])],
                    stride=texture_cfg.get("stride", 48),
                    y_start_ratio=texture_cfg.get("y_start_ratio", 0.15),
                    min_score=texture_cfg.get("training_min_score", texture_cfg.get("min_score", 0.45)),
                    nms_iou_threshold=texture_cfg.get("nms_iou_threshold", 0.3),
                    max_detections=texture_cfg.get("training_max_proposals", 8),
                )
            )

        negatives = extract_negative_patches(
            processed,
            gt_boxes,
            candidate_boxes,
            n_random=cls_cfg["negative_random_per_image"],
            random_state=cls_cfg["random_state"],
            max_hard_negatives=cls_cfg.get("max_hard_negatives_per_image", 8),
        )
        proposal_patches: list[np.ndarray] = []
        proposal_labels: list[int] = []
        if cls_cfg.get("include_proposal_positives", True):
            # Proposal positives/negatives làm tập train giống tình huống thật:
            # lúc predict, SVM không nhận GT crop hoàn hảo mà nhận candidate box
            # có thể lệch, rộng hoặc hẹp hơn GT.
            proposal_patches, proposal_labels = extract_proposal_training_patches(
                processed,
                gt_boxes,
                candidate_boxes,
                positive_iou=cls_cfg.get("proposal_positive_iou", 0.5),
                negative_iou=cls_cfg.get("hard_negative_iou", 0.1),
                max_negatives=cls_cfg.get("max_hard_negatives_per_image", 8),
            )
        patches.extend(positives)
        labels.extend([1] * len(positives))
        patches.extend(proposal_patches)
        labels.extend(proposal_labels)
        patches.extend(negatives)
        labels.extend([0] * len(negatives))
    return patches, labels
