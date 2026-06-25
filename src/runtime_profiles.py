from __future__ import annotations

"""Runtime profile dùng chung cho CLI và UI.

Profile không sửa `config.yaml` trên đĩa. Chúng chỉ chỉnh config trong bộ nhớ để
dễ so sánh precision/balanced/recall khi chạy demo hoặc upload ảnh ngoài dataset.
"""

from typing import Any


def apply_runtime_profile(config: dict[str, Any], profile: str) -> None:
    """Áp dụng preset detector đã tune trong quá trình làm đồ án."""
    if profile == "config":
        return

    cls_cfg = config.setdefault("classifier", {})
    mser_cfg = config.setdefault("mser_candidate", {})
    pipeline_cfg = config.setdefault("pipeline", {})

    cls_cfg["decision_threshold"] = 0.5
    mser_cfg["decision_threshold"] = 0.75
    pipeline_cfg["final_candidate_source"] = "hybrid_mser"
    pipeline_cfg.pop("final_score_threshold", None)

    if profile == "precision":
        mser_cfg["max_detections"] = 1
    elif profile == "balanced":
        mser_cfg["max_detections"] = 2
    elif profile == "recall":
        cls_cfg["decision_threshold"] = 0.0
        mser_cfg["decision_threshold"] = 0.35
        mser_cfg["max_detections"] = 5
        texture_cfg = config.setdefault("texture_candidate", {})
        texture_cfg["min_score"] = 0.45
        texture_cfg["max_proposals"] = 12
        pipeline_cfg["final_score_threshold"] = 0.5
    elif profile == "external_recall":
        cls_cfg["decision_threshold"] = -0.4
        mser_cfg["decision_threshold"] = -0.2
        mser_cfg["max_detections"] = 15
        mser_cfg["nms_iou_threshold"] = 0.25
        texture_cfg = config.setdefault("texture_candidate", {})
        texture_cfg["min_score"] = 0.30
        texture_cfg["max_proposals"] = 35
        texture_cfg["nms_iou_threshold"] = 0.25
        final_filter_cfg = config.setdefault("final_box_filter", {})
        final_filter_cfg["enabled"] = True
        final_filter_cfg["min_area"] = 500
        final_filter_cfg["max_aspect_ratio"] = 8.0
        suppress_cfg = config.setdefault("wet_shadow_suppression", {})
        suppress_cfg["enabled"] = False
        pipeline_cfg.pop("final_score_threshold", None)
    else:
        raise ValueError(f"Unsupported profile: {profile}")
