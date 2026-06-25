from __future__ import annotations

"""Streamlit UI để test ảnh ngoài dataset.

Chạy:
    streamlit run ui_app.py
"""

from pathlib import Path

import cv2
import json
import streamlit as st

from src.evaluation import compute_precision_recall_f1, match_predictions
from src.ui_runtime import (
    PROFILE_LABELS,
    boxes_to_dataframe,
    decode_uploaded_image,
    prepare_ui_config,
    run_ui_prediction,
    save_ui_outputs,
)
from src.utils import load_annotation, load_image, scale_annotation
from src.visualization import draw_gt_pred_overlay


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "pothole_classifier.pkl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "ui_predictions"
DEMO_CASES = [
    {
        "label": "01 - Case tốt, nên mở đầu demo: potholes249",
        "image": ROOT / "data" / "splits" / "test" / "images" / "potholes249.png",
        "annotation": ROOT / "data" / "splits" / "test" / "annotations" / "potholes249.json",
        "note": "Ổ gà rõ, prediction thường khớp tốt với ground truth.",
    },
    {
        "label": "02 - Case khá, có 1 false positive: potholes408",
        "image": ROOT / "data" / "splits" / "test" / "images" / "potholes408.png",
        "annotation": ROOT / "data" / "splits" / "test" / "annotations" / "potholes408.json",
        "note": "Dùng để nói về precision: bắt đúng nhưng có thêm box sai.",
    },
    {
        "label": "03 - Case nhiều ổ gà, bắt được một phần: potholes468",
        "image": ROOT / "data" / "splits" / "test" / "images" / "potholes468.png",
        "annotation": ROOT / "data" / "splits" / "test" / "annotations" / "potholes468.json",
        "note": "Dùng để nói về recall và giới hạn với nhiều ổ gà nhỏ.",
    },
    {
        "label": "04 - Case recall thấp: potholes520",
        "image": ROOT / "data" / "splits" / "test" / "images" / "potholes520.png",
        "annotation": ROOT / "data" / "splits" / "test" / "annotations" / "potholes520.json",
        "note": "Dùng nếu cần chứng minh failure analysis.",
    },
    {
        "label": "05 - Case false positive: potholes662",
        "image": ROOT / "data" / "splits" / "test" / "images" / "potholes662.png",
        "annotation": ROOT / "data" / "splits" / "test" / "annotations" / "potholes662.json",
        "note": "Dùng để giải thích vì sao classical CV nhầm texture/bóng/vệt sáng.",
    },
    {
        "label": "06 - Case khó nhiều nhiễu: potholes457",
        "image": ROOT / "data" / "sample" / "images" / "potholes457.png",
        "annotation": ROOT / "data" / "sample" / "annotations" / "potholes457.json",
        "note": "Dùng sau cùng để trình bày giới hạn, không dùng mở đầu demo.",
    },
]


def main() -> None:
    st.set_page_config(page_title="Pothole Detection UI", layout="wide")
    st.title("Pothole Detection - UI test ảnh ngoài dataset")
    st.caption(
        "UI dùng model SVM final và pipeline classical CV. Với ảnh ngoài dataset không có ground truth, "
        "UI chỉ hiển thị prediction và score, không tính được Precision/Recall thật."
    )
    _show_reference_metrics()

    image, image_name, annotation_path, source_type, source_note = _image_input_section()
    if image is None:
        st.info("Hãy upload ảnh hoặc chọn ảnh demo ở sidebar.")
        return

    config, model_path, save_outputs, output_dir = _sidebar_config()
    if not model_path.exists():
        st.error(f"Không tìm thấy model: {model_path}")
        return

    with st.spinner("Đang chạy pipeline phát hiện ổ gà..."):
        result = run_ui_prediction(image, config, model_path)
        boxes_df = boxes_to_dataframe(result["final_boxes"])
        annotation = _load_scaled_annotation(annotation_path, config)

    if source_note:
        st.info(source_note)
    if source_type == "upload":
        st.warning(
            "Ảnh upload ngoài dataset chỉ nên dùng để thử robustness. Khi bảo vệ, nên demo trước bằng ảnh có ground truth "
            "trong mục demo để tránh trường hợp ảnh lệch phân phối làm detector classical CV thất bại."
        )

    if annotation:
        col_left, col_mid, col_right = st.columns(3)
    else:
        col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Ảnh đầu vào")
        st.image(_bgr_to_rgb(result["image"]), channels="RGB", use_container_width=True)
    if annotation:
        with col_mid:
            st.subheader("GT xanh / Pred đỏ")
            overlay = draw_gt_pred_overlay(result["image"], annotation.get("boxes", []), result["final_boxes"])
            st.image(_bgr_to_rgb(overlay), channels="RGB", use_container_width=True)
    with col_right:
        st.subheader("Prediction")
        st.image(_bgr_to_rgb(result["output_image"]), channels="RGB", use_container_width=True)

    st.subheader("Kết quả box")
    if annotation:
        _show_single_image_metrics(result["final_boxes"], annotation.get("boxes", []))
    else:
        st.metric("Số box final", len(result["final_boxes"]))
    if boxes_df.empty:
        st.warning("Không phát hiện box nào. Thử giảm final score threshold, giảm MSER threshold hoặc tăng max proposals.")
    else:
        st.dataframe(boxes_df, use_container_width=True)

    if save_outputs:
        saved = save_ui_outputs(result, image, image_name, output_dir)
        st.success(f"Đã lưu output vào: {saved['run_dir']}")

    with st.expander("Ảnh trung gian của pipeline", expanded=False):
        _show_intermediate_steps(result)

    with st.expander("Gợi ý chỉnh tham số", expanded=False):
        st.markdown(
            """
            - Muốn **bắt nhiều ổ gà hơn**: dùng profile `recall`, giảm `final_score_threshold`, giảm `mser_threshold`, tăng `texture_max_proposals`.
            - Muốn **ít box sai hơn**: tăng `final_score_threshold`, tăng `classifier_threshold`, giảm `mser_max_detections`.
            - Nếu ảnh quá nhiều texture mặt đường: tăng `texture_min_score`.
            - Nếu ảnh có biên yếu: thử giảm `canny_threshold1/2`, nhưng false positive có thể tăng.
            - Với ảnh ngoài dataset, chỉ đánh giá được bằng mắt nếu không có ground truth.
            """
        )


def _image_input_section() -> tuple[object | None, str, Path | None, str, str]:
    st.sidebar.header("1. Ảnh test")
    source = st.sidebar.radio(
        "Nguồn ảnh",
        ["Ảnh demo có ground truth", "Upload ảnh ngoài data"],
        index=0,
        help="Khi trình bày trước lớp, nên dùng demo có ground truth trước rồi mới thử ảnh ngoài.",
    )

    if source == "Upload ảnh ngoài data":
        uploaded = st.sidebar.file_uploader("Chọn ảnh PNG/JPG/JPEG/WebP", type=["png", "jpg", "jpeg", "webp"])
        if uploaded is None:
            return None, "", None, "upload", ""
        note = (
            "Ảnh ngoài dataset không có ground truth, nên UI không thể tính TP/FP/FN thật. "
            "Kết quả chỉ dùng để quan sát khả năng tổng quát."
        )
        return decode_uploaded_image(uploaded.getvalue()), uploaded.name, None, "upload", note

    available = [case for case in DEMO_CASES if case["image"].exists()]
    if not available:
        return None, "", None, "demo", ""
    selected = st.sidebar.selectbox("Chọn ảnh demo", available, format_func=lambda case: case["label"])
    st.sidebar.caption(selected["note"])
    return load_image(selected["image"]), selected["image"].name, selected["annotation"], "demo", selected["note"]


def _sidebar_config() -> tuple[dict, Path, bool, Path]:
    st.sidebar.header("2. Model và profile")
    model_path = Path(st.sidebar.text_input("Model path", str(DEFAULT_MODEL)))
    profile = st.sidebar.selectbox(
        "Profile",
        ["recall", "external_recall", "balanced", "precision", "config"],
        format_func=lambda key: PROFILE_LABELS[key],
        index=0,
    )
    if profile == "external_recall":
        st.sidebar.warning(
            "Profile này dành cho ảnh ngoài dataset: tăng recall trực quan nhưng dễ tăng false positive. "
            "Không dùng profile này làm metric final trong báo cáo."
        )

    st.sidebar.header("3. Tuning nhanh")
    use_advanced = st.sidebar.checkbox("Bật chỉnh tham số nâng cao", value=True)
    overrides = {}
    if use_advanced:
        use_score_filter = st.sidebar.checkbox("Bật final score filter", value=profile == "recall")
        if use_score_filter:
            overrides["final_score_threshold"] = st.sidebar.slider(
                "Final score threshold",
                min_value=-1.0,
                max_value=2.0,
                value=0.5 if profile == "recall" else 0.0,
                step=0.05,
                help="Tăng để giảm FP, giảm để tăng recall.",
            )
        else:
            overrides["final_score_threshold"] = "off"
        overrides["classifier_threshold"] = st.sidebar.slider(
            "Classifier decision threshold",
            min_value=-1.0,
            max_value=2.0,
            value=_profile_default(profile, recall=0.0, external=-0.4, default=0.5),
            step=0.05,
        )
        overrides["mser_threshold"] = st.sidebar.slider(
            "MSER SVM threshold",
            -1.0,
            2.0,
            _profile_default(profile, recall=0.35, external=-0.2, default=0.75),
            0.05,
        )
        overrides["mser_max_detections"] = st.sidebar.slider(
            "MSER max detections",
            0,
            20,
            _profile_default(profile, recall=5, external=15, default=2),
            1,
        )
        overrides["texture_min_score"] = st.sidebar.slider(
            "Texture min score",
            0.0,
            1.0,
            _profile_default(profile, recall=0.45, external=0.30, default=0.55),
            0.01,
        )
        overrides["texture_max_proposals"] = st.sidebar.slider(
            "Texture max proposals",
            0,
            40,
            _profile_default(profile, recall=12, external=35, default=8),
            1,
        )

        with st.sidebar.expander("Final geometry filter"):
            overrides["final_geometry_filter"] = st.checkbox(
                "Lọc box quá nhỏ/dị dạng",
                value=True,
                help="Tăng precision bằng cách bỏ các mảnh texture nhỏ. Có thể giảm recall với ổ gà nhỏ.",
            )
            overrides["final_min_area"] = st.slider(
                "Final min area",
                0,
                8000,
                _profile_default(profile, recall=1000, external=500, default=1000),
                100,
            )
            overrides["final_max_aspect_ratio"] = st.slider(
                "Final max aspect ratio",
                1.0,
                12.0,
                _profile_default(profile, recall=6.0, external=8.0, default=6.0),
                0.5,
            )

        with st.sidebar.expander("Road ROI / Wet suppression"):
            overrides["road_roi_enabled"] = st.checkbox(
                "Bật road surface ROI",
                value=False,
                help="Giới hạn vùng tìm kiếm vào mặt đường theo hình thang phối cảnh.",
            )
            overrides["road_roi_y_start"] = st.slider("ROI y start ratio", 0.0, 0.6, 0.22, 0.01)
            overrides["road_roi_top_width"] = st.slider("ROI top width ratio", 0.2, 1.0, 0.55, 0.05)
            overrides["wet_shadow_enabled"] = st.checkbox(
                "Bật wet/shadow suppression",
                value=profile != "external_recall",
                help="Lọc candidate có tỷ lệ phủ vùng trơn/tối/nghi vũng nước quá lớn.",
            )
            overrides["wet_shadow_max_coverage"] = st.slider("Max wet/shadow coverage", 0.0, 1.0, 0.55, 0.05)
            overrides["wet_shadow_smooth_std"] = st.slider("Smooth std threshold", 5.0, 40.0, 18.0, 1.0)

        with st.sidebar.expander("Box refinement"):
            overrides["refine_boxes"] = st.checkbox(
                "Bật refine box nhỏ",
                value=False,
                help="Mở rộng/tinh chỉnh box MSER quá nhỏ bằng vùng tối lân cận. Hữu ích cho partial detection.",
            )
            overrides["refine_min_width"] = st.slider("Refine min width", 16, 160, 56, 4)
            overrides["refine_min_height"] = st.slider("Refine min height", 16, 120, 40, 4)
            overrides["refine_expand_x"] = st.slider("Refine expand X", 1.0, 4.0, 2.2, 0.1)
            overrides["refine_expand_y"] = st.slider("Refine expand Y", 1.0, 4.0, 2.0, 0.1)

        with st.sidebar.expander("Canny / Threshold branch"):
            overrides["canny_threshold1"] = st.slider("Canny threshold 1", 0, 255, 100, 5)
            overrides["canny_threshold2"] = st.slider("Canny threshold 2", 0, 255, 200, 5)
            overrides["adaptive_block_size"] = st.slider("Adaptive block size", 3, 51, 11, 2)
            overrides["adaptive_c"] = st.slider("Adaptive C", -10, 20, 2, 1)

    config = prepare_ui_config(ROOT / "config.yaml", profile, overrides)

    st.sidebar.header("4. Lưu output")
    save_outputs = st.sidebar.checkbox("Lưu prediction/intermediate", value=True)
    output_dir = Path(st.sidebar.text_input("Output dir", str(DEFAULT_OUTPUT_DIR)))
    return config, model_path, save_outputs, output_dir


def _show_intermediate_steps(result: dict) -> None:
    steps = result.get("steps", {})
    if not steps:
        st.write("Không có ảnh trung gian.")
        return
    step_names = list(steps.keys())
    selected = st.multiselect(
        "Chọn bước muốn xem",
        step_names,
        default=[name for name in step_names if name in {"05_canny", "09_threshold_mask", "13_final_predictions"}],
    )
    cols = st.columns(3)
    for index, name in enumerate(selected):
        with cols[index % 3]:
            st.caption(name)
            st.image(_bgr_to_rgb(steps[name]), channels="RGB", use_container_width=True)


def _load_scaled_annotation(annotation_path: Path | None, config: dict) -> dict | None:
    if annotation_path is None or not annotation_path.exists():
        return None
    target_size = tuple(config["image"]["target_size"])
    return scale_annotation(load_annotation(annotation_path), target_size)


def _show_single_image_metrics(pred_boxes: list[dict], gt_boxes: list[dict]) -> None:
    matched = match_predictions(pred_boxes, gt_boxes, iou_threshold=0.5)
    metrics = compute_precision_recall_f1(matched["tp"], matched["fp"], matched["fn"])
    cols = st.columns(7)
    cols[0].metric("GT boxes", len(gt_boxes))
    cols[1].metric("Pred boxes", len(pred_boxes))
    cols[2].metric("TP", matched["tp"])
    cols[3].metric("FP", matched["fp"])
    cols[4].metric("FN", matched["fn"])
    cols[5].metric("F1@0.5", f"{metrics['f1']:.3f}")
    cols[6].metric("mean IoU", f"{matched['mean_iou']:.3f}")


def _bgr_to_rgb(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _profile_default(profile: str, recall, external, default):
    if profile == "recall":
        return recall
    if profile == "external_recall":
        return external
    return default


def _show_reference_metrics() -> None:
    manifest_path = ROOT / "outputs" / "main_prediction" / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metric = manifest.get("iou_0_5_mean", {})
    cols = st.columns(4)
    cols[0].metric("Final Precision@0.5", f"{metric.get('precision', 0.0):.3f}")
    cols[1].metric("Final Recall@0.5", f"{metric.get('recall', 0.0):.3f}")
    cols[2].metric("Final F1@0.5", f"{metric.get('f1', 0.0):.3f}")
    cols[3].metric("mean IoU@0.5", f"{metric.get('mean_iou', 0.0):.3f}")


if __name__ == "__main__":
    main()
