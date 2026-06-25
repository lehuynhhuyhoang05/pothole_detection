from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog, local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.edge_detection import apply_canny, close_edges
from src.pipeline import run_candidate_generation, run_full_pipeline
from src.preprocessing import apply_clahe, denoise, resize_image, to_gray
from src.segmentation import compute_darkness_map
from src.utils import ensure_dir, load_annotation, load_config, load_image, save_image, scale_annotation
from src.visualization import draw_boxes, draw_gt_pred_overlay


REPORT_CASES = [
    {
        "name": "good_metric",
        "title": "Good metric case",
        "image": Path("data/splits/test/images/potholes249.png"),
        "annotation": Path("data/splits/test/annotations/potholes249.json"),
        "note": "test IoU=0.5: TP=1, FP=0, FN=0, F1=1.000, mean IoU=0.923",
    },
    {
        "name": "hard_noisy",
        "title": "Hard noisy case",
        "image": Path("data/sample/images/potholes457.png"),
        "annotation": Path("data/sample/annotations/potholes457.json"),
        "note": "many small potholes, wet/dark texture, strong background noise; useful for failure analysis",
    },
]


def main() -> None:
    config = load_config("config.yaml")
    output_dir = ensure_dir("report/figures")
    cases = [case for case in REPORT_CASES if case["image"].exists() and case["annotation"].exists()]
    if not cases:
        image_path = next(Path("data/sample/images").glob("*.png"))
        cases = [
            {
                "name": "fallback",
                "title": "Fallback sample",
                "image": image_path,
                "annotation": Path("data/sample/annotations") / f"{image_path.stem}.json",
                "note": "fallback sample because configured report cases were not found",
            }
        ]

    for case in cases:
        image = load_image(case["image"])
        annotation = scale_annotation(load_annotation(case["annotation"]), tuple(config["image"]["target_size"]))
        _make_preprocessing_grid(image, config, output_dir, case["name"], case["title"])
        _make_candidate_grid(image, annotation, config, output_dir, case["name"], case["title"])
        _make_feature_grid(image, annotation, config, output_dir, case["name"], case["title"])

    _write_case_notes(output_dir, cases)
    print(f"Saved report figures to {output_dir}")


def _make_preprocessing_grid(
    image: np.ndarray,
    config: dict[str, Any],
    output_dir: Path,
    case_name: str,
    case_title: str,
) -> None:
    target_size = tuple(config["image"]["target_size"])
    prep_cfg = config["preprocessing"]
    resized = resize_image(image, target_size)
    clahe = apply_clahe(resized, prep_cfg["clahe_clip_limit"], tuple(prep_cfg["clahe_tile_grid_size"]))
    blurred = denoise(clahe, prep_cfg["denoise_method"], prep_cfg["blur_kernel_size"])
    gray = to_gray(blurred)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h_channel, s_channel, v_channel = cv2.split(hsv)
    darkness = compute_darkness_map(blurred)

    grid = _make_tiled_grid(
        [
            resized,
            clahe,
            blurred,
            gray,
            _colorize(h_channel),
            _colorize(s_channel),
            _colorize(v_channel),
            _colorize(darkness),
        ],
        [
            f"{case_title}: RGB resized",
            "CLAHE",
            "Gaussian blur",
            "Grayscale",
            "HSV Hue",
            "HSV Saturation",
            "HSV Value",
            "Darkness map",
        ],
        columns=4,
        cell_width=320,
    )
    save_image(output_dir / f"{case_name}_ch2_preprocessing_colorspace_grid.png", grid)


def _make_candidate_grid(
    image: np.ndarray,
    annotation: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    case_name: str,
    case_title: str,
) -> None:
    result = run_candidate_generation(image, config)
    final = run_full_pipeline(image, _recall_profile(config), use_classifier=True)
    resized = result["image"]
    gt_preview = draw_boxes(resized, annotation.get("boxes", []), color=(0, 255, 0), label="gt")
    final_overlay = draw_gt_pred_overlay(resized, annotation.get("boxes", []), final["final_boxes"])
    edge_cfg = config["edge"]
    gray = result["steps"]["04_gray"]
    canny = apply_canny(gray, edge_cfg["canny_threshold1"], edge_cfg["canny_threshold2"])
    edge_morph = close_edges(canny, edge_cfg["morphology_kernel_size"])

    grid = _make_tiled_grid(
        [
            gt_preview,
            canny,
            edge_morph,
            result["steps"]["07_edge_candidates"],
            _colorize(result["steps"]["08_darkness_map"]),
            result["steps"]["09_threshold_mask"],
            result["steps"]["11_threshold_candidates"],
            final_overlay,
        ],
        [
            f"{case_title}: Input + GT boxes",
            "Canny edge",
            "Morphology close",
            "Edge candidates",
            "Darkness map",
            "Adaptive threshold",
            "Threshold candidates",
            "Final GT/pred overlay",
        ],
        columns=4,
        cell_width=320,
    )
    save_image(output_dir / f"{case_name}_ch3_ch4_candidate_pipeline_grid.png", grid)


def _make_feature_grid(
    image: np.ndarray,
    annotation: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    case_name: str,
    case_title: str,
) -> None:
    target_size = tuple(config["image"]["target_size"])
    prep_cfg = config["preprocessing"]
    resized = resize_image(image, target_size)
    clahe = apply_clahe(resized, prep_cfg["clahe_clip_limit"], tuple(prep_cfg["clahe_tile_grid_size"]))
    blurred = denoise(clahe, prep_cfg["denoise_method"], prep_cfg["blur_kernel_size"])
    box = _largest_box(annotation.get("boxes", []))
    x1, y1, x2, y2 = box
    pad = 12
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(blurred.shape[1], x2 + pad)
    y2 = min(blurred.shape[0], y2 + pad)
    patch = blurred[y1:y2, x1:x2]
    patch = cv2.resize(patch, tuple(config["classifier"]["patch_size"]), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    canny = cv2.Canny(gray, 80, 180)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.normalize(cv2.magnitude(sobel_x, sobel_y), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, hog_vis = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )
    hog_vis = cv2.normalize(hog_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_vis = cv2.normalize(lbp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hsv_hist = _hsv_histogram_image(patch)

    grid = _make_tiled_grid(
        [
            patch,
            canny,
            _colorize(sobel_mag),
            _colorize(hog_vis),
            _colorize(lbp_vis),
            hsv_hist,
        ],
        [
            f"{case_title}: Candidate patch",
            "Canny edges",
            "Sobel magnitude",
            "HOG visualization",
            "LBP map",
            "HSV histogram",
        ],
        columns=3,
        cell_width=300,
    )
    save_image(output_dir / f"{case_name}_ch3_feature_extraction_grid.png", grid)


def _write_case_notes(output_dir: Path, cases: list[dict[str, Any]]) -> None:
    lines = [
        "# Report figure case selection",
        "",
        "The report uses two real-image cases so intermediate figures do not overfit to a single visual condition.",
        "",
    ]
    for case in cases:
        lines.extend(
            [
                f"## {case['title']}",
                "",
                f"- Image: `{case['image']}`",
                f"- Annotation: `{case['annotation']}`",
                f"- Reason: {case['note']}",
                "",
            ]
        )
    (output_dir / "case_selection_notes.md").write_text("\n".join(lines), encoding="utf-8")


def _recall_profile(config: dict[str, Any]) -> dict[str, Any]:
    import copy

    cfg = copy.deepcopy(config)
    cfg["classifier"]["decision_threshold"] = 0.0
    cfg["pipeline"]["final_candidate_source"] = "hybrid_mser"
    cfg["pipeline"]["final_score_threshold"] = 0.5
    cfg["mser_candidate"]["decision_threshold"] = 0.35
    cfg["mser_candidate"]["max_detections"] = 5
    cfg["texture_candidate"]["min_score"] = 0.45
    cfg["texture_candidate"]["max_proposals"] = 12
    return cfg


def _largest_box(boxes: list[Any]) -> tuple[int, int, int, int]:
    if not boxes:
        return 200, 200, 320, 300
    def area(box: Any) -> int:
        x1, y1, x2, y2 = int(box["x_min"]), int(box["y_min"]), int(box["x_max"]), int(box["y_max"])
        return (x2 - x1) * (y2 - y1)

    best = max(boxes, key=area)
    return int(best["x_min"]), int(best["y_min"]), int(best["x_max"]), int(best["y_max"])


def _colorize(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)


def _hsv_histogram_image(patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    colors = ["r", "g", "b"]
    labels = ["H", "S", "V"]
    fig, ax = plt.subplots(figsize=(3.2, 2.4), dpi=120)
    for channel, color, label in zip(cv2.split(hsv), colors, labels):
        hist = cv2.calcHist([channel], [0], None, [32], [0, 256]).flatten()
        ax.plot(hist, color=color, label=label, linewidth=1.2)
    ax.set_title("HSV histogram")
    ax.set_xlabel("bin")
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def _make_tiled_grid(images: list[np.ndarray], titles: list[str], columns: int, cell_width: int) -> np.ndarray:
    cells = [_resize_and_title(_as_bgr(image), title, cell_width) for image, title in zip(images, titles)]
    rows = []
    for start in range(0, len(cells), columns):
        row_cells = cells[start : start + columns]
        max_h = max(cell.shape[0] for cell in row_cells)
        row_cells = [_pad_to_height(cell, max_h) for cell in row_cells]
        rows.append(cv2.hconcat(row_cells))
    max_w = max(row.shape[1] for row in rows)
    rows = [_pad_to_width(row, max_w) for row in rows]
    return cv2.vconcat(rows)


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def _resize_and_title(image: np.ndarray, title: str, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = width / float(w)
    resized = cv2.resize(image, (width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    bar = np.full((34, width, 3), 255, dtype=np.uint8)
    cv2.putText(bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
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
