# Pothole Detection CV

Classical computer vision pipeline for detecting potholes from road images. The implementation follows `pothole_detection_spec_1.md`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset

Recommended main dataset:

- Kaggle Pothole Detection dataset by `andrewmvd`: https://www.kaggle.com/datasets/andrewmvd/pothole-detection

This dataset has Pascal VOC XML bounding boxes. Download it manually from Kaggle or with Kaggle CLI.

Kaggle CLI needs `C:\Users\<you>\.kaggle\kaggle.json`. If the token is configured:

```powershell
kaggle datasets download -d andrewmvd/pothole-detection -p downloads/pothole --unzip
python scripts/prepare_dataset.py --source downloads/pothole --clean
```

If `kaggle` is not recognized on Windows, use the installed script path:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python39\Scripts\kaggle.exe" datasets download -d andrewmvd/pothole-detection -p downloads/pothole --unzip
python scripts/prepare_dataset.py --source downloads/pothole --clean
```

If you download the zip manually from the browser, put it anywhere and run:

```powershell
python scripts/prepare_dataset.py --source C:\Users\LENOVO\Downloads\archive.zip --clean
```

The prepare script will:

- find images and Pascal VOC XML annotations,
- copy them to `data/raw/images` and `data/raw/annotations`,
- convert XML to normalized JSON in `data/raw/annotations_json`,
- select 30 real samples into `data/sample/images` and `data/sample/annotations`,
- write `data/processed/dataset_summary.json`.

Create the official train/validation/test split:

```powershell
python scripts/create_dataset_split.py --clean
```

Current split with seed `42`:

```text
data/splits/train/  465 images, 1213 boxes
data/splits/val/    100 images, 251 boxes
data/splits/test/   100 images, 276 boxes
```

Final expected structures:

```text
data/sample/images/
data/sample/annotations/
```

or:

```text
data/raw/images/
data/raw/annotations/
```

Annotation JSON format:

```json
{
  "image_id": "sample_001.jpg",
  "width": 640,
  "height": 480,
  "boxes": [
    {"x_min": 120, "y_min": 80, "x_max": 210, "y_max": 160, "label": "pothole"}
  ]
}
```

Convert common annotation formats:

```powershell
python scripts/convert_annotations.py --format voc --image_dir data/raw/images --annotation_dir data/raw/annotations --output_dir data/sample/annotations
python scripts/convert_annotations.py --format yolo --image_dir data/raw/images --annotation_dir data/raw/annotations --output_dir data/sample/annotations --class_names pothole
python scripts/convert_annotations.py --format coco --coco_json data/raw/annotations/_annotations.coco.json --output_dir data/sample/annotations
```

## Commands

Visualize ground truth:

```powershell
python main.py --mode visualize-gt --image_dir data/sample/images --annotation_dir data/sample/annotations
```

Run one image:

```powershell
python main.py --mode predict --image data/sample/images/sample_001.jpg --save_intermediate
```

Evaluate sample dataset:

```powershell
python main.py --mode evaluate --image_dir data/sample/images --annotation_dir data/sample/annotations
```

Evaluate final precision profile:

```powershell
python main.py --mode evaluate --profile precision --image_dir data/sample/images --annotation_dir data/sample/annotations --output_dir outputs/metrics/final_precision_profile --prediction_dir outputs/predictions/precision_mser1
```

Evaluate final balanced profile:

```powershell
python main.py --mode evaluate --profile balanced --image_dir data/sample/images --annotation_dir data/sample/annotations --output_dir outputs/metrics/final_balanced_mser2 --prediction_dir outputs/predictions/balanced_mser2
```

Train classifier:

```powershell
python main.py --mode train --image_dir data/sample/images --annotation_dir data/sample/annotations
```

Train final classifier on the official train split:

```powershell
python main.py --mode train --image_dir data/splits/train/images --annotation_dir data/splits/train/annotations --output_dir outputs/metrics/split_train_texture
```

Evaluate validation/test splits:

```powershell
python main.py --mode evaluate --profile balanced --image_dir data/splits/val/images --annotation_dir data/splits/val/annotations --output_dir outputs/metrics/split_val_balanced_texture --prediction_dir outputs/predictions/split_val_balanced_texture
python main.py --mode evaluate --profile balanced --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_balanced_texture --prediction_dir outputs/predictions/split_test_balanced_texture
```

Evaluate the final recall-tuned profile with score + geometry filtering at both IoU 0.5 and IoU 0.3:

```powershell
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_wet_shadow_filter --prediction_dir outputs/predictions/split_test_wet_shadow_filter --iou_thresholds 0.5 0.3
```

Tune saved predictions by score without rerunning the full pipeline:

```powershell
python scripts/evaluate_saved_predictions.py --predictions outputs/metrics/split_val_recall_texture/predictions.json --ground_truths outputs/metrics/split_val_recall_texture/ground_truths.json --output_dir outputs/metrics/split_val_recall_score_sweep_fine --score_thresholds 0.35 0.4 0.45 0.5 0.55 0.6 0.65 --iou_thresholds 0.5 0.3
```

Compare without texture/edge-density proposal:

```powershell
python main.py --mode evaluate --profile balanced --disable_texture --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_balanced_no_texture --prediction_dir outputs/predictions/split_test_balanced_no_texture
```

Run parameter sweeps:

```powershell
python main.py --mode sweep --sweep all --image_dir data/sample/images --annotation_dir data/sample/annotations
```

Run Canny/adaptive sweeps on the official test split:

```powershell
python main.py --mode sweep --sweep canny --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations
python main.py --mode sweep --sweep adaptive --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations
```

Run split-aware SVM C sweep:

```powershell
python scripts/run_split_classifier_sweep.py --profile balanced
```

Generate report-ready intermediate figure grids from a real dataset image:

```powershell
python scripts/generate_report_figures.py
```

This creates both a good-metric case (`potholes249.png`) and a hard/noisy case (`potholes457.png`) for balanced report discussion.

Generate failure gallery and ablation summary:

```powershell
python scripts/generate_failure_gallery.py
python scripts/summarize_ablation.py
```

Prepare the main prediction output folder for report/demo:

```powershell
python scripts/setup_main_prediction.py
```

Run the local UI for testing external images:

```powershell
streamlit run ui_app.py
```

UI features:

- upload images outside the dataset,
- choose the final SVM model,
- switch between precision/balanced/recall profiles,
- use `external_recall` for out-of-dataset images when you want more boxes and accept more false positives,
- choose curated demo images with ground truth overlay and per-image TP/FP/FN/F1,
- adjust classifier/MSER/texture/Canny/threshold parameters,
- inspect final boxes and intermediate images,
- save UI predictions to `outputs/ui_predictions/`.

Outputs:

```text
outputs/intermediate/
outputs/predictions/
outputs/metrics/
outputs/parameter_sweep/
outputs/main_prediction/
models/pothole_classifier.pkl
report/figures/
report/BAO_CAO_OUTLINE.md
report/DEMO_FLOW_15_MIN.md
report/DELIVERABLE_CHECKLIST.md
report/CLEANUP_LOG.md
```

## Required Evidence

The report must include:

- intermediate images for each major pipeline step,
- notes explaining what each intermediate image shows, what was gained, and what limitation remains,
- real figure grids for preprocessing/color spaces, candidate generation/segmentation, and feature extraction on both good and hard/noisy cases,
- baseline and final metric tables,
- Canny threshold sweep,
- adaptive threshold sweep,
- SVM/KNN parameter sweep,
- explanation of how images and metrics changed when parameters changed,
- failure analysis for shadows, oil stains, manholes, road markings, dark asphalt, and small potholes.
- ablation summary across baseline, branch-only, SVM, hybrid, recall, and final variants,
- failure gallery covering success, partial detection, false positive, and false negative cases.

Report writing helpers:

```text
report/report.md                 Main final report backbone with detailed intermediate-image notes
report/BAO_CAO_OUTLINE.md        Full research-report outline based on Nhom1_BaoCao.md
report/DEMO_FLOW_15_MIN.md       Suggested 15-minute presentation/demo flow
report/DELIVERABLE_CHECKLIST.md  Submission checklist
report/DEFENSE_NOTES_NHOM_TRUONG.md  Group-leader defense notes and likely Q&A
report/CLEANUP_LOG.md            What was removed/kept during workspace cleanup
notebooks/experiment_lab_report.ipynb
report/figures/                  Selected figures for report insertion
outputs/metrics/ablation_summary/
outputs/main_prediction/         Main prediction metrics and selected examples for demo/report
```
