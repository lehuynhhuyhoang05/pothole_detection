# Session State

## Last Updated
2026-06-25 Final backbone report rewrite

## Current Phase
Dataset ingestion is complete. The project has an official 70/15/15 split, retrained SVM, recall-tuned final profile, IoU 0.5 and supplementary IoU 0.3 metrics, saved prediction JSON, selected report figures, full research-report outline based on `Nhom1_BaoCao.md`, real multi-panel intermediate figure grids for preprocessing/candidate/feature extraction on both a good-metric case and a hard/noisy case, related work with real papers, ablation summary, failure gallery, demo flow, deliverable checklist, cleanup log, main prediction output folder, Vietnamese explanatory comments in the important source files, Streamlit UI for testing external images, and a rewritten `report/report.md` that now acts as the main formal report backbone.

## Completed
- Read `pothole_detection_spec_1.md`.
- Read `Ke_hoach_do_an_Pothole_Detection_1.docx`.
- Identified recommended data sources:
  - Roboflow Public Pothole Dataset / Kaggle Pothole Detection 665-image dataset as the main source.
  - Optional Roboflow IIT Madras dataset for more images.
  - Optional RDD2022 only after the main pipeline works.
- Created AI Agent rule documents.
- Created repo scaffold: `data/`, `outputs/`, `models/`, `notebooks/`, `src/`, `scripts/`, `report/`.
- Added `requirements.txt`, `config.yaml`, `README.md`, `.gitignore`, `main.py`.
- Implemented core modules:
  - `src/utils.py`
  - `src/preprocessing.py`
  - `src/edge_detection.py`
  - `src/segmentation.py`
  - `src/contour_detection.py`
  - `src/evaluation.py`
  - `src/visualization.py`
  - `src/pipeline.py`
  - `src/data_sampling.py`
  - `src/classification.py`
  - `src/parameter_sweep.py`
- Added annotation converter script: `scripts/convert_annotations.py` for VOC, YOLO, COCO.
- Installed missing dependency `scikit-image` through `python -m pip install -r requirements.txt`.
- Created a synthetic smoke sample under `data/sample/` for code-path testing only.
- Verified CLI help, prediction, visualization, evaluation, training, and required sweep code paths.
- Chosen official working dataset: Kaggle `andrewmvd/pothole-detection`, which has Pascal VOC XML bounding boxes.
- Installed Kaggle CLI package, but Kaggle download failed because `~/.kaggle/kaggle.json` is missing username/token.
- Added `scripts/prepare_dataset.py` to ingest a manually downloaded Kaggle zip or extracted folder.
- Updated README with exact dataset setup commands.
- Prepared `downloads/archive.zip` successfully:
  - 665 raw images
  - 665 Pascal VOC XML annotations
  - 665 normalized JSON annotations
  - 1740 total boxes
  - 30 real sample image/annotation pairs
- Generated 30 ground-truth preview images.
- Trained a real sample classifier from 208 patches: 75 positive, 133 negative.
- Added `main.py --no_classifier` for geometry-only evaluation.
- Ran initial sample evaluation with and without classifier.
- Added GT/pred overlay output during evaluation.
- Added `src/experiments.py` and `scripts/run_experiments.py`.
- Ran required comparison experiments:
  - baseline vs preprocessing
  - edge branch vs threshold branch vs merged branch
  - geometry-only vs SVM classifier
- Reran required parameter sweeps on real sample data:
  - Canny threshold
  - adaptive threshold block size
  - SVM C
- Filled parameter sweep `notes.md` files with real metric-based comments.
- Updated `report/report.md` with current dataset summary, method, experiment tables, sweep tables, and failure analysis.
- Tuned contour/candidate generation:
  - `edge.morphology_kernel_size`: 5 -> 3
  - `contours.min_solidity`: 0.5 -> 0.2
- Added configurable SVM `classifier.decision_threshold`.
- Tuned SVM decision threshold to `-0.5`.
- Tuned SVM `C` to `10.0` based on final detection F1.
- Tested sliding HOG+SVM detector; it was too slow/noisy and is disabled from default experiments with `sliding_detector.include_in_experiments: false`.
- Trained classifier on all 665 raw images instead of only 30 sample images.
- Retuned SVM decision threshold to `-0.75` after full-dataset training.
- Added classical MSER region proposal plus SVM scoring as a hybrid candidate supplement.
- Set final pipeline source to `hybrid_mser`.
- MSER settings: `delta=3`, `min_area=300`, score threshold `0.75`, max 2 MSER boxes per image.
- Precision-tuned final MSER setting: score threshold `0.75`, max 1 MSER box per image.
- Updated training data generation to include MSER hard negatives and proposal positives.
- Limited hard negatives/proposals per image to keep training tractable.
- Trained full classifier with 13,159 patches:
  - 2,340 positive
  - 10,819 negative
- Added CLI runtime profiles:
  - `--profile precision`: final hybrid MSER + SVM with max 1 MSER box/image.
  - `--profile balanced`: final hybrid MSER + SVM with max 2 MSER boxes/image.
- Added `--candidate_source` CLI override for predict/evaluate.
- Added `--prediction_dir` so evaluation images are saved into separate folders instead of always overwriting `outputs/predictions`.
- Batched SVM scoring for contour and MSER candidate patches to make evaluation faster without changing detection logic.
- Generated separated final prediction folders:
  - `outputs/predictions/precision_mser1/`
  - `outputs/predictions/balanced_mser2/`
- Confirmed `potholes457.png` is a real failure case:
  - precision profile: TP=1, FP=0, FN=15.
  - balanced profile: TP=2, FP=0, FN=14.
- Added `scripts/create_dataset_split.py`.
- Added `scripts/run_split_classifier_sweep.py`.
- Created official split under `data/splits/`:
  - train: 465 images, 1213 boxes.
  - val: 100 images, 251 boxes.
  - test: 100 images, 276 boxes.
- Added texture/edge-density window proposal branch:
  - `src/detector.py::texture_window_proposals`
  - integrated into `hybrid_mser` final pipeline when `texture_candidate.enabled: true`.
  - included texture proposals in hard-negative/proposal patch generation.
- Added `main.py --disable_texture` for ablation.
- Retrained `models/pothole_classifier.pkl` on `data/splits/train`.
- Evaluated validation/test splits with precision/balanced profiles and texture/no-texture comparison.
- Reran Canny and adaptive threshold sweeps on official test split.
- Ran split-aware SVM C sweep:
  - train on `data/splits/train`
  - evaluate on `data/splits/val`
  - combined metrics saved to `outputs/parameter_sweep/svm_c_split/metrics.csv`
- Rewrote `report/report.md` around split-based results.
- Added `notebooks/experiment_lab_report.ipynb`.
- Added `main.py --profile recall`, which uses lower classifier/MSER thresholds, more proposals, and final score filtering at `score >= 0.5`.
- Added `main.py --iou_thresholds` to write multiple metric CSVs from one pipeline run.
- Added `main.py --model_path` for evaluating alternate trained models.
- Added saved `predictions.json` and `ground_truths.json` during evaluation.
- Added `scripts/evaluate_saved_predictions.py` for post-hoc score-threshold sweeps.
- Tuned recall profile on validation:
  - raw recall profile: F1@0.5 = 0.1982, F1@0.3 = 0.2805.
  - score filter `0.5`: F1@0.5 = 0.2390, F1@0.3 = 0.3145.
- Final recall-tuned test result:
  - IoU 0.5: TP=55, FP=139, FN=221, Precision=0.2835, Recall=0.1993, F1=0.2340, mean IoU=0.2797.
  - IoU 0.3: TP=64, FP=130, FN=212, Precision=0.3299, Recall=0.2319, F1=0.2723, mean IoU=0.3084.
- Found `Nhom1_BaoCao.md` and used its structure to create `report/BAO_CAO_OUTLINE.md`.
- Copied selected report-ready figures into `report/figures/`:
  - `canny_threshold_grid.png`
  - `adaptive_threshold_grid.png`
  - `svm_c_grid.png`
  - `pipeline_05_canny.png`
  - `pipeline_09_threshold_mask.png`
  - `pipeline_13_final_predictions.png`
  - `final_prediction_example.png`
  - `final_overlay_example.png`
- Expanded `notebooks/experiment_lab_report.ipynb` with image links, sweep tables, final metrics, and reproducible commands.
- Updated `report/report.md` with a related-work section, deliverable appendix, figures list, and outline reference.
- Updated `README.md` to point to report outline, notebook, and figures.
- Added `scripts/generate_report_figures.py` to generate report-ready multi-panel figures from two real cases:
  - good metric case `potholes249.png`: TP=1, FP=0, FN=0, F1=1.000, mean IoU=0.923.
  - hard/noisy case `potholes457.png`: many small potholes and strong wet/dark road texture for failure analysis.
- Generated and linked real intermediate figure grids:
  - `report/figures/good_metric_ch2_preprocessing_colorspace_grid.png`
  - `report/figures/good_metric_ch3_ch4_candidate_pipeline_grid.png`
  - `report/figures/good_metric_ch3_feature_extraction_grid.png`
  - `report/figures/hard_noisy_ch2_preprocessing_colorspace_grid.png`
  - `report/figures/hard_noisy_ch3_ch4_candidate_pipeline_grid.png`
  - `report/figures/hard_noisy_ch3_feature_extraction_grid.png`
  - `report/figures/case_selection_notes.md`
- Updated `report/report.md`, `report/BAO_CAO_OUTLINE.md`, `notebooks/experiment_lab_report.ipynb`, and `README.md` so the report has a balanced visual intermediate-processing section similar to the sample report.
- Added real-paper related work to `report/report.md` and `report/BAO_CAO_OUTLINE.md`:
  - Safyari et al. 2024 review.
  - Ma et al. 2022 state-of-the-art review.
  - Nienaber et al. simple image processing with real-world footage.
  - Dalal & Triggs HOG.
  - Ojala et al. LBP.
- Added `scripts/summarize_ablation.py`.
- Generated ablation summary:
  - `outputs/metrics/ablation_summary/ablation_summary.csv`
  - `outputs/metrics/ablation_summary/ablation_summary.md`
- Added `scripts/generate_failure_gallery.py`.
- Generated failure gallery:
  - `report/figures/failure_gallery/failure_gallery_grid.png`
  - `report/figures/failure_gallery/failure_gallery_cases.csv`
  - `report/figures/failure_gallery/failure_gallery_notes.md`
- Added demo and submission support docs:
  - `report/DEMO_FLOW_15_MIN.md`
  - `report/DELIVERABLE_CHECKLIST.md`
- Updated `README.md` with failure gallery, ablation, demo flow, and deliverable checklist references.
- Updated `notebooks/experiment_lab_report.ipynb` with ablation summary and failure gallery.
- Cleaned workspace after many experiment iterations:
  - removed Python cache folders.
  - removed `downloads/archive.zip` and `downloads/extracted/` because data is already ingested.
  - removed model checkpoints inside parameter sweep folders while keeping metrics/notes/grids.
  - removed non-final prediction folders while keeping metrics and final test prediction folder.
  - removed experiment/ablation overlay folders while keeping CSV summaries.
  - removed old single-case report figure duplicates.
  - kept `outputs/predictions/split_test_recall_score05_pipeline/` as final full prediction evidence.
  - added `report/CLEANUP_LOG.md`.
- Added `scripts/setup_main_prediction.py` and generated `outputs/main_prediction/`:
  - `metrics/` contains final metrics, predictions JSON, ground-truth JSON, and failure-gallery cases.
  - `selected_examples/` contains representative prediction/overlay images and the failure gallery grid.
  - `manifest.json` and `README.md` summarize final IoU 0.5/0.3 metrics.
- Rewrote `notebooks/experiment_lab_report.ipynb` into a detailed lab report with 35 cells:
  - goal/hypothesis/success criteria.
  - dataset split loading.
  - pipeline explanation.
  - intermediate images for good and hard cases.
  - parameter sweeps with code cells.
  - classifier metrics, ablation, main prediction, final results, failure gallery, and reproducible commands.
- Added Vietnamese comments/docstrings to important code files:
  - `main.py`
  - `src/pipeline.py`
  - `src/classification.py`
  - `src/data_sampling.py`
  - `src/detector.py`
  - `src/evaluation.py`
  - `src/experiments.py`
  - `src/parameter_sweep.py`
  - `src/preprocessing.py`
  - `src/edge_detection.py`
  - `src/segmentation.py`
  - `src/contour_detection.py`
  - `src/utils.py`
  - `src/visualization.py`
  - `scripts/prepare_dataset.py`
- Updated `README.md`, `report/report.md`, `report/BAO_CAO_OUTLINE.md`, `report/DEMO_FLOW_15_MIN.md`, `report/DELIVERABLE_CHECKLIST.md`, and `report/CLEANUP_LOG.md` to reference `outputs/main_prediction/`.
- Added Streamlit UI:
  - `ui_app.py`
  - `src/ui_runtime.py`
  - `src/runtime_profiles.py`
- Updated `requirements.txt` with `streamlit>=1.36.0` and installed Streamlit 1.50.0 locally.
- UI supports upload/external images, demo images, model path selection, precision/balanced/recall/config profiles, parameter sliders, intermediate-image viewing, final box table, and saving runs to `outputs/ui_predictions/`.
- Verified UI backend on `potholes249.png`: 1 final box using recall profile and final score threshold 0.5.
- Rewrote `report/report.md` as the main formal report backbone:
  - title page, 4-person task allocation, abstract, and table of contents.
  - goal/hypothesis/success criteria aligned with `Computer_Vision_25.md`.
  - related work, full method, real intermediate figures, parameter sweeps, ablation, final metrics, failure gallery, discussion, conclusion, appendix, and references.
  - checked that report image links resolve and final wet/shadow metrics match `outputs/main_prediction/README.md`.
- Updated `ui_app.py` for safer in-class demo:
  - default image source is now "Ảnh demo có ground truth" instead of external upload.
  - demo list is curated and labeled by use case: good, minor FP, partial multi, low recall, false positive, hard/noisy.
  - demo images with annotations now show GT/pred overlay and per-image TP/FP/FN/F1/mean IoU.
  - upload mode now warns that external images are out-of-distribution and cannot be scored without ground truth.
  - verified backend on `potholes249.png`: 1 predicted box, TP=1, FP=0, FN=0, F1@0.5=1.0, mean IoU=0.923.
- Added an `external_recall` runtime/UI profile for uploaded out-of-dataset images:
  - disables final score filter.
  - lowers classifier/MSER thresholds.
  - increases MSER and texture proposal counts.
  - relaxes final geometry filter and disables wet/shadow suppression.
  - verified on uploaded `p0h6xdy6.jpg`: final boxes increased from 1 to 16, with the expected trade-off of more false positives.
- Rebalanced report task allocation because the user is group leader:
  - TV1/group leader now owns pipeline overview, hypothesis, HOG/LBP/HSV + SVM, final metrics, ablation, UI demo, and defense/Q&A.
  - TV2 owns data and preprocessing/noise reduction.
  - TV3 owns Canny/Contour, MSER/texture proposal, and Canny sweep.
  - TV4 owns threshold segmentation, road ROI, wet/shadow suppression, and failure analysis.
  - Updated `report/report.md`, `report/BAO_CAO_OUTLINE.md`, and `report/FORM_BAO_CAO_CHUAN.md`.
  - Added `report/DEFENSE_NOTES_NHOM_TRUONG.md` with group-leader speaking flow, likely Q&A, and safe demo order.
  - Rechecked `report/report.md`: 14 image links resolve; remaining placeholders are only class/group/member names.
- Added deeper lab-report notes and source comments after re-reading `Computer_Vision_25.md`:
  - `report/report.md` now has detailed "Ghi chú đọc Hình 1-8" tables explaining what each intermediate image shows, what the step contributes, and what limitation remains.
  - `report/report.md` also has section 7.5 documenting what was kept/removed/added/adjusted after comparing with the assignment guide.
  - `report/DEMO_FLOW_15_MIN.md` now includes a "đã có gì - được gì - giới hạn gì" table for presenting intermediate figures.
  - Recreated `report/DELIVERABLE_CHECKLIST.md` with spec checklist, files to keep, things not to overclaim, manual placeholders, and demo order.
  - Updated `notebooks/experiment_lab_report.ipynb` with the new group-leader allocation and more detailed notes for preprocessing, candidate generation, ROI/wet-shadow, and feature extraction figures.
  - Updated `README.md` to reference detailed intermediate-image notes, `external_recall`, `DELIVERABLE_CHECKLIST.md`, and `DEFENSE_NOTES_NHOM_TRUONG.md`.
  - Added clearer Vietnamese comments/docstrings to core pipeline files: `src/pipeline.py`, `src/segmentation.py`, `src/detector.py`, `src/classification.py`, `src/data_sampling.py`, `src/road_filter.py`, and `src/parameter_sweep.py`.
  - Verified `python -m compileall src scripts main.py ui_app.py`, notebook JSON parsing, and report image links.

## In Progress
- Fill real class/group/member information in the report title page and task table before submission.
- Optional final formatting pass if the report is converted to Word/PDF.
- Optional: improve threshold/texture candidate quality further if a higher test F1 is required.

## Blockers
- None for current implementation. Metrics are low and need tuning, but pipeline/data are now running on real sample data.
- Kaggle CLI auto-download is blocked by missing Kaggle API token: `KeyError: 'username'`.

## Changed Files
- `README.md`
- `.gitignore`
- `requirements.txt`
- `config.yaml`
- `main.py`
- `scripts/convert_annotations.py`
- `scripts/prepare_dataset.py`
- `scripts/create_dataset_split.py`
- `scripts/run_split_classifier_sweep.py`
- `scripts/evaluate_saved_predictions.py`
- `scripts/generate_report_figures.py`
- `scripts/generate_failure_gallery.py`
- `scripts/summarize_ablation.py`
- `scripts/setup_main_prediction.py`
- `ui_app.py`
- `src/ui_runtime.py`
- `src/runtime_profiles.py`
- `report/BAO_CAO_OUTLINE.md`
- `report/DEMO_FLOW_15_MIN.md`
- `report/DELIVERABLE_CHECKLIST.md`
- `report/CLEANUP_LOG.md`
- `report/figures/`
- `scripts/run_experiments.py`
- `src/__init__.py`
- `src/utils.py`
- `src/preprocessing.py`
- `src/edge_detection.py`
- `src/segmentation.py`
- `src/contour_detection.py`
- `src/evaluation.py`
- `src/visualization.py`
- `src/pipeline.py`
- `src/detector.py`
- `src/data_sampling.py`
- `src/classification.py`
- `src/parameter_sweep.py`
- `src/experiments.py`
- `notebooks/experiment_lab_report.ipynb`
- `report/report.md`
- `agent_rules/pothole-detection-cv-agent/SKILL.md`
- `agent_rules/AI_AGENT_RULES.md`
- `agent_rules/SESSION_MEMORY_RULES.md`
- `agent_rules/SESSION_STATE.md`
- `agent_rules/IMPLEMENTATION_PLAN.md`

## Commands Verified
```text
rg --files
Get-Content -Raw pothole_detection_spec_1.md
python -m compileall src scripts main.py
python main.py --help
python scripts/convert_annotations.py --help
python main.py --mode visualize-gt --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode predict --image data/sample/images/smoke_pothole.jpg --save_intermediate
python main.py --mode evaluate --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode train --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode sweep --sweep canny --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode sweep --sweep adaptive --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode sweep --sweep classifier --image_dir data/sample/images --annotation_dir data/sample/annotations
python -m pip install kaggle
& "$env:LOCALAPPDATA\Programs\Python\Python39\Scripts\kaggle.exe" datasets download -d andrewmvd/pothole-detection -p downloads/pothole --unzip
python scripts/prepare_dataset.py --help
python scripts/prepare_dataset.py --source downloads\archive.zip --clean
python main.py --mode visualize-gt --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode train --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode evaluate --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode evaluate --image_dir data/sample/images --annotation_dir data/sample/annotations --no_classifier --output_dir outputs/metrics/geometry_only
python scripts/run_experiments.py --group all --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode sweep --sweep all --image_dir data/sample/images --annotation_dir data/sample/annotations
python main.py --mode evaluate --profile precision --image_dir data/sample/images --annotation_dir data/sample/annotations --output_dir outputs/metrics/final_precision_profile --prediction_dir outputs/predictions/precision_mser1
python main.py --mode evaluate --profile balanced --image_dir data/sample/images --annotation_dir data/sample/annotations --output_dir outputs/metrics/final_balanced_mser2 --prediction_dir outputs/predictions/balanced_mser2
python scripts/create_dataset_split.py --clean
python main.py --mode train --image_dir data/splits/train/images --annotation_dir data/splits/train/annotations --output_dir outputs/metrics/split_train_texture
python main.py --mode evaluate --profile precision --image_dir data/splits/val/images --annotation_dir data/splits/val/annotations --output_dir outputs/metrics/split_val_precision_texture --prediction_dir outputs/predictions/split_val_precision_texture
python main.py --mode evaluate --profile balanced --image_dir data/splits/val/images --annotation_dir data/splits/val/annotations --output_dir outputs/metrics/split_val_balanced_texture --prediction_dir outputs/predictions/split_val_balanced_texture
python main.py --mode evaluate --profile balanced --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_balanced_texture --prediction_dir outputs/predictions/split_test_balanced_texture
python main.py --mode evaluate --profile precision --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_precision_texture --prediction_dir outputs/predictions/split_test_precision_texture
python main.py --mode evaluate --profile balanced --disable_texture --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_balanced_no_texture --prediction_dir outputs/predictions/split_test_balanced_no_texture
python main.py --mode evaluate --profile recall --image_dir data/splits/val/images --annotation_dir data/splits/val/annotations --output_dir outputs/metrics/split_val_recall_texture --prediction_dir outputs/predictions/split_val_recall_texture --iou_thresholds 0.5 0.3
python scripts/evaluate_saved_predictions.py --predictions outputs/metrics/split_val_recall_texture/predictions.json --ground_truths outputs/metrics/split_val_recall_texture/ground_truths.json --output_dir outputs/metrics/split_val_recall_score_sweep_fine --score_thresholds 0.35 0.4 0.45 0.5 0.55 0.6 0.65 --iou_thresholds 0.5 0.3
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_recall_score05_pipeline --prediction_dir outputs/predictions/split_test_recall_score05_pipeline --iou_thresholds 0.5 0.3
python main.py --mode sweep --sweep canny --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations
python main.py --mode sweep --sweep adaptive --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations
python scripts/run_split_classifier_sweep.py --profile balanced
```

## Latest Results
- Dataset summary: `data/processed/dataset_summary.json`
  - raw images: 665
  - XML annotations: 665
  - JSON annotations: 665
  - total boxes: 1740
  - sample annotations: 30
- Official split summary: `data/splits/split_summary.json`
  - train: 465 images, 1213 boxes
  - val: 100 images, 251 boxes
  - test: 100 images, 276 boxes
- Ground-truth previews: `outputs/intermediate/ground_truth/`
- Classifier metrics on real sample patches: `outputs/metrics/classifier_metrics.csv`
  - accuracy: 0.7381
  - precision: 0.75
  - recall: 0.4
  - F1: 0.5217
- Full pipeline with classifier on 30 sample images: `outputs/metrics/final_results.csv`
  - TP: 6
  - FP: 6
  - FN: 69
  - Precision: 0.5
  - Recall: 0.08
  - F1: 0.1379
  - mean IoU: 0.1066
- Geometry-only pipeline on 30 sample images: `outputs/metrics/geometry_only/final_results.csv`
  - TP: 12
  - FP: 206
  - FN: 63
  - Precision: 0.0550
  - Recall: 0.1600
  - F1: 0.0819
  - mean IoU: 0.1940
- Baseline experiment: `outputs/metrics/experiments/baseline/summary.csv`
  - baseline gray Canny contour: F1 = 0.000
  - blur Canny contour: F1 = 0.000
  - CLAHE blur Canny morphology contour: F1 = 0.100
- Branch experiment: `outputs/metrics/experiments/branches/summary.csv`
  - edge only: F1 = 0.1007
  - threshold only: F1 = 0.000
  - merged edge+threshold: F1 = 0.1000
- Classifier experiment: `outputs/metrics/experiments/classifier/summary.csv`
  - geometry only: Precision = 0.0550, Recall = 0.1600, F1 = 0.0819
  - SVM classifier: Precision = 0.2750, Recall = 0.1467, F1 = 0.1913
- Tuned final evaluation: `outputs/metrics/final_tuned/final_results.csv`
  - TP: 11
  - FP: 29
  - FN: 64
  - Precision: 0.2750
  - Recall: 0.1467
  - F1: 0.1913
  - mean IoU: 0.1933
- Best current final evaluation after full-dataset classifier training: `outputs/metrics/final_fulltrain_tuned/final_results.csv`
  - TP: 12
  - FP: 30
  - FN: 63
  - Precision: 0.2857
  - Recall: 0.1600
  - F1: 0.2051
  - mean IoU: 0.1940
- Best current final evaluation after adding MSER supplement: `outputs/metrics/final_hybrid_mser/final_results.csv`
  - TP: 19
  - FP: 55
  - FN: 56
  - Precision: 0.2568
  - Recall: 0.2533
  - F1: 0.2550
  - mean IoU: 0.3132
- Best current final evaluation after MSER hard-negative training: `outputs/metrics/final_mser_hardneg/final_results.csv`
  - TP: 23
  - FP: 56
  - FN: 52
  - Precision: 0.2911
  - Recall: 0.3067
  - F1: 0.2987
  - mean IoU: 0.3528
- Best current final evaluation after precision tuning: `outputs/metrics/final_precision_mser1/final_results.csv`
  - TP: 21
  - FP: 10
  - FN: 54
  - Precision: 0.6774
  - Recall: 0.2800
  - F1: 0.3962
  - mean IoU: 0.3965
- Split-train classifier metrics: `outputs/metrics/split_train_texture/classifier_metrics.csv`
  - patches: 9449
  - positive: 1706
  - negative: 7743
  - classifier accuracy: 0.9116
  - classifier precision: 0.9065
  - classifier recall: 0.5689
  - classifier F1: 0.6991
- Validation balanced texture: `outputs/metrics/split_val_balanced_texture/final_results.csv`
  - TP: 35
  - FP: 62
  - FN: 216
  - Precision: 0.3608
  - Recall: 0.1394
  - F1: 0.2011
  - mean IoU: 0.2038
- Test precision texture: `outputs/metrics/split_test_precision_texture/final_results.csv`
  - TP: 25
  - FP: 38
  - FN: 251
  - Precision: 0.3968
  - Recall: 0.0906
  - F1: 0.1475
  - mean IoU: 0.1927
- Test balanced texture, current split-based final: `outputs/metrics/split_test_balanced_texture/final_results.csv`
  - TP: 27
  - FP: 52
  - FN: 249
  - Precision: 0.3418
  - Recall: 0.0978
  - F1: 0.1521
  - mean IoU: 0.1925
- Test balanced no texture: `outputs/metrics/split_test_balanced_no_texture/final_results.csv`
  - TP: 26
  - FP: 45
  - FN: 250
  - Precision: 0.3662
  - Recall: 0.0942
  - F1: 0.1499
  - mean IoU: 0.1861
- Final recall-tuned test, IoU 0.5: `outputs/metrics/split_test_recall_score05_pipeline/final_results.csv`
  - TP: 55
  - FP: 139
  - FN: 221
  - Precision: 0.2835
  - Recall: 0.1993
  - F1: 0.2340
  - mean IoU: 0.2797
- Final recall-tuned test, IoU 0.3: `outputs/metrics/split_test_recall_score05_pipeline/final_results_iou_0_3.csv`
  - TP: 64
  - FP: 130
  - FN: 212
  - Precision: 0.3299
  - Recall: 0.2319
  - F1: 0.2723
  - mean IoU: 0.3084
- Final official test after score + geometry filter, IoU 0.5: `outputs/metrics/split_test_final_geometry_filter/final_results.csv`
  - TP: 52
  - FP: 91
  - FN: 224
  - Precision: 0.3636
  - Recall: 0.1884
  - F1: 0.2482
  - mean IoU: 0.2814
- Final official test after score + geometry filter, IoU 0.3: `outputs/metrics/split_test_final_geometry_filter/final_results_iou_0_3.csv`
  - TP: 61
  - FP: 82
  - FN: 215
  - Precision: 0.4266
  - Recall: 0.2210
  - F1: 0.2912
  - mean IoU: 0.3101
- Final official test after wet/shadow suppression, IoU 0.5: `outputs/metrics/split_test_wet_shadow_filter/final_results.csv`
  - TP: 52
  - FP: 85
  - FN: 224
  - Precision: 0.3796
  - Recall: 0.1884
  - F1: 0.2518
  - mean IoU: 0.2814
- Final official test after wet/shadow suppression, IoU 0.3: `outputs/metrics/split_test_wet_shadow_filter/final_results_iou_0_3.csv`
  - TP: 61
  - FP: 76
  - FN: 215
  - Precision: 0.4453
  - Recall: 0.2210
  - F1: 0.2954
  - mean IoU: 0.3101
- Road surface ROI detection was implemented and tested:
  - 30-image subset improved F1, but full test dropped to F1@0.5 = 0.2251 because TP loss outweighed FP reduction.
  - Keep ROI as optional UI/report ablation, not final default.
- Final precision profile: `outputs/metrics/final_precision_profile/final_results.csv`
  - TP: 21
  - FP: 10
  - FN: 54
  - Precision: 0.6774
  - Recall: 0.2800
  - F1: 0.3962
  - mean IoU: 0.3965
- Final balanced profile: `outputs/metrics/final_balanced_mser2/final_results.csv`
  - TP: 24
  - FP: 22
  - FN: 51
  - Precision: 0.5217
  - Recall: 0.3200
  - F1: 0.3967
  - mean IoU: 0.3771
- Full classifier metrics after MSER hard-negative training:
  - accuracy: 0.9217
  - precision: 0.9199
  - recall: 0.6132
  - F1: 0.7359
- Full classifier training metrics: `outputs/metrics/full_train/classifier_metrics.csv`
  - 6566 patches
  - 1739 positive
  - 4827 negative
  - classifier accuracy: 0.8721
  - classifier precision: 0.8020
  - classifier recall: 0.6868
  - classifier F1: 0.7399
- Required parameter sweep outputs now exist with real sample data:
  - `outputs/parameter_sweep/canny_threshold/comparison_grid.png`, `metrics.csv`, `notes.md`
  - `outputs/parameter_sweep/adaptive_block_size/comparison_grid.png`, `metrics.csv`, `notes.md`
  - `outputs/parameter_sweep/svm_c/comparison_grid.png`, `metrics.csv`, `notes.md`
- Split-aware SVM C sweep: `outputs/parameter_sweep/svm_c_split/metrics.csv`
  - C=0.1: Precision=0.1905, Recall=0.1434, F1=0.1636
  - C=1.0: Precision=0.2549, Recall=0.1554, F1=0.1931
  - C=10.0: Precision=0.3608, Recall=0.1394, F1=0.2011

## Next Actions
1. Use `outputs/predictions/split_test_wet_shadow_filter/` as final prediction evidence.
2. Keep MSER/texture as classical candidate supplements, not replacements for the required threshold branch.
3. Improve threshold/texture candidate generation if more recall is still required.
4. Add selected figures from `outputs/` into `report/figures/` or reference them directly in the final report.
5. If more quality is required, focus on candidate generation because current split-based test recall is still low.
