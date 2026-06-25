# Implementation Plan

This plan converts `pothole_detection_spec_1.md` into execution phases.

## Phase 0: Setup Rules And Project Scaffold

Owner: AI Agent / team lead.

Tasks:

- Create repo structure:

```text
data/raw/images/
data/raw/annotations/
data/sample/images/
data/sample/annotations/
data/processed/
outputs/intermediate/
outputs/predictions/
outputs/parameter_sweep/
outputs/metrics/
models/
notebooks/
src/
report/figures/
```

- Create base files:
  - `requirements.txt`
  - `config.yaml`
  - `main.py`
  - `src/__init__.py`
  - module files required by spec.

Done when:

- `rg --files` shows the expected structure.
- Python can import the `src` package.

## Phase 1: Dataset Ingestion

Owner: Thành viên 1.

Primary dataset:

- Use Roboflow Public Pothole Dataset or Kaggle Pothole Detection dataset.
- Prefer a format with bounding boxes, such as YOLO, COCO, or Pascal VOC XML.

Tasks:

- Download dataset outside git-heavy paths if large.
- Copy or link a small sample into `data/sample`.
- Convert annotations to normalized JSON.
- Draw ground-truth boxes to verify conversion.

Files to implement:

- `src/utils.py`
- optional `scripts/convert_annotations.py`
- `src/visualization.py` ground-truth drawing support.

Done when:

- At least 20-30 sample images have matching JSON annotations.
- A script can draw correct ground-truth boxes.

## Phase 2: Preprocessing And Candidate Branches

Owners: Thành viên 1 and Thành viên 2.

Tasks:

- Implement preprocessing:
  - resize
  - CLAHE
  - Gaussian/Median blur
- Implement Nhánh A:
  - Canny
  - morphology
  - contour detection
  - contour-to-box conversion
- Implement Nhánh B:
  - darkness map or HSV map
  - Otsu/adaptive threshold
  - morphology
  - contour detection
  - contour-to-box conversion
- Implement candidate merge and geometry filters.

Files to implement:

- `src/preprocessing.py`
- `src/edge_detection.py`
- `src/segmentation.py`
- `src/contour_detection.py`
- `src/visualization.py`

Done when:

- Running one sample image saves intermediate outputs for both branches.
- Nhánh B does not use Canny output.
- Candidate boxes are drawn and saved.

## Phase 3: Evaluation Before Classifier

Owner: Thành viên 4.

Tasks:

- Implement IoU.
- Implement prediction-to-ground-truth matching.
- Implement Precision/Recall/F1.
- Evaluate candidate boxes before classifier.

Files to implement:

- `src/evaluation.py`
- `main.py` evaluation path.

Output:

```text
outputs/metrics/results_without_classifier.csv
```

Done when:

- A test/sample set produces per-image metrics and mean metrics.

## Phase 4: Data Sampling And Classifier

Owner: Thành viên 3.

Tasks:

- Extract positive patches from ground-truth boxes.
- Extract hard negative patches from candidate boxes with IoU < 0.1 against all ground truth.
- Extract random negative patches from non-overlapping road regions.
- Extract HOG/LBP/color histogram features.
- Train SVM and KNN.
- Save model with `joblib`.

Files to implement:

- `src/data_sampling.py`
- `src/classification.py`

Outputs:

```text
models/pothole_classifier.pkl
outputs/metrics/classifier_metrics.csv
```

Done when:

- Classifier training runs end-to-end.
- Validation accuracy/precision/recall/F1 are saved.

## Phase 5: Full Pipeline

Owner: Whole team.

Tasks:

- Connect preprocessing, both branches, merge/filter, classifier, visualization, and evaluation.
- Support CLI:
  - `--image`
  - `--dataset_dir`
  - `--config`
  - `--save_intermediate`

Outputs:

```text
outputs/predictions/
outputs/intermediate/
outputs/metrics/final_results.csv
```

Done when:

- A sample image produces final predicted boxes.
- The test set produces final metrics.

## Phase 6: Parameter Sweeps

Owner: Thành viên 4 coordinates; each member supports their module.

Required sweeps:

| Sweep | Values | Owner |
|---|---|---|
| Canny threshold | `(50,150)`, `(100,200)`, `(150,250)` | Thành viên 1 |
| Adaptive threshold block size | `7`, `11`, `15` | Thành viên 2 |
| SVM `C` or KNN `k` | SVM: `0.1`, `1`, `10` or KNN: `3`, `5`, `7` | Thành viên 3 |

Files to implement:

- `src/parameter_sweep.py`

Each sweep outputs:

```text
outputs/parameter_sweep/<param_name>/comparison_grid.png
outputs/parameter_sweep/<param_name>/metrics.csv
outputs/parameter_sweep/<param_name>/notes.md
```

Done when:

- All 3 required sweeps have image evidence, metric CSV, and written notes.

## Phase 7: Experiments And Report Evidence

Owner: Thành viên 4.

Required comparisons:

1. Baseline vs preprocessing:
   - grayscale -> Canny -> contour
   - blur -> Canny -> contour
   - CLAHE -> blur -> Canny -> morphology -> contour
2. Classifier comparison:
   - geometry only
   - geometry + SVM
   - geometry + KNN
3. Optional branch comparison:
   - Nhánh A only
   - Nhánh B only
   - merged A+B

Outputs:

```text
outputs/metrics/experiment_baseline.csv
outputs/metrics/experiment_classifier.csv
outputs/metrics/experiment_branches.csv
notebooks/experiment_lab_report.ipynb
report/report.md
```

Done when:

- The report has tables and figures generated from real outputs.

## Phase 8: README And Demo

Owner: Whole team, coordinated by Thành viên 4.

Tasks:

- Write setup instructions.
- Write dataset download/placement instructions.
- Write commands for:
  - single-image run
  - dataset evaluation
  - classifier training
  - parameter sweeps
  - demo
- Test on a clean environment if possible.

Done when:

- Another machine can follow the README and reproduce sample outputs.

## Immediate Next Step

Start Phase 0 and Phase 1:

1. Scaffold files and folders.
2. Add dependencies.
3. Decide exact dataset source.
4. Implement annotation conversion and ground-truth visualization first.

