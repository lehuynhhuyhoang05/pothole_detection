# AI Agent Rules For Pothole Detection Project

These rules are written for any AI coding agent working on this project. The goal is to keep implementation aligned with `pothole_detection_spec_1.md`.

## 1. Source Of Truth

- Always treat `pothole_detection_spec_1.md` as the main requirement document.
- If the implementation plan and spec disagree, follow the spec.
- If the user gives a newer instruction, update the relevant rule/plan before continuing.
- Do not silently simplify required features.

## 2. Project Goal

Build a reproducible classical CV pipeline for pothole detection from road images:

```text
Image
→ preprocessing
→ edge-based candidate branch
→ threshold-based segmentation candidate branch
→ merge/filter candidate boxes
→ HOG/LBP/color feature extraction
→ SVM/KNN classification
→ final boxes
→ IoU/Precision/Recall/F1 evaluation
→ parameter sweep evidence
```

The project does not need to beat deep learning models. It needs to be technically defensible, reproducible, and supported by evidence.

## 3. Hard Constraints

- Do not make YOLO/CNN/deep learning the core solution.
- Do not count resize, CLAHE, blur, or morphology alone as one of the 3 main techniques.
- Do not let Nhánh B receive Canny output as input.
- Do not replace classifier training with only contour rules.
- Do not produce parameter sweep claims without real output images and metric CSV files.
- Do not commit or assume a large full dataset must be inside the repo.

## 4. Required Main Techniques

Technique 1: Edge / feature-based candidate generation.

- Canny edge detection.
- Morphology closing/opening if needed.
- Contour detection.
- Candidate bounding boxes.

Technique 2: Independent threshold-based segmentation.

- Darkness map or HSV-based map.
- Otsu or adaptive threshold.
- Morphology cleanup.
- Contour detection.
- Must be independent from Canny.

Technique 3: Recognition/classification.

- Extract features from candidate patches.
- Use HOG, LBP histogram, and color histogram.
- Train SVM and/or KNN.
- Use positive and negative samples.
- Save trained model to `models/pothole_classifier.pkl`.

## 5. Data Rules

Recommended dataset order:

1. Roboflow Public Pothole Dataset or Kaggle Pothole Detection dataset with 665 annotated images.
2. Optional: Roboflow IIT Madras pothole dataset if more data is needed.
3. Optional: RDD2022 only after the main pipeline works.
4. Optional: 20-30 self-captured Vietnam road images for demo/failure discussion.

Normalize every annotation to JSON:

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

Before training or evaluation, verify annotations visually by drawing ground-truth boxes.

## 6. Output Rules

Always save evidence, not just console logs.

Required folders:

```text
outputs/intermediate/
outputs/predictions/
outputs/parameter_sweep/
outputs/metrics/
models/
report/figures/
```

For a single-image pipeline run, save at least:

- resized image
- CLAHE image
- blurred image
- Canny edge map
- edge morphology result
- Nhánh A contours/boxes
- darkness/HSV map
- threshold mask
- segmentation morphology result
- Nhánh B contours/boxes
- merged candidate boxes
- final classifier boxes

## 7. Parameter Sweep Rules

Minimum required sweeps:

| Parameter | Values |
|---|---|
| Canny threshold | `(50,150)`, `(100,200)`, `(150,250)` |
| Adaptive threshold block size | `7`, `11`, `15` |
| SVM `C` or KNN `k` | SVM: `0.1`, `1`, `10` or KNN: `3`, `5`, `7` |

Each sweep must output:

```text
outputs/parameter_sweep/<param_name>/comparison_grid.png
outputs/parameter_sweep/<param_name>/metrics.csv
outputs/parameter_sweep/<param_name>/notes.md
```

`notes.md` must answer:

- What changed visually?
- What changed in Precision/Recall/F1/IoU?
- Which value is selected as default?
- Why?

## 8. Evaluation Rules

- Default IoU threshold: `0.5`.
- Use one-to-one matching between predictions and ground truth.
- TP: prediction matched to one ground-truth box.
- FP: prediction not matched.
- FN: ground-truth box not detected.
- Report per-image and mean metrics.
- Separate:
  - classifier-only metrics,
  - candidate generation metrics,
  - full pipeline metrics.

## 9. Reporting Rules

The report must be honest. If metrics are modest, explain why.

Must include:

- Dataset source and annotation format.
- Pipeline diagram.
- Intermediate images.
- Parameter sweep results.
- Baseline comparison.
- Classifier vs no-classifier comparison.
- Nhánh A vs Nhánh B vs merged comparison if time allows.
- Error analysis.

Expected failure cases:

- shadows
- oil stains
- manholes
- water patches
- road markings
- dark asphalt
- potholes too small or low contrast

## 10. Implementation Discipline

- Implement narrow, testable functions.
- Run small sample tests before full dataset runs.
- Prefer reproducible commands.
- Keep generated outputs out of code modules.
- Update `agent_rules/SESSION_STATE.md` before stopping a session.

