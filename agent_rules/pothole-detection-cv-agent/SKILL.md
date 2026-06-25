---
name: pothole-detection-cv-agent
description: Use when implementing, reviewing, planning, or continuing the pothole detection computer vision project based on pothole_detection_spec_1.md. This skill keeps Codex aligned with the classical CV pipeline, required techniques, parameter sweeps, evidence outputs, session memory, deliverables, and Vietnamese project/report expectations.
---

# Pothole Detection CV Agent

## Source Of Truth

Use `pothole_detection_spec_1.md` as the project source of truth. If any request conflicts with that file, follow the spec unless the user explicitly updates the requirement.

Before implementing a non-trivial change, inspect the relevant section of the spec and the current code/files. Do not rely on memory alone.

## Non-Negotiable Requirements

- Keep the project as a classical image processing / computer vision pipeline. Do not use deep learning as the only solution.
- Use at least 3 main techniques:
  - Edge/feature detection: Canny + morphology + contour candidate generation.
  - Independent segmentation: darkness map / HSV / Otsu / adaptive threshold, not using Canny output.
  - Recognition/classification: trained SVM or KNN on HOG/LBP/color features.
- Treat CLAHE, resize, blur, and basic preprocessing as preprocessing only, not as one of the 3 main techniques.
- Save intermediate images after every major stage.
- Compute quantitative metrics: Precision, Recall, F1, IoU, and mean IoU where applicable.
- Run required parameter sweeps with real evidence:
  - Canny threshold: at least 3 values.
  - Adaptive threshold / segmentation parameter: at least 3 values.
  - Classifier parameter: at least 3 values.
- For each required sweep, produce:
  - `comparison_grid.png`
  - `metrics.csv`
  - `notes.md`
- Build real classifier training data with positive patches and negative patches. Negative patches must include hard negatives where possible.

## Implementation Order

Follow this order unless the user explicitly reprioritizes:

1. Repository scaffold and configuration.
2. Dataset ingestion and annotation conversion to the project JSON format.
3. Visualization of ground-truth boxes to verify data correctness.
4. Preprocessing, edge branch, segmentation branch, contour filtering, and box merging.
5. Evaluation utilities and baseline metrics.
6. Positive/negative patch extraction and feature extraction.
7. SVM/KNN training, saving, loading, and classifier metrics.
8. Full pipeline prediction and final evaluation.
9. Parameter sweeps and experiment outputs.
10. README, notebook/report artifacts, and demo script.

## Code Rules

- Prefer small modules matching the spec:
  - `src/preprocessing.py`
  - `src/edge_detection.py`
  - `src/segmentation.py`
  - `src/contour_detection.py`
  - `src/data_sampling.py`
  - `src/classification.py`
  - `src/evaluation.py`
  - `src/visualization.py`
  - `src/parameter_sweep.py`
  - `main.py`
- Keep functions callable independently so intermediate outputs and parameter sweeps are easy to generate.
- Keep annotation format normalized as:
  - `image_id`
  - `width`
  - `height`
  - `boxes: [{x_min, y_min, x_max, y_max, label}]`
- Use deterministic splits and random seeds where possible.
- Avoid hardcoded absolute paths. Use `config.yaml` and CLI arguments.
- Keep output folders stable:
  - `outputs/intermediate/`
  - `outputs/predictions/`
  - `outputs/parameter_sweep/`
  - `outputs/metrics/`

## Evaluation Rules

- Match predictions to ground truth by IoU threshold, default `0.5`.
- Count unmatched predictions as FP and unmatched ground-truth boxes as FN.
- Report per-image metrics and an average/summary row.
- Keep classifier metrics separate from full detection pipeline metrics.
- When results are weak, do not hide them. Add failure analysis for shadows, oil stains, manholes, road markings, dark asphalt, and small potholes.

## Parameter Sweep Rules

For each parameter:

1. Keep all other parameters fixed.
2. Use the same representative image(s) for visual comparison.
3. Run the full test set for metric comparison.
4. Save side-by-side image grid.
5. Save metric table as CSV.
6. Write notes explaining:
   - how the image changed,
   - how Precision/Recall/F1/IoU changed,
   - which value becomes the default,
   - why that default was chosen.

## Session Continuity

At the start of each work session, read:

- `agent_rules/SESSION_STATE.md`
- `agent_rules/IMPLEMENTATION_PLAN.md`
- latest relevant code or output files.

At the end of each work session, update `agent_rules/SESSION_STATE.md` with completed work, current blockers, next actions, important commands, and changed files.

