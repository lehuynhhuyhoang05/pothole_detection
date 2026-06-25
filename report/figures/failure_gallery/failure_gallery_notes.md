# Failure gallery cases

| Case | Image | TP | FP | FN | Precision | Recall | F1 | mean IoU | Note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| success | `potholes249.png` | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.923 | Success: one clear pothole, tight box |
| minor_fp | `potholes408.png` | 1 | 1 | 0 | 0.500 | 1.000 | 0.667 | 0.979 | Mostly correct: one TP plus one FP |
| partial_multi | `potholes468.png` | 4 | 1 | 4 | 0.800 | 0.500 | 0.615 | 0.729 | Partial multi-object detection |
| low_recall | `potholes520.png` | 4 | 1 | 15 | 0.800 | 0.211 | 0.333 | 0.711 | Low recall: many potholes missed |
| false_positive | `potholes662.png` | 0 | 6 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | False-positive dominant case |
| false_negative | `potholes120.png` | 0 | 0 | 3 | 0.000 | 0.000 | 0.000 | 0.000 | False negative: all GT missed |
