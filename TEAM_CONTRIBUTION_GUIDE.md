# Team Contribution Guide

Mục tiêu của file này là chia phần code rõ ràng để từng thành viên có thể tự commit/push bằng tài khoản GitHub của mình. Không nên fake author hoặc commit thay người khác.

## Nguyên tắc

- Mỗi người làm trên branch riêng.
- Mỗi người chỉ sửa phần được giao, tránh đè code của người khác.
- Commit message phải nêu rõ phần mình làm.
- Trước khi push, chạy lệnh kiểm tra tối thiểu.

Remote repo:

```text
https://github.com/lehuynhhuyhoang05/pothole_detection.git
```

## TV1 - Lê Huỳnh Huy Hoàng, nhóm trưởng

Phụ trách:

- Pipeline tổng thể.
- SVM/HOG/LBP/HSV.
- Metric, ablation, UI demo.
- Report và phản biện.

File chính:

```text
main.py
src/pipeline.py
src/classification.py
src/data_sampling.py
src/evaluation.py
src/runtime_profiles.py
ui_app.py
report/report.md
report/DEFENSE_NOTES_NHOM_TRUONG.md
```

Branch gợi ý:

```powershell
git checkout -b leader-final-integration
```

Commit gợi ý:

```powershell
git add main.py src/pipeline.py src/classification.py src/data_sampling.py src/evaluation.py src/runtime_profiles.py ui_app.py report/report.md report/DEFENSE_NOTES_NHOM_TRUONG.md
git commit -m "Integrate final pipeline, metrics, UI demo and report"
git push -u origin leader-final-integration
```

## TV2 - Dữ liệu và tiền xử lý

Phụ trách:

- Chuẩn bị dataset.
- Convert annotation.
- Split train/val/test.
- Resize, CLAHE, Gaussian blur.
- Giải thích ảnh trung gian Ch.2.

File chính:

```text
scripts/prepare_dataset.py
scripts/convert_annotations.py
scripts/create_dataset_split.py
src/preprocessing.py
data/README.md
report/figures/case_selection_notes.md
```

Branch gợi ý:

```powershell
git checkout -b tv2-data-preprocessing
```

Việc nên làm trước khi commit:

- Đọc và thêm/chỉnh comment trong `src/preprocessing.py`.
- Kiểm tra lệnh help của script:

```powershell
python scripts/prepare_dataset.py --help
python scripts/convert_annotations.py --help
python scripts/create_dataset_split.py --help
```

Commit gợi ý:

```powershell
git add scripts/prepare_dataset.py scripts/convert_annotations.py scripts/create_dataset_split.py src/preprocessing.py data/README.md report/figures/case_selection_notes.md
git commit -m "Document dataset preparation and preprocessing pipeline"
git push -u origin tv2-data-preprocessing
```

## TV3 - Canny, contour, MSER và texture proposal

Phụ trách:

- Canny edge detection.
- Morphology và contour filtering.
- MSER proposal.
- Texture/edge-density proposal.
- Sweep Canny.

File chính:

```text
src/edge_detection.py
src/contour_detection.py
src/detector.py
src/parameter_sweep.py
scripts/summarize_ablation.py
```

Branch gợi ý:

```powershell
git checkout -b tv3-edge-contour-proposals
```

Việc nên làm trước khi commit:

- Đọc comment trong `src/detector.py`.
- Nếu muốn chứng minh chạy được, chạy:

```powershell
python main.py --mode sweep --sweep canny --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations
```

Commit gợi ý:

```powershell
git add src/edge_detection.py src/contour_detection.py src/detector.py src/parameter_sweep.py scripts/summarize_ablation.py
git commit -m "Improve edge contour and proposal generation modules"
git push -u origin tv3-edge-contour-proposals
```

## TV4 - Segmentation, ROI, wet/shadow và failure analysis

Phụ trách:

- Darkness map.
- Adaptive threshold.
- Road surface ROI.
- Wet/shadow suppression.
- Failure gallery.

File chính:

```text
src/segmentation.py
src/road_filter.py
scripts/generate_failure_gallery.py
report/figures/failure_gallery/failure_gallery_notes.md
report/DEMO_FLOW_15_MIN.md
```

Branch gợi ý:

```powershell
git checkout -b tv4-segmentation-failure-analysis
```

Việc nên làm trước khi commit:

- Đọc comment trong `src/segmentation.py` và `src/road_filter.py`.
- Nếu muốn chứng minh chạy được:

```powershell
python main.py --mode sweep --sweep adaptive --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations
python scripts/generate_failure_gallery.py
```

Commit gợi ý:

```powershell
git add src/segmentation.py src/road_filter.py scripts/generate_failure_gallery.py report/figures/failure_gallery/failure_gallery_notes.md report/DEMO_FLOW_15_MIN.md
git commit -m "Document segmentation ROI suppression and failure analysis"
git push -u origin tv4-segmentation-failure-analysis
```

## Quy trình cho từng thành viên

1. Clone repo:

```powershell
git clone https://github.com/lehuynhhuyhoang05/pothole_detection.git
cd pothole_detection
```

2. Tạo branch riêng:

```powershell
git checkout -b ten-branch-cua-minh
```

3. Sửa đúng file được giao.

4. Kiểm tra:

```powershell
python -m compileall src scripts main.py ui_app.py
```

5. Commit và push:

```powershell
git add <file-cua-minh>
git commit -m "Mo ta phan minh lam"
git push -u origin ten-branch-cua-minh
```

6. Tạo Pull Request trên GitHub vào branch `main`.

## Lưu ý khi chứng minh đóng góp

- GitHub sẽ ghi nhận contributor theo tài khoản đã push commit.
- Không copy toàn bộ code rồi commit lại một lần vì dễ bị xem là đóng góp hình thức.
- Mỗi bạn nên có ít nhất một commit nhỏ nhưng thật: thêm comment, sửa README phần mình, hoặc chỉnh script/module đúng nhiệm vụ.
