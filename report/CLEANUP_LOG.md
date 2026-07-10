# Cleanup log

Ngày dọn: 2026-06-24

Mục tiêu: giảm rác và file lặp sau nhiều lần thử nghiệm, nhưng vẫn giữ lại metric, ảnh minh chứng và artifact cần thiết để chứng minh quá trình train/tuning.

## Đã giữ lại

### Dữ liệu

- `data/raw/`: dữ liệu raw đã chuẩn hóa từ Kaggle, gồm ảnh, Pascal VOC XML và JSON annotation.
- `data/splits/`: train/validation/test split chính thức.
- `data/sample/`: sample nhỏ để demo nhanh.
- `data/processed/dataset_summary.json`.
- `data/splits/split_summary.json`.

### Model

- `models/pothole_classifier.pkl`: model SVM final đang dùng.

### Metric và bằng chứng tuning

- `outputs/metrics/`: giữ CSV metric của các lần train/evaluate/tune.
- `outputs/metrics/ablation_summary/`: bảng ablation tổng hợp.
- `outputs/parameter_sweep/`: giữ `metrics.csv`, `notes.md`, `comparison_grid.png` và per-image CSV.
- `outputs/predictions/split_test_wet_shadow_filter/`: giữ full prediction/overlay của final test run mới.
- `outputs/predictions/split_test_final_geometry_filter/`: giữ run geometry filter cũ để chứng minh quá trình tune.
- `outputs/predictions/split_test_recall_score05_pipeline/`: giữ run recall + score filter cũ để chứng minh quá trình tune.
- `outputs/main_prediction/`: output chính nhẹ cho demo/báo cáo, gồm metric final và selected examples.

### Hình dùng cho báo cáo

- `report/figures/good_metric_*.png`: case tốt.
- `report/figures/hard_noisy_*.png`: case khó/nhiễu.
- `report/figures/*_grid.png`: sweep grids và final examples.
- `report/figures/failure_gallery/`: success/partial/FP/FN gallery.

### Tài liệu hỗ trợ

- `report/report.md`.
- `report/BAO_CAO_OUTLINE.md`.
- `report/DEMO_FLOW_15_MIN.md`.
- `report/DELIVERABLE_CHECKLIST.md`.
- `notebooks/experiment_lab_report.ipynb`.
- `README.md`.

## Đã xóa

### Cache/rác build

- `__pycache__/`.
- `src/__pycache__/`.
- `scripts/__pycache__/`.

### Dataset duplicate

- `downloads/archive.zip`.
- `downloads/extracted/`.
- `downloads/` nếu rỗng.

Lý do: dataset đã được ingest vào `data/raw/`, `data/sample/` và `data/splits/`.

### Model checkpoint trong sweep

- `outputs/parameter_sweep/svm_c/models/`.
- `outputs/parameter_sweep/svm_c_split/models/`.
- `outputs/parameter_sweep/svm_c_split_c10/models/`.

Lý do: các model này rất nặng và chỉ là checkpoint trung gian. Metric, notes và comparison grid của sweep vẫn được giữ.

### Overlay/prediction phụ

- Overlay trong `outputs/metrics/experiments/**/overlays/`.
- Overlay trong `outputs/metrics/ablation_test/**/overlays/`.
- Prediction folders phụ trong `outputs/predictions/`:
  - `balanced_mser2/`
  - `precision_mser1/`
  - `split_test_balanced_no_texture/`
  - `split_test_balanced_texture/`
  - `split_test_precision_texture/`
  - `split_test_recall_texture/`
  - `split_val_balanced_no_texture/`
  - `split_val_balanced_texture/`
  - `split_val_precision_texture/`
  - `split_val_recall_texture/`

Lý do: các folder này chiếm dung lượng lớn và có thể tái tạo bằng lệnh trong README. Metric CSV của chúng vẫn được giữ để chứng minh quá trình sửa/tune.

### Hình trung gian cũ bị thay thế

- `report/figures/ch2_preprocessing_colorspace_grid.png`.
- `report/figures/ch3_ch4_candidate_pipeline_grid.png`.
- `report/figures/ch3_feature_extraction_grid.png`.

Lý do: đây là bộ hình cũ chỉ dùng một case khó. Report hiện dùng cặp case mới `good_metric_*` và `hard_noisy_*`.

### Synthetic smoke output

- `outputs/intermediate/smoke_pothole/`.

Lý do: chỉ là smoke test synthetic, không dùng trong báo cáo final.

## Trạng thái sau dọn

- `outputs/` giảm từ khoảng 1.4GB xuống khoảng 153MB.
- `downloads/` đã xóa vì dữ liệu duplicate.
- Vẫn giữ đủ dữ liệu, model final, metric, parameter sweep, ablation, final predictions, report figures và notebook.

## Lệnh kiểm tra nên chạy sau khi dọn

```powershell
python -B -c "import json; json.load(open('notebooks/experiment_lab_report.ipynb', encoding='utf-8')); print('notebook json ok')"
python -B scripts/summarize_ablation.py
python -B scripts/generate_failure_gallery.py
python -B scripts/setup_main_prediction.py
```

---

## Cập nhật rà soát ngày 2026-07-10

Mục tiêu: rà lại source code trước khi chuẩn bị vấn đáp và bổ sung tài liệu ôn bảo vệ cho nhóm trưởng.

Đã thực hiện:

- Chạy `python -m compileall src scripts main.py ui_app.py`: source và script compile được.
- Chạy `python main.py --help`: CLI chính hoạt động.
- Chạy `python scripts/prepare_dataset.py --help`: script chuẩn bị dữ liệu hoạt động.
- Parse `notebooks/experiment_lab_report.ipynb` bằng `json.loads`: notebook là JSON hợp lệ.
- Smoke test backend UI qua `src.ui_runtime.run_ui_prediction`: chạy được trên ảnh test và trả về prediction box.
- Rà source/report bằng `rg` để tìm dấu xung đột merge và ghi chú sửa lỗi khẩn cấp: không còn phát hiện trong source chính.
- Dọn lại các thư mục cache Python phát sinh sau compile/smoke test.

Chỉnh sửa nhỏ:

- Bổ sung `external_recall` vào lựa chọn `--profile` của `main.py` để CLI thống nhất với UI/runtime profile.
- Tạo lại `report/DEFENSE_NOTES_NHOM_TRUONG.md` vì README/checklist đã tham chiếu file này nhưng file chưa tồn tại trong workspace.
- Ghi rõ TV1 là Lê Huỳnh Huy Hoàng trong report/form/checklist/guide.
