# Deliverable Checklist - Pothole Detection Classical CV

File này dùng để kiểm tra lần cuối trước khi nộp và trước khi demo.

## 1. Đối chiếu yêu cầu trong `Computer_Vision_25.md`

| Yêu cầu | Trạng thái | Minh chứng |
|---|---|---|
| Vấn đề thực tế, có động lực rõ ràng | Đạt | `report/report.md` mục 1 |
| Phát biểu mục tiêu/giả thuyết/tiêu chí thành công | Đạt | `report/report.md` mục 1.3 |
| Dataset thật, không phải dữ liệu tổng hợp | Đạt | Kaggle Pothole Detection, 665 ảnh |
| Có ít nhất 3 kỹ thuật CV | Đạt | CLAHE/blur, Canny/Contour, Adaptive Threshold, HOG/LBP/HSV + SVM |
| Ít nhất 2 kỹ thuật thuộc Ch.3/4/5 | Đạt | Canny/Contour, segmentation, SVM classification |
| Pipeline chạy lại được | Đạt | `README.md`, `main.py`, scripts |
| Ảnh trung gian sau bước chính | Đạt | `report/figures/*grid.png`, note chi tiết trong `report/report.md` |
| Parameter sweep ít nhất 3 giá trị | Đạt | Canny, adaptive threshold, SVM C |
| Metric định lượng | Đạt | IoU, Precision, Recall, F1 |
| Related work ít nhất 3 nguồn | Đạt | `report/report.md` mục 2 và tài liệu tham khảo |
| Phân công cá nhân rõ ràng | Đạt | Bảng phân công trong `report/report.md` |
| Demo 15 phút | Đạt | `report/DEMO_FLOW_15_MIN.md`, `ui_app.py` |

## 2. File cần giữ khi nộp

| Nhóm | File/thư mục |
|---|---|
| Source chính | `main.py`, `src/`, `scripts/`, `ui_app.py` |
| Cấu hình | `config.yaml`, `requirements.txt` |
| Model | `models/pothole_classifier.pkl` |
| Dataset mẫu/split | `data/sample/`, `data/splits/`, `data/processed/dataset_summary.json` |
| Output chính | `outputs/main_prediction/` |
| Metric | `outputs/metrics/split_test_wet_shadow_filter/`, `outputs/metrics/ablation_summary/`, `outputs/parameter_sweep/` |
| Hình báo cáo | `report/figures/` |
| Báo cáo | `report/report.md`, `report/FORM_BAO_CAO_CHUAN.md`, `report/BAO_CAO_OUTLINE.md` |
| Notebook | `notebooks/experiment_lab_report.ipynb` |
| Demo/phản biện | `report/DEMO_FLOW_15_MIN.md`, `report/DEFENSE_NOTES_NHOM_TRUONG.md` |

## 3. Những thứ nên bỏ hoặc không nhấn mạnh

| Mục | Cách xử lý | Lý do |
|---|---|---|
| Ảnh upload ngoài dataset cho demo chính | Không dùng mở đầu demo; chỉ dùng sau khi đã trình bày ảnh có ground truth | Ảnh ngoài lệch phân phối dễ detect xấu |
| Profile `external_recall` | Chỉ nói là chế độ thử robustness, không dùng làm metric final | Profile này tăng recall trực quan nhưng FP cao |
| Metric trên 30 ảnh sample | Chỉ nhắc là prototype/debug | Final phải dựa trên test split 100 ảnh |
| Road ROI | Trình bày như ablation/tùy chọn, không nói là final | Full test cho thấy ROI làm mất TP nhiều hơn lợi ích FP |
| Claim "độ chính xác cao" | Không dùng | Metric final còn thấp; nên nói trung thực về giới hạn |

## 4. Những điểm đã bổ sung để tăng điểm báo cáo

- Bổ sung note chi tiết cho từng ảnh trung gian trong `report/report.md`: mỗi hình có phần "đã có gì", "ý nghĩa kỹ thuật", "kết luận rút ra".
- Bổ sung demo flow giải thích ảnh trung gian theo mẫu "đã có gì - được gì - giới hạn gì".
- Phân công lại để nhóm trưởng nắm phần trọng điểm: pipeline, SVM, metric, ablation, demo, phản biện.
- Thêm `report/DEFENSE_NOTES_NHOM_TRUONG.md` để Lê Huỳnh Huy Hoàng chuẩn bị Q&A phần nhóm trưởng.
- UI có demo ảnh có ground truth, overlay GT/pred và metric từng ảnh.
- UI có profile `external_recall` cho ảnh ngoài dataset nhưng có cảnh báo trade-off.

## 5. Việc còn phải điền thủ công

- `[Điền lớp]`
- `[Điền tên giảng viên]`
- `[Điền nhóm]`
- `[Điền danh sách thành viên]`
- `[Tên thành viên 2]`, `[Tên thành viên 3]`, `[Tên thành viên 4]`

## 6. Lệnh kiểm tra nhanh trước khi nộp

```powershell
python -m compileall src scripts main.py ui_app.py
python scripts/setup_main_prediction.py
python scripts/generate_report_figures.py
python scripts/generate_failure_gallery.py
```

Chạy UI:

```powershell
streamlit run ui_app.py
```

Evaluate final nếu cần tái lập metric:

```powershell
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_wet_shadow_filter --prediction_dir outputs/predictions/split_test_wet_shadow_filter --iou_thresholds 0.5 0.3
```

## 7. Thứ tự demo khuyến nghị

1. `potholes249`: case tốt, có GT/pred rõ.
2. `potholes468`: nhiều ổ gà, bắt được một phần.
3. `potholes662` hoặc `potholes457`: failure case để giải thích giới hạn.
4. Ảnh upload ngoài dataset: chỉ dùng sau cùng, chuyển profile `external_recall` nếu muốn tăng số box.
