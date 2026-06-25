# Demo flow 15 phút

Mục tiêu demo: chứng minh pipeline chạy lại được, có ảnh trung gian, có metric định lượng, và nhóm hiểu vì sao kết quả còn hạn chế.

## 0:00-1:30 - Mở vấn đề và dữ liệu

Nói ngắn:

- Bài toán là phát hiện và định vị ổ gà bằng bounding box trên ảnh đường phố RGB.
- Dataset thật: Kaggle Pothole Detection, 665 ảnh, 1740 bounding boxes.
- Split chính thức: train 465, validation 100, test 100.
- Không dùng deep learning làm giải pháp chính; tập trung vào classical CV theo yêu cầu môn.

Mở file:

```text
data/splits/split_summary.json
report/report.md
```

## 1:30-4:00 - Giải thích pipeline

Mở phần phương pháp trong report:

```text
report/report.md#4-phuong-phap
```

Luồng nói:

```text
Ảnh đầu vào
→ Resize/CLAHE/Blur
→ Canny/Contour branch
→ Darkness/Adaptive Threshold branch
→ MSER + texture proposals
→ HOG/LBP/HSV features
→ SVM
→ NMS
→ IoU/Precision/Recall/F1
```

Nhấn mạnh 3 kỹ thuật chính:

- Ch. 3: Canny/Contour.
- Ch. 4: Adaptive Threshold segmentation.
- Ch. 5: HOG/LBP/HSV + SVM classification.

## 4:00-7:00 - Ảnh trung gian

Mở các hình:

```text
report/figures/good_metric_ch2_preprocessing_colorspace_grid.png
report/figures/good_metric_ch3_ch4_candidate_pipeline_grid.png
report/figures/good_metric_ch3_feature_extraction_grid.png
report/figures/hard_noisy_ch3_ch4_candidate_pipeline_grid.png
```

Luồng nói:

- Case tốt `potholes249.png`: ổ gà rõ, darkness map và biên đều hỗ trợ tốt.
- Case khó `potholes457.png`: nhiều vùng tối/ướt và nhiều ổ gà nhỏ, làm candidate generation nhiễu.
- Đây là lý do không thể chỉ nhìn một ảnh đẹp để kết luận.

Khi mở từng hình, nói theo mẫu "đã có gì - được gì - giới hạn gì":

| Hình | Đã có gì | Được gì | Giới hạn cần nói thẳng |
|---|---|---|---|
| `good_metric_ch2_preprocessing_colorspace_grid.png` | Resize, CLAHE, blur, grayscale, HSV, darkness map | Ổ gà rõ hơn sau tiền xử lý; darkness map hỗ trợ vùng tối | Đây là case thuận lợi, chưa đại diện toàn bộ dataset |
| `hard_noisy_ch2_preprocessing_colorspace_grid.png` | Nhiều vùng tối/ướt cũng nổi lên | Chứng minh tiền xử lý làm rõ cả tín hiệu lẫn nhiễu | Darkness map không hiểu vũng nước/bóng |
| `good_metric_ch3_ch4_candidate_pipeline_grid.png` | Canny, morphology, candidate, threshold, overlay GT/pred | Cho thấy candidate gần GT thì SVM/filter có thể tạo TP | Pipeline phụ thuộc mạnh vào candidate generation |
| `hard_noisy_ch3_ch4_candidate_pipeline_grid.png` | Biên và threshold mask rất dày/nhiễu | Dùng để giải thích vì sao recall thấp | Nhiều GT nhỏ không sinh được candidate tốt |
| `good_metric_ch3_feature_extraction_grid.png` | HOG/LBP/HSV trên patch | Giải thích SVM học biên, texture, màu/độ sáng | Feature thủ công không có ngữ nghĩa cấp cao |
| `hard_noisy_ch3_feature_extraction_grid.png` | Nền đường cũng có edge/texture mạnh | Giải thích hard-negative mining cần thiết | SVM vẫn dễ nhầm vùng giống ổ gà |
| `good_metric_roi_wet_grid.png` | Road ROI và wet/shadow mask | Cho thấy suppression có thể giảm FP mà vẫn giữ TP | Không phải ảnh nào ROI cũng đúng |
| `hard_noisy_roi_wet_grid.png` | Nhiều vùng ướt/tối bị đánh dấu | Giải thích vì sao wet/shadow giúp giảm FP | Suppression không tạo thêm TP nếu candidate đã bị bỏ sót |

Lệnh tái tạo hình:

```powershell
python scripts/generate_report_figures.py
```

## 7:00-10:00 - Kết quả định lượng và ablation

Mở:

```text
outputs/main_prediction/README.md
outputs/metrics/ablation_summary/ablation_summary.md
outputs/metrics/split_test_wet_shadow_filter/final_results.csv
```

Nói số liệu final:

```text
IoU=0.5:
TP=52, FP=85, FN=224
Precision=0.380, Recall=0.188, F1=0.252, mean IoU=0.281

IoU=0.3:
Precision=0.445, Recall=0.221, F1=0.295
```

Giải thích ablation:

- Baseline Canny/Contour rất yếu.
- SVM giảm FP nhưng làm mất nhiều TP nếu candidate không đủ tốt.
- MSER/texture cải thiện hơn merged contour.
- Recall profile tăng TP nhưng FP tăng, score filter 0.5 là trade-off cuối.

## 10:00-12:30 - Failure gallery

Mở:

```text
outputs/main_prediction/selected_examples/failure_gallery_grid.png
report/figures/failure_gallery/failure_gallery_grid.png
report/figures/failure_gallery/failure_gallery_notes.md
```

Nói theo 6 case:

- Success: box khớp tốt.
- Minor FP: bắt đúng nhưng có thêm box sai.
- Partial multi: ảnh nhiều ổ gà, bắt được một phần.
- Low recall: nhiều GT nhỏ bị bỏ sót.
- False positive: texture/bóng/vệt sáng gây box sai.
- False negative: không sinh được candidate tốt.

Kết luận kỹ thuật:

- Nút nghẽn lớn nhất là candidate generation.
- Classical CV phụ thuộc mạnh vào giả định vùng tối/biên/texture.

## 12:30-14:00 - Demo command nhanh

Không nên chạy lại toàn test split khi thuyết trình vì tốn thời gian. Chạy các lệnh nhẹ:

```powershell
python scripts/generate_report_figures.py
python scripts/generate_failure_gallery.py
python scripts/summarize_ablation.py
python scripts/setup_main_prediction.py
```

Nếu muốn chạy predict một ảnh:

```powershell
python main.py --mode predict --profile recall --image data/splits/test/images/potholes249.png --save_intermediate
```

Nếu muốn demo UI upload ảnh ngoài dataset:

```powershell
streamlit run ui_app.py
```

Trong UI nên chọn profile mặc định `Final tối ưu hiện tại: recall + score filter 0.5`. Nếu prediction quá nhiều box sai, tăng `Final score threshold`; nếu bỏ sót nhiều, giảm threshold hoặc tăng `Texture max proposals`.

Nếu cần chứng minh final metric tái lập được:

```powershell
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_wet_shadow_filter --prediction_dir outputs/predictions/split_test_wet_shadow_filter --iou_thresholds 0.5 0.3
```

## 14:00-15:00 - Kết luận và câu hỏi dự kiến

Kết luận:

- Đồ án đạt yêu cầu classical CV: dữ liệu thật, pipeline chạy lại được, ít nhất 3 kỹ thuật, ảnh trung gian, sweep tham số, metric định lượng.
- Chất lượng detection chưa cao, nhưng được phân tích trung thực bằng ablation và failure gallery.
- Nếu phát triển tiếp, ưu tiên cải thiện candidate generation hoặc dùng YOLO/deep learning như hướng mở rộng, không phải giải pháp chính trong phạm vi đồ án.

Câu hỏi dễ gặp:

| Câu hỏi | Ý trả lời |
|---|---|
| Vì sao metric thấp? | Ảnh thật có nhiều ổ gà nhỏ, mặt đường nhiễu, vùng tối/ướt giống pothole; classical CV phụ thuộc giả định thủ công. |
| Vì sao vẫn đạt yêu cầu? | Spec đánh giá chất lượng lập luận, pipeline, ảnh trung gian, sweep và metric, không yêu cầu đạt mAP cao như deep learning. |
| Bước nào quan trọng nhất? | Candidate generation; nếu không sinh box gần GT thì SVM không thể sửa. |
| Vì sao thêm IoU=0.3? | IoU=0.5 là chính; IoU=0.3 dùng để phân tích các prediction gần đúng nhưng box chưa khít. |
| Cải thiện tiếp thế nào? | Thêm ROI road segmentation, multi-scale proposal tốt hơn, texture descriptor mạnh hơn như GLCM/Gabor, hoặc deep learning để so sánh mở rộng. |
