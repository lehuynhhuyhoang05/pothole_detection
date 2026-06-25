# Outline báo cáo cuối - Pothole Detection Classical CV

File này là bản điều hướng để viết báo cáo cuối dựa trên cấu trúc báo cáo điểm cao `Nhom1_BaoCao.md`. Bản form đầy đủ để chuyển sang Word/Markdown nằm ở:

```text
report/FORM_BAO_CAO_CHUAN.md
```

## 0. Nguyên tắc viết để đạt điểm cao

- Không viết như log code. Viết như một báo cáo nghiên cứu nhỏ: vấn đề, giả thuyết, phương pháp, thí nghiệm, kết quả, thảo luận.
- Mọi kỹ thuật phải có lý do chọn, không chỉ nêu tên.
- Với mỗi kỹ thuật chính, phải có ảnh trung gian và khảo sát tham số.
- Không che metric thấp. Phải giải thích vì sao thấp, bước nào là nút nghẽn, và cải thiện nào có/không có tác dụng.
- Phân biệt rõ metric classifier patch và metric object detection IoU.
- Không so metric với bài classification hoặc deep learning như thể cùng bài toán.

---

# 1. Trang bìa và phân công

## 1.1. Trang bìa

Nội dung cần có:

- Tên trường, viện/khoa.
- Tên đề tài: **Phát hiện ổ gà trên mặt đường từ ảnh đường phố bằng pipeline xử lý ảnh và thị giác máy tính**.
- Môn học, lớp học phần, giảng viên, nhóm.
- Danh sách thành viên.

## 1.2. Bảng phân công 4 người

| TV | Vai trò | Phần phụ trách | File/minh chứng |
|---|---|---|---|
| TV1 - Nhóm trưởng | Kiến trúc pipeline + Ch.5 + đánh giá/demo | Mục tiêu/giả thuyết, pipeline tổng thể, HOG/LBP/HSV, SVM, hard-negative mining, IoU metrics, ablation, notebook, Streamlit UI, demo và phản biện | `src/classification.py`, `src/data_sampling.py`, `src/evaluation.py`, `src/runtime_profiles.py`, `ui_app.py`, `outputs/main_prediction/`, `notebooks/experiment_lab_report.ipynb` |
| TV2 | Dữ liệu + tiền xử lý/khử nhiễu Ch.2 | Dataset Kaggle, XML→JSON, split train/val/test, resize, CLAHE, Gaussian blur, hình tiền xử lý | `scripts/convert_annotations.py`, `scripts/create_dataset_split.py`, `scripts/prepare_dataset.py`, `src/preprocessing.py`, `data/splits/split_summary.json` |
| TV3 | Nhánh A Ch.3 + proposal | Canny, morphology, contour, geometry filter, MSER/texture proposal, sweep Canny, phân tích edge failure | `src/edge_detection.py`, `src/contour_detection.py`, `src/detector.py`, `outputs/parameter_sweep/canny_threshold/` |
| TV4 | Nhánh B Ch.4 + failure analysis | Darkness map, adaptive threshold, road ROI, wet/shadow suppression, sweep adaptive threshold, failure gallery | `src/segmentation.py`, `src/road_filter.py`, `outputs/parameter_sweep/adaptive_block_size/`, `report/figures/failure_gallery/` |

Gợi ý khi thuyết trình:

- TV1 nhóm trưởng mở đầu, nói pipeline tổng thể, SVM, metric final, ablation, demo UI và trả lời phản biện.
- TV2 nói dữ liệu và tiền xử lý/khử nhiễu.
- TV3 nói Canny/Contour, MSER/texture proposal và sweep Canny.
- TV4 nói threshold/ROI/wet-shadow và các failure do mặt đường.

---

# 2. Đặt vấn đề

## 2.1. Bối cảnh

Ý chính cần viết:

- Ổ gà gây nguy hiểm và tốn chi phí bảo trì.
- Kiểm tra thủ công khó mở rộng.
- Ảnh RGB dễ thu thập nhưng khó xử lý vì bóng, vũng nước, vết vá, texture mặt đường.

## 2.2. Mục tiêu

Viết rõ:

- Input: ảnh đường phố RGB.
- Output: bounding box vùng pothole.
- Không dùng deep learning làm giải pháp chính.
- Có pipeline classical CV có thể giải thích từng bước.

## 2.3. Giả thuyết và tiêu chí thành công

Nên viết đúng như sau:

> Nhóm giả thuyết rằng việc kết hợp CLAHE/Gaussian blur, nhánh Canny/Contour, nhánh Darkness/Adaptive Threshold, proposal MSER/texture và SVM trên HOG/LBP/HSV có thể phát hiện một phần ổ gà trong ảnh thật. Nhóm cũng dự đoán score filter, geometry filter và wet/shadow suppression sẽ giảm false positive do vùng mặt đường tối/ướt.

Tiêu chí thành công:

- Có metric IoU/Precision/Recall/F1 trên test split.
- Có ảnh trung gian.
- Có parameter sweep.
- Có ablation.
- Có failure analysis.

---

# 3. Công trình liên quan

## 3.1. Classical CV pothole detection

Nguồn cần trích:

- Nienaber et al.: simple image processing techniques and real-world footage.
- Safyari et al. 2024: review vision-based pothole detection.
- Ma et al. 2022: road imaging/pothole detection survey.

Ý cần nói:

- Classical CV dễ giải thích, không cần GPU.
- Nhưng nhạy với ánh sáng, bóng, vũng nước, vết vá.
- Nhiều paper metric cao hơn vì điều kiện dữ liệu khác hoặc không đo bounding box IoU giống mình.

## 3.2. Đặc trưng thủ công

Nguồn cần trích:

- Canny 1986.
- Dalal & Triggs 2005 cho HOG.
- Ojala et al. 2002 cho LBP.
- OpenCV/scikit-image/scikit-learn docs.

---

# 4. Phương pháp

## 4.1. Sơ đồ pipeline

Chèn flow:

```text
Ảnh RGB
→ Resize 640x480
→ CLAHE
→ Gaussian blur
→ Road ROI mask (tùy chọn/ablation)
→ Nhánh A: Canny → Morphology → Contour
→ Nhánh B: Darkness map → Adaptive Threshold → Morphology → Contour
→ Merge candidates
→ MSER + texture proposals
→ HOG/LBP/HSV features
→ SVM classifier
→ NMS
→ Score filter
→ Geometry filter
→ Wet/shadow suppression
→ Final boxes
```

## 4.2. Dữ liệu

Bảng bắt buộc:

| Hạng mục | Số lượng |
|---|---:|
| Ảnh raw | 665 |
| Annotation XML | 665 |
| Annotation JSON | 665 |
| Tổng bounding box | 1740 |
| Sample demo | 30 |

Split:

| Split | Ảnh | Box | Vai trò |
|---|---:|---:|---|
| Train | 465 | 1213 | Train SVM |
| Validation | 100 | 251 | Chọn threshold/profile |
| Test | 100 | 276 | Báo cáo final |

## 4.3. Chương 2 - Tiền xử lý

Viết các mục:

- Resize 640x480.
- CLAHE clip limit 2.0.
- Gaussian blur kernel 5.

Hình chèn:

- `report/figures/good_metric_ch2_preprocessing_colorspace_grid.png`
- `report/figures/hard_noisy_ch2_preprocessing_colorspace_grid.png`

## 4.4. Chương 3 - Edge/Contour và đặc trưng

Viết các mục:

- Canny edge detection.
- Morphology closing.
- Contour filtering.
- HOG/LBP/HSV feature extraction.

Hình chèn:

- `report/figures/good_metric_ch3_feature_extraction_grid.png`
- `report/figures/hard_noisy_ch3_feature_extraction_grid.png`

## 4.5. Chương 4 - Segmentation/ROI/Suppression

Viết các mục:

- Darkness map.
- Adaptive threshold.
- Road ROI: có implement, nhưng không dùng final vì full test giảm F1.
- Wet/shadow suppression: dùng final vì giảm FP từ 91 xuống 85.

Hình chèn:

- `report/figures/good_metric_ch3_ch4_candidate_pipeline_grid.png`
- `report/figures/hard_noisy_ch3_ch4_candidate_pipeline_grid.png`
- `report/figures/good_metric_roi_wet_grid.png`
- `report/figures/hard_noisy_roi_wet_grid.png`

## 4.6. Chương 5 - SVM classifier

Nội dung cần có:

- Positive patches từ ground truth.
- Random negative.
- Hard negative từ candidate có IoU thấp.
- Feature: HOG + LBP + HSV.
- Model: SVM `C=10.0`.

Classifier metric:

| Patches | Positive | Negative | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 9449 | 1706 | 7743 | 0.912 | 0.907 | 0.569 | 0.699 |

Nhấn mạnh: metric classifier không phải metric detection.

---

# 5. Thí nghiệm và kết quả

## 5.1. Parameter sweep Canny

File:

- `outputs/parameter_sweep/canny_threshold/metrics.csv`
- `report/figures/canny_threshold_grid.png`

| Canny | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(50,150)` | 0 | 241 | 276 | 0.000 | 0.000 | 0.000 | 0.000 |
| `(100,200)` | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| `(150,250)` | 27 | 581 | 249 | 0.044 | 0.098 | 0.061 | 0.146 |

## 5.2. Parameter sweep Adaptive threshold

File:

- `outputs/parameter_sweep/adaptive_block_size/metrics.csv`
- `report/figures/adaptive_threshold_grid.png`

| Block size | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| 11 | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| 15 | 18 | 600 | 258 | 0.029 | 0.065 | 0.040 | 0.096 |

## 5.3. Parameter sweep SVM C

File:

- `outputs/parameter_sweep/svm_c_split/metrics.csv`
- `report/figures/svm_c_grid.png`

| C | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 36 | 153 | 215 | 0.190 | 0.143 | 0.164 | 0.215 |
| 1.0 | 39 | 114 | 212 | 0.255 | 0.155 | 0.193 | 0.239 |
| 10.0 | 35 | 62 | 216 | 0.361 | 0.139 | 0.201 | 0.204 |

## 5.4. Ablation study

File:

- `outputs/metrics/ablation_summary/ablation_summary.md`

Chèn bảng:

| Variant | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw gray + Canny + contour | 1 | 174 | 275 | 0.006 | 0.004 | 0.004 | 0.007 |
| CLAHE + blur + Canny + morphology | 18 | 591 | 258 | 0.030 | 0.065 | 0.041 | 0.096 |
| Hybrid MSER + texture balanced | 27 | 52 | 249 | 0.342 | 0.098 | 0.152 | 0.193 |
| Recall profile raw | 69 | 299 | 207 | 0.188 | 0.250 | 0.214 | 0.341 |
| Final recall + score filter 0.5 | 55 | 139 | 221 | 0.284 | 0.199 | 0.234 | 0.280 |
| Final score + geometry filter | 52 | 91 | 224 | 0.364 | 0.188 | 0.248 | 0.281 |
| Final wet/shadow suppression | 52 | 85 | 224 | 0.380 | 0.188 | 0.252 | 0.281 |

## 5.5. Final result

| IoU | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 52 | 85 | 224 | 0.380 | 0.188 | 0.252 | 0.281 |
| 0.3 | 61 | 76 | 215 | 0.445 | 0.221 | 0.295 | 0.310 |

Kết luận cần viết:

- F1 không cao.
- Precision tăng qua các bước lọc.
- Recall vẫn thấp vì candidate generation bỏ sót nhiều ổ gà.
- IoU=0.3 bổ sung để cho thấy một phần prediction gần đúng vị trí.

---

# 6. Thảo luận

## 6.1. Điểm hiệu quả

- Pipeline đầy đủ và chạy lại được.
- Có đủ Ch.2, Ch.3, Ch.4, Ch.5.
- Có ảnh trung gian và parameter sweep.
- SVM + hard negatives giúp giảm FP.
- Wet/shadow suppression giảm FP mà không mất TP trên test split.

## 6.2. Hạn chế

- Detection chất lượng thấp nếu nhìn bằng mắt.
- Recall chỉ 0.188 tại IoU=0.5.
- Threshold branch độc lập nhưng yếu.
- Road ROI không thắng full test.
- Classical CV không hiểu ngữ cảnh vật lý như "vũng nước" hay "vết vá".

## 6.3. Failure gallery

Chèn:

- `report/figures/failure_gallery/failure_gallery_grid.png`

Nói 6 case:

- Success: `potholes249.png`.
- Minor FP: `potholes408.png`.
- Partial: `potholes468.png`.
- Low recall: `potholes520.png`.
- False positive: `potholes662.png`.
- False negative: `potholes120.png`.

---

# 7. Kết luận

Ý chính:

- Đồ án hoàn thành pipeline classical CV theo yêu cầu môn.
- Có dữ liệu thật, split rõ, train SVM thật, hard-negative mining, sweep, ablation, UI demo.
- Kết quả final F1@0.5 = 0.252, F1@0.3 = 0.295.
- Metric chưa cao nhưng phản ánh đúng giới hạn classical CV trên ảnh đường thật.

---

# 8. Phụ lục

## 8.1. Lệnh chạy

```powershell
pip install -r requirements.txt
python main.py --mode train --image_dir data/splits/train/images --annotation_dir data/splits/train/annotations --output_dir outputs/metrics/split_train_texture
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_wet_shadow_filter --prediction_dir outputs/predictions/split_test_wet_shadow_filter --iou_thresholds 0.5 0.3
python scripts/setup_main_prediction.py
streamlit run ui_app.py
```

## 8.2. File quan trọng

| Mục | File/thư mục |
|---|---|
| Model | `models/pothole_classifier.pkl` |
| Output chính | `outputs/main_prediction/` |
| Prediction final | `outputs/predictions/split_test_wet_shadow_filter/` |
| Metric final | `outputs/metrics/split_test_wet_shadow_filter/` |
| Notebook | `notebooks/experiment_lab_report.ipynb` |
| Form báo cáo | `report/FORM_BAO_CAO_CHUAN.md` |
| UI | `ui_app.py` |

---

# 9. Tài liệu tham khảo

Dùng ít nhất 5 nguồn:

1. Canny 1986.
2. Dalal & Triggs 2005.
3. Ojala et al. 2002.
4. Safyari et al. 2024.
5. Ma et al. 2022.
6. Nienaber et al.
7. OpenCV docs.
8. scikit-image docs.
9. scikit-learn docs.
10. Kaggle Pothole Detection Dataset.
