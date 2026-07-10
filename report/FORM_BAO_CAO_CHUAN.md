# BÁO CÁO ĐỒ ÁN

**TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP. HỒ CHÍ MINH**  
**VIỆN CÔNG NGHỆ THÔNG TIN VÀ ĐIỆN, ĐIỆN TỬ**

## PHÁT HIỆN Ổ GÀ TRÊN MẶT ĐƯỜNG TỪ ẢNH ĐƯỜNG PHỐ BẰNG PIPELINE XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH

**Môn học:** Xử lý ảnh và thị giác máy tính  
**Lớp học phần:** [Điền lớp]  
**Giảng viên hướng dẫn:** [Điền tên giảng viên]  
**Nhóm:** [Điền nhóm]

## Bảng phân công nhiệm vụ

| TV | Họ tên | Vai trò | Phụ trách chính | Nhiệm vụ cụ thể | Minh chứng đóng góp |
|---|---|---|---|---|---|
| TV1 | Lê Huỳnh Huy Hoàng | Nhóm trưởng | Kiến trúc pipeline, SVM, đánh giá, ablation, demo và phản biện | Điều phối nhóm; nắm phát biểu mục tiêu/giả thuyết; giải thích pipeline tổng thể; sinh positive/negative/hard-negative patches; trích HOG/LBP/HSV; train SVM; chọn profile final; phân tích Precision/Recall/F1/IoU; trình bày ablation, failure gallery, UI demo và trả lời câu hỏi phản biện | `src/data_sampling.py`, `src/classification.py`, `src/evaluation.py`, `src/runtime_profiles.py`, `ui_app.py`, `outputs/main_prediction/`, `outputs/metrics/ablation_summary/`, `notebooks/experiment_lab_report.ipynb` |
| TV2 | [Tên thành viên 2] | Thành viên | Dữ liệu và tiền xử lý/khử nhiễu ảnh | Tải dataset, chuẩn hóa annotation, tạo train/validation/test split; giải thích resize 640x480, CLAHE, Gaussian blur và vai trò giảm nhiễu/tăng tương phản; chuẩn bị hình minh họa tiền xử lý | `scripts/convert_annotations.py`, `scripts/create_dataset_split.py`, `scripts/prepare_dataset.py`, `src/preprocessing.py`, `data/splits/split_summary.json`, hình `good_metric_ch2_*`, `hard_noisy_ch2_*` |
| TV3 | [Tên thành viên 3] | Thành viên | Nhánh Canny/Contour, MSER và lọc hình học | Cài đặt Canny, morphology, contour detection, geometry filter; giải thích candidate generation từ biên; khảo sát ngưỡng Canny; trình bày vai trò MSER/texture proposal trong việc tăng candidate recall | `src/edge_detection.py`, `src/contour_detection.py`, `src/detector.py`, `outputs/parameter_sweep/canny_threshold/`, phần ablation edge/MSER/texture |
| TV4 | [Tên thành viên 4] | Thành viên | Nhánh phân đoạn, ROI, wet/shadow suppression và phân tích lỗi | Cài đặt darkness map, adaptive threshold, morphology, road surface ROI, wet/shadow suppression; khảo sát adaptive block size; phân tích nhiễu do vùng ướt, bóng, vũng nước và các failure case | `src/segmentation.py`, `src/road_filter.py`, `outputs/parameter_sweep/adaptive_block_size/`, hình `*_roi_wet_grid.png`, `report/figures/failure_gallery/` |

Ghi chú: mỗi thành viên cần nắm được toàn bộ pipeline khi thuyết trình, nhưng phần hỏi sâu có thể chia theo cột "Phụ trách chính".

## Mục lục đề xuất

1. Đặt vấn đề  
2. Công trình liên quan  
3. Phương pháp  
4. Thí nghiệm và kết quả  
5. Thảo luận  
6. Kết luận  
7. Phụ lục  
8. Tài liệu tham khảo

---

# 1. Đặt vấn đề

## 1.1. Bối cảnh và động lực

Ổ gà là một dạng hư hỏng mặt đường phổ biến, gây nguy hiểm cho người tham gia giao thông, làm tăng chi phí bảo trì và ảnh hưởng đến chất lượng hạ tầng đô thị. Việc khảo sát ổ gà thủ công tốn thời gian, phụ thuộc vào kinh nghiệm người quan sát và khó mở rộng trên quy mô lớn.

Ảnh đường phố RGB là nguồn dữ liệu dễ thu thập từ camera hành trình, điện thoại hoặc hệ thống giám sát. Tuy nhiên, phát hiện ổ gà trên ảnh 2D là bài toán khó vì mặt đường có nhiều yếu tố gây nhiễu: bóng cây, vùng ướt, vũng nước, vết vá nhựa đường, nắp cống, xe cộ và thay đổi ánh sáng. Do đó, đồ án chọn hướng classical computer vision để xây dựng một pipeline minh bạch, có thể giải thích từng bước và có đánh giá định lượng.

## 1.2. Mục tiêu dự án

Mục tiêu của đồ án là xây dựng hệ thống phát hiện và định vị ổ gà trong ảnh đường phố bằng bounding box, sử dụng pipeline xử lý ảnh và thị giác máy tính truyền thống. Hệ thống không dùng deep learning làm giải pháp chính.

Đầu vào là ảnh RGB đường phố. Đầu ra là ảnh có bounding box dự đoán vùng ổ gà, kèm bảng kết quả gồm tọa độ box, nguồn candidate và score. Trên tập test có ground truth, hệ thống được đánh giá bằng IoU, Precision, Recall và F1.

## 1.3. Phát biểu mục tiêu, giả thuyết và tiêu chí thành công

**Vấn đề:** phát hiện ổ gà trong ảnh đường phố RGB trên dataset thật có bounding box annotation.

**Giả thuyết:** kết hợp tiền xử lý tăng tương phản, nhánh phát hiện biên Canny/Contour, nhánh phân đoạn vùng tối Adaptive Threshold, proposal MSER/texture và SVM trên đặc trưng HOG/LBP/HSV sẽ phát hiện được một phần ổ gà trong ảnh thật. Nhóm cũng dự đoán các bước lọc cuối như geometry filter và wet/shadow suppression sẽ giảm false positive do mặt đường tối/ướt.

**Tiêu chí thành công:** hệ thống chạy lại được trên dữ liệu thật, có ít nhất ba kỹ thuật chính thuộc Ch.3-Ch.5, có ảnh trung gian, có khảo sát tham số, có ablation, và có metric định lượng trên test split. Metric không cần cao tuyệt đối, nhưng mọi kết luận phải dựa trên số liệu thực nghiệm.

## 1.4. Ý nghĩa thực tiễn

Đồ án không thay thế hệ thống pothole detection hiện đại, nhưng cung cấp một baseline classical CV có khả năng giải thích. Kết quả giúp hiểu rõ vì sao bài toán phát hiện ổ gà bằng ảnh 2D khó, bước nào trong pipeline đóng góp thật sự, và giới hạn nào cần được khắc phục nếu muốn phát triển hệ thống thực tế.

---

# 2. Công trình liên quan

## 2.1. Phát hiện ổ gà bằng xử lý ảnh 2D truyền thống

Các phương pháp xử lý ảnh 2D truyền thống thường dựa trên một số giả định: ổ gà tối hơn mặt đường xung quanh, có biên tương đối rõ, có texture gồ ghề và tạo contour khác nền đường bình thường. Những kỹ thuật thường dùng gồm threshold vùng tối, edge detection, morphology, contour analysis và lọc hình học.

Nienaber, Booysen và Kroon nghiên cứu phát hiện ổ gà bằng các kỹ thuật xử lý ảnh đơn giản trên footage thực tế. Công trình này gần với phạm vi đồ án vì sử dụng các bước như threshold, dilation và contour thay vì mạng học sâu. Tuy nhiên, điều kiện dữ liệu của họ thuận lợi hơn dataset ảnh internet đa dạng của đồ án.

## 2.2. Tổng quan các hướng pothole detection hiện đại

Safyari, Mahdianpari và Shiri (2024) tổng hợp các hướng phát hiện ổ gà bằng computer vision và machine learning, gồm xử lý ảnh 2D, 3D point cloud, machine learning, deep learning và hybrid methods. Review này cho thấy classical CV có ưu điểm dễ giải thích nhưng rất nhạy với ánh sáng, bề mặt đường và điều kiện thu ảnh.

Ma và cộng sự (2022) cũng chỉ ra rằng các hệ thống road imaging/pothole detection hiện đại thường chuyển dần sang deep learning hoặc dữ liệu chiều sâu vì ảnh RGB 2D khó phân biệt ổ gà thật với bóng, vết vá và vũng nước. Đây là cơ sở để đồ án thảo luận thẳng thắn về metric còn thấp.

## 2.3. Đặc trưng thủ công và classifier truyền thống

HOG của Dalal và Triggs mô tả phân bố hướng gradient cục bộ, phù hợp để biểu diễn hình dạng/biên của candidate patch. LBP của Ojala và cộng sự mô tả texture cục bộ, hữu ích khi phân biệt vùng mặt đường gồ ghề với nền đường tương đối đều. Đồ án kết hợp HOG, LBP và HSV histogram rồi dùng SVM để phân loại candidate là pothole hoặc non-pothole.

## 2.4. Khoảng trống và định vị đồ án

Đồ án không đặt mục tiêu vượt các mô hình deep learning. Đóng góp chính là xây dựng một pipeline classical CV đầy đủ, có dữ liệu thật, có train/validation/test split, có hard-negative mining, có parameter sweep, có ablation và có failure analysis trung thực.

---

# 3. Phương pháp

## 3.1. Kiến trúc pipeline tổng quan

```text
Ảnh RGB
→ Resize 640x480
→ CLAHE
→ Gaussian blur
→ Road surface ROI mask (tùy chọn/ablation)
→ Nhánh A: Canny → Morphology → Contour
→ Nhánh B: Darkness map → Adaptive Threshold → Morphology → Contour
→ Merge candidate boxes
→ MSER proposal
→ Texture/edge-density window proposal
→ Crop candidate patch
→ HOG + LBP + HSV histogram
→ SVM classifier
→ NMS
→ Final score filter
→ Geometry filter
→ Wet/shadow suppression
→ Bounding boxes cuối
→ IoU / Precision / Recall / F1
```

| Nhóm | Kỹ thuật | Chương | Vai trò |
|---|---|---|---|
| Tiền xử lý | Resize, CLAHE, Gaussian blur | Ch.2 | Chuẩn hóa kích thước, tăng tương phản, giảm nhiễu |
| Nhánh A | Canny, morphology, contour | Ch.3 | Tạo candidate từ biên |
| Nhánh B | Darkness map, adaptive threshold, morphology | Ch.4 | Tạo candidate từ vùng tối độc lập với Canny |
| Proposal bổ sung | MSER, texture/edge-density window | Ch.3/4 | Tăng cơ hội sinh box gần ổ gà |
| Phân loại | HOG, LBP, HSV histogram + SVM | Ch.5 | Lọc candidate pothole/non-pothole |
| Hậu xử lý | NMS, score filter, geometry filter, wet/shadow suppression | Ch.3/4 | Giảm trùng lặp và false positive |

## 3.2. Dữ liệu và phân chia

Nguồn dữ liệu là Kaggle Pothole Detection Dataset của `andrewmvd`, gồm ảnh đường phố có annotation bounding box. Annotation gốc Pascal VOC XML được chuẩn hóa về JSON.

| Hạng mục | Số lượng |
|---|---:|
| Ảnh raw | 665 |
| Annotation XML | 665 |
| Annotation JSON | 665 |
| Tổng bounding box | 1740 |
| Sample demo | 30 |

Split chính thức:

| Split | Ảnh | Box | Mục đích |
|---|---:|---:|---|
| Train | 465 | 1213 | Train SVM, hard-negative mining |
| Validation | 100 | 251 | Chọn profile và threshold |
| Test | 100 | 276 | Báo cáo final |

## 3.3. Chương 2 - Tiền xử lý ảnh

### 3.3.1. Resize 640x480

Ảnh được resize về 640x480 để tất cả bước contour, sliding window, MSER và IoU nằm cùng hệ tọa độ. Resize còn giúp thời gian xử lý ổn định khi chạy batch trên toàn bộ test split.

### 3.3.2. CLAHE

CLAHE tăng tương phản cục bộ, giúp vùng ổ gà tối hoặc lõm nổi bật hơn trong ảnh có ánh sáng không đều. Tham số dùng trong pipeline là `clip_limit=2.0`, `tile_grid_size=8x8`.

### 3.3.3. Gaussian blur

Gaussian blur kernel 5x5 giảm nhiễu texture nhỏ của mặt đường trước khi chạy Canny và threshold. Bước này làm biên bớt rời rạc, nhưng nếu làm quá mạnh có thể mất ổ gà nhỏ.

Hình sử dụng trong báo cáo chính:

- `report/figures/good_metric_ch2_preprocessing_colorspace_grid.png`
- `report/figures/hard_noisy_ch2_preprocessing_colorspace_grid.png`

## 3.4. Chương 3 - Phát hiện biên, contour và đặc trưng

### 3.4.1. Canny + Morphology + Contour

Canny phát hiện vùng có gradient mạnh. Morphology closing nối các đoạn biên bị đứt. Contour detection biến edge map thành các vùng ứng viên. Sau đó contour được lọc theo diện tích, solidity và aspect ratio.

Thông số chính:

| Tham số | Giá trị |
|---|---:|
| Canny threshold 1 | 100 |
| Canny threshold 2 | 200 |
| Morphology kernel | 3 |
| Contour min area | 300 |
| Contour max area | 100000 |
| Min solidity | 0.2 |

### 3.4.2. HOG, LBP và HSV histogram

Mỗi candidate patch được resize về 64x64. HOG biểu diễn hướng gradient, LBP biểu diễn texture cục bộ, HSV histogram biểu diễn màu/độ sáng. Ba nhóm đặc trưng được ghép thành vector đầu vào cho SVM.

Hình sử dụng trong báo cáo chính:

- `report/figures/good_metric_ch3_feature_extraction_grid.png`
- `report/figures/hard_noisy_ch3_feature_extraction_grid.png`

## 3.5. Chương 4 - Phân đoạn ảnh và suppression

### 3.5.1. Darkness map + Adaptive threshold

Nhánh threshold được thiết kế độc lập với Canny. Từ ảnh đã tiền xử lý, hệ thống tính darkness map rồi dùng adaptive threshold để tạo mask vùng tối. Mask này qua morphology và contour detection để sinh candidate.

Thông số chính:

| Tham số | Giá trị |
|---|---:|
| Adaptive block size | 11 |
| Adaptive C | 2 |
| Morphology kernel | 5 |

### 3.5.2. Road surface ROI

Road ROI dùng hình thang phối cảnh để giới hạn vùng mặt đường. Kỹ thuật này được cài đặt và đưa vào UI, nhưng không bật mặc định trong final vì full test cho thấy nó làm mất TP nhiều hơn lượng FP giảm. Đây là một thí nghiệm quan trọng: giả thuyết hợp lý nhưng không thắng trên dữ liệu thật.

### 3.5.3. Wet/shadow suppression

Wet/shadow suppression tạo mask cho các vùng trơn, tối hoặc nghi vũng nước dựa trên HSV, độ lệch chuẩn cục bộ và edge density. Ở final, suppression chỉ lọc output cuối, không can thiệp quá sớm vào candidate generation. Cách này giảm FP từ 91 xuống 85 mà không làm mất thêm TP.

Hình sử dụng trong báo cáo chính:

- `report/figures/good_metric_roi_wet_grid.png`
- `report/figures/hard_noisy_roi_wet_grid.png`

## 3.6. Chương 5 - SVM classifier

### 3.6.1. Sinh dữ liệu huấn luyện

Positive patches được crop từ ground-truth boxes. Negative patches gồm random negative và hard negative từ các candidate do pipeline sinh ra nhưng có IoU thấp với ground truth. Hard-negative mining rất quan trọng vì false positive thường đến từ bóng, vết vá, nắp cống và vùng mặt đường tối.

### 3.6.2. Cấu hình model

| Thành phần | Giá trị |
|---|---|
| Model | SVM |
| `C` | 10.0 |
| Patch size | 64x64 |
| Feature | HOG + LBP + HSV histogram |
| Decision threshold final recall profile | 0.0 |
| Final score filter | 0.5 |

---

# 4. Thí nghiệm và kết quả

## 4.1. Môi trường thực nghiệm

| Thành phần | Cấu hình |
|---|---|
| Ngôn ngữ | Python |
| Thư viện CV | OpenCV, scikit-image |
| ML | scikit-learn |
| Dataset | Kaggle Pothole Detection |
| Kích thước xử lý | 640x480 |
| Mô hình chính | SVM trên đặc trưng thủ công |
| Deep learning | Không dùng làm giải pháp chính |

## 4.2. Ảnh trung gian bắt buộc

Đồ án dùng hai case:

| Case | File | Mục đích |
|---|---|---|
| Case tốt | `potholes249.png` | Cho thấy pipeline hoạt động khi ổ gà rõ |
| Case khó | `potholes457.png` | Cho thấy lỗi do nhiều vùng tối/ướt/texture giống ổ gà |

Hình sử dụng trong phần này:

- `good_metric_ch2_preprocessing_colorspace_grid.png`
- `good_metric_ch3_ch4_candidate_pipeline_grid.png`
- `good_metric_ch3_feature_extraction_grid.png`
- `hard_noisy_ch2_preprocessing_colorspace_grid.png`
- `hard_noisy_ch3_ch4_candidate_pipeline_grid.png`
- `hard_noisy_ch3_feature_extraction_grid.png`
- `good_metric_roi_wet_grid.png`
- `hard_noisy_roi_wet_grid.png`

## 4.3. Khảo sát tham số Canny

| Canny | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(50,150)` | 0 | 241 | 276 | 0.000 | 0.000 | 0.000 | 0.000 |
| `(100,200)` | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| `(150,250)` | 27 | 581 | 249 | 0.044 | 0.098 | 0.061 | 0.146 |

Nhận xét: ngưỡng cao hơn giảm một phần nhiễu và tăng TP trong cấu hình geometry-only, nhưng số FP vẫn rất lớn. Điều này chứng minh Canny/Contour không đủ để làm detector cuối.

## 4.4. Khảo sát Adaptive threshold

| Block size | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| 11 | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| 15 | 18 | 600 | 258 | 0.029 | 0.065 | 0.040 | 0.096 |

Nhận xét: nhánh threshold đạt yêu cầu kỹ thuật vì độc lập với Canny, nhưng hiệu quả thấp. Đây là điểm cần trình bày trung thực thay vì che giấu.

## 4.5. Khảo sát SVM C

| C | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 36 | 153 | 215 | 0.190 | 0.143 | 0.164 | 0.215 |
| 1.0 | 39 | 114 | 212 | 0.255 | 0.155 | 0.193 | 0.239 |
| 10.0 | 35 | 62 | 216 | 0.361 | 0.139 | 0.201 | 0.204 |

Nhận xét: `C=10.0` có F1 validation cao nhất và FP thấp nhất trong ba giá trị, nên được chọn cho classifier final.

## 4.6. Ablation study

| Variant | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw gray + Canny + contour | 1 | 174 | 275 | 0.006 | 0.004 | 0.004 | 0.007 |
| CLAHE + blur + Canny + morphology | 18 | 591 | 258 | 0.030 | 0.065 | 0.041 | 0.096 |
| Edge only | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| Threshold only | 0 | 0 | 276 | 0.000 | 0.000 | 0.000 | 0.000 |
| Merged + SVM | 3 | 2 | 273 | 0.600 | 0.011 | 0.021 | 0.021 |
| Hybrid MSER + texture balanced | 27 | 52 | 249 | 0.342 | 0.098 | 0.152 | 0.193 |
| Recall profile raw | 69 | 299 | 207 | 0.188 | 0.250 | 0.214 | 0.341 |
| Final recall + score filter 0.5 | 55 | 139 | 221 | 0.284 | 0.199 | 0.234 | 0.280 |
| Final score + geometry filter | 52 | 91 | 224 | 0.364 | 0.188 | 0.248 | 0.281 |
| Final wet/shadow suppression | 52 | 85 | 224 | 0.380 | 0.188 | 0.252 | 0.281 |

Nhận xét: candidate generation là nút nghẽn chính. SVM và các filter cuối giảm FP, nhưng không thể tạo lại TP nếu không có candidate gần ground truth.

## 4.7. Kết quả final

| IoU | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 52 | 85 | 224 | 0.380 | 0.188 | 0.252 | 0.281 |
| 0.3 | 61 | 76 | 215 | 0.445 | 0.221 | 0.295 | 0.310 |

Đây là kết quả nên dùng khi thuyết trình. Không nên nói hệ thống đạt độ chính xác cao; nên nói hệ thống đã cải thiện qua các bước lọc, nhưng recall vẫn thấp do giới hạn của classical CV trên ảnh RGB 2D.

---

# 5. Thảo luận

## 5.1. Những điểm hiệu quả

- Pipeline có đủ các khối xử lý ảnh theo yêu cầu môn học.
- Ảnh trung gian giúp giải thích rõ biến đổi qua từng bước.
- SVM + hard-negative mining giảm false positive so với candidate thô.
- Geometry filter và wet/shadow suppression giảm FP mà vẫn giữ được TP final.
- Có validation/test split, tránh chỉ báo cáo kết quả trên sample 30 ảnh.

## 5.2. Hạn chế

- Recall còn thấp: nhiều ổ gà nhỏ, xa hoặc mờ không được sinh candidate.
- Threshold branch độc lập nhưng đóng góp ít TP trên test split.
- Classical CV dễ nhầm vết vá đường, bóng, vùng ướt và texture mặt đường với ổ gà.
- Bounding box thường không khít, làm IoU=0.5 thấp dù box có vẻ gần đúng bằng mắt.
- Road ROI là giả thuyết hợp lý nhưng full test cho thấy mất TP nhiều, nên không dùng làm final.

## 5.3. Đối chiếu giả thuyết

Giả thuyết đúng một phần. Việc kết hợp nhiều kỹ thuật classical CV có thể phát hiện một phần ổ gà và các bước lọc cuối giúp giảm FP. Tuy nhiên, giả thuyết về khả năng phát hiện ổn định trên dataset thật không hoàn toàn đúng vì recall thấp. Kết quả này hợp lý với bản chất bài toán: ảnh RGB 2D không chứa thông tin độ sâu, trong khi ổ gà, bóng và vũng nước có đặc trưng ảnh rất giống nhau.

## 5.4. Hướng cải thiện

- Cải thiện candidate generation bằng multi-scale proposal tốt hơn.
- Thêm đặc trưng Gabor/GLCM/wavelet để mô tả texture mặt đường.
- Nếu được mở rộng, so sánh với YOLO/CNN như baseline học sâu, nhưng không dùng làm giải pháp chính của đồ án.
- Nếu có video, dùng tracking theo thời gian để giảm false positive đơn khung hình.

---

# 6. Kết luận

Đồ án đã xây dựng được pipeline classical CV phát hiện ổ gà trên dữ liệu thật, gồm tiền xử lý, hai nhánh candidate độc lập, đặc trưng thủ công, SVM classifier, hard-negative mining, ablation, parameter sweep và UI demo. Kết quả final đạt F1@0.5 = 0.252 và F1@0.3 = 0.295. Metric chưa cao, nhưng hệ thống đáp ứng mục tiêu học phần: hiểu bản chất bài toán, kiểm chứng giả thuyết bằng số liệu thật, phân tích lỗi và chỉ ra giới hạn của classical CV.

---

# 7. Phụ lục

## Phụ lục A - Cấu trúc thư mục

```text
data/raw/
data/sample/
data/splits/
models/pothole_classifier.pkl
outputs/main_prediction/
outputs/metrics/
outputs/parameter_sweep/
outputs/predictions/
report/figures/
src/
scripts/
notebooks/
ui_app.py
```

## Phụ lục B - Lệnh chạy nhanh

```powershell
pip install -r requirements.txt
python main.py --mode train --image_dir data/splits/train/images --annotation_dir data/splits/train/annotations --output_dir outputs/metrics/split_train_texture
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_wet_shadow_filter --prediction_dir outputs/predictions/split_test_wet_shadow_filter --iou_thresholds 0.5 0.3
python scripts/setup_main_prediction.py
streamlit run ui_app.py
```

## Phụ lục C - Danh mục hình quan trọng

| Hình | File | Nội dung |
|---|---|---|
| Hình 1 | `good_metric_ch2_preprocessing_colorspace_grid.png` | Tiền xử lý case tốt |
| Hình 2 | `good_metric_ch3_ch4_candidate_pipeline_grid.png` | Candidate generation case tốt |
| Hình 3 | `good_metric_ch3_feature_extraction_grid.png` | Feature extraction case tốt |
| Hình 4 | `hard_noisy_ch2_preprocessing_colorspace_grid.png` | Tiền xử lý case khó |
| Hình 5 | `hard_noisy_ch3_ch4_candidate_pipeline_grid.png` | Candidate generation case khó |
| Hình 6 | `hard_noisy_ch3_feature_extraction_grid.png` | Feature extraction case khó |
| Hình 7 | `good_metric_roi_wet_grid.png` | ROI/wet-shadow case tốt |
| Hình 8 | `hard_noisy_roi_wet_grid.png` | ROI/wet-shadow case khó |
| Hình 9 | `failure_gallery_grid.png` | Success/partial/FP/FN gallery |

---

# 8. Tài liệu tham khảo

[1] J. Canny, "A Computational Approach to Edge Detection," IEEE TPAMI, 1986.  
[2] N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," CVPR, 2005.  
[3] T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns," IEEE TPAMI, 2002.  
[4] Y. Safyari, M. Mahdianpari, and H. Shiri, "A Review of Vision-Based Pothole Detection Methods Using Computer Vision and Machine Learning," Sensors, 2024.  
[5] N. Ma et al., "Computer vision for road imaging and pothole detection: a state-of-the-art review of systems and algorithms," Transportation Safety and Environment, 2022.  
[6] S. Nienaber, M. Booysen, and R. Kroon, "Detecting Potholes using Simple Image Processing Techniques and Real-World Footage."  
[7] OpenCV documentation: Canny, contour, morphology, MSER.  
[8] scikit-image documentation: HOG and Local Binary Pattern.  
[9] scikit-learn documentation: Support Vector Machines.  
[10] Kaggle, "Pothole Detection Dataset" by andrewmvd.
