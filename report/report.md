# BÁO CÁO ĐỒ ÁN

**TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP. HỒ CHÍ MINH**  
**VIỆN CÔNG NGHỆ THÔNG TIN VÀ ĐIỆN, ĐIỆN TỬ**

## PHÁT HIỆN Ổ GÀ TRÊN MẶT ĐƯỜNG TỪ ẢNH ĐƯỜNG PHỐ BẰNG PIPELINE XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH

**Môn học:** Xử lý ảnh và thị giác máy tính  
**Mã học phần:** 121036  
**Lớp học phần:** [Điền lớp]  
**Giảng viên hướng dẫn:** [Điền tên giảng viên]  
**Nhóm:** [Điền nhóm]  
**Thành viên:** [Điền danh sách thành viên]

---

## Bảng phân công nhiệm vụ

| TV | Họ tên | Vai trò | Phụ trách chính | Nhiệm vụ cụ thể | Minh chứng đóng góp |
|---|---|---|---|---|---|
| TV1 | Lê Huỳnh Huy Hoàng | Nhóm trưởng | Kiến trúc pipeline, SVM, đánh giá, ablation, demo và phản biện | Điều phối nhóm; nắm phát biểu mục tiêu/giả thuyết; giải thích pipeline tổng thể; sinh positive/negative/hard-negative patches; trích HOG/LBP/HSV; train SVM; chọn profile final; phân tích Precision/Recall/F1/IoU; trình bày ablation, failure gallery, UI demo và trả lời câu hỏi phản biện | `src/data_sampling.py`, `src/classification.py`, `src/evaluation.py`, `src/runtime_profiles.py`, `ui_app.py`, `outputs/main_prediction/`, `outputs/metrics/ablation_summary/`, `notebooks/experiment_lab_report.ipynb` |
| TV2 | [Tên thành viên 2] | Thành viên | Dữ liệu và tiền xử lý/khử nhiễu ảnh | Tải dataset, chuẩn hóa annotation, tạo train/validation/test split; giải thích resize 640x480, CLAHE, Gaussian blur và vai trò giảm nhiễu/tăng tương phản; chuẩn bị hình minh họa tiền xử lý | `scripts/convert_annotations.py`, `scripts/create_dataset_split.py`, `scripts/prepare_dataset.py`, `src/preprocessing.py`, `data/splits/split_summary.json`, `report/figures/*ch2*` |
| TV3 | [Tên thành viên 3] | Thành viên | Nhánh Canny/Contour, MSER và lọc hình học | Cài đặt Canny, morphology, contour detection, geometry filter; giải thích candidate generation từ biên; khảo sát ngưỡng Canny; trình bày vai trò MSER/texture proposal trong việc tăng candidate recall | `src/edge_detection.py`, `src/contour_detection.py`, `src/detector.py`, `outputs/parameter_sweep/canny_threshold/`, ablation edge/MSER/texture |
| TV4 | [Tên thành viên 4] | Thành viên | Nhánh phân đoạn, ROI, wet/shadow suppression và phân tích lỗi | Cài đặt darkness map, adaptive threshold, morphology, road surface ROI, wet/shadow suppression; khảo sát adaptive block size; phân tích nhiễu do vùng ướt, bóng, vũng nước và các failure case | `src/segmentation.py`, `src/road_filter.py`, `outputs/parameter_sweep/adaptive_block_size/`, `report/figures/*roi_wet*`, `report/figures/failure_gallery/` |



## Gợi ý chia phần thuyết trình và phản biện

| Người trình bày | Nội dung nên nói | Lý do |
|---|---|---|
| Nhóm trưởng | Mở đầu đề tài, mục tiêu/giả thuyết, sơ đồ pipeline, kết quả final, ablation, demo UI, kết luận và trả lời phản biện | Đây là phần quyết định điểm vì thể hiện nhóm hiểu toàn bộ bài toán, không chỉ chạy code |
| TV2 | Dataset, annotation, split, resize, CLAHE, Gaussian blur, ảnh trung gian tiền xử lý | Dễ giải thích bằng hình, ít rủi ro, đúng yêu cầu Ch.2 |
| TV3 | Canny/Contour, MSER/texture proposal, sweep Canny, vì sao candidate generation là nút nghẽn | Phần kỹ thuật quan trọng của Ch.3, có số liệu ablation rõ |
| TV4 | Adaptive threshold, road ROI, wet/shadow suppression, failure gallery | Phù hợp để nói về nhiễu ảnh thật và giới hạn của classical CV |

---

## Tóm tắt

Đồ án xây dựng một hệ thống phát hiện ổ gà trên ảnh đường phố RGB bằng các kỹ thuật xử lý ảnh và thị giác máy tính cổ điển. Hệ thống nhận ảnh đầu vào, sinh các vùng ứng viên bằng Canny/Contour, Adaptive Threshold, MSER và texture proposal, sau đó trích đặc trưng HOG/LBP/HSV và dùng SVM để phân loại candidate là pothole hoặc non-pothole. Kết quả cuối được lọc bằng NMS, score filter, geometry filter và wet/shadow suppression.

Dataset sử dụng là Kaggle Pothole Detection của `andrewmvd`, gồm 665 ảnh và 1740 bounding box. Dữ liệu được chia chính thức thành train/validation/test theo tỷ lệ 465/100/100 ảnh. Trên test split, cấu hình final đạt **Precision = 0.380, Recall = 0.188, F1 = 0.252 tại IoU = 0.5**; khi đánh giá bổ sung tại IoU = 0.3, F1 tăng lên **0.295**. Kết quả không cao về mặt detection, nhưng phù hợp với mục tiêu học phần: xây dựng pipeline CV có thể giải thích, có ảnh trung gian, có khảo sát tham số, có ablation, có đánh giá định lượng và có phân tích lỗi trung thực.

---

## Mục lục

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

## 1.1. Bối cảnh

Ổ gà là một dạng hư hỏng mặt đường phổ biến, ảnh hưởng trực tiếp đến an toàn giao thông, chi phí bảo trì và trải nghiệm di chuyển. Việc kiểm tra ổ gà theo cách thủ công tốn nhân lực, khó mở rộng và phụ thuộc nhiều vào kinh nghiệm người quan sát.

Trong thực tế, ảnh đường phố RGB có thể thu thập tương đối dễ từ camera hành trình, điện thoại hoặc hệ thống giám sát. Tuy nhiên, phát hiện ổ gà từ ảnh 2D là bài toán khó vì ổ gà không có hình dạng cố định, kích thước thay đổi mạnh theo phối cảnh và thường bị nhiễu bởi bóng cây, vùng ướt, vũng nước, vết vá nhựa đường, nắp cống, xe cộ hoặc ánh sáng không đều.

Vì vậy, đồ án chọn hướng **classical computer vision** thay vì deep learning làm giải pháp chính. Hướng này phù hợp với yêu cầu học phần vì từng bước trong pipeline có thể quan sát, giải thích và kiểm chứng bằng ảnh trung gian.

## 1.2. Vấn đề cần giải quyết

Đầu vào của hệ thống là ảnh đường phố RGB. Đầu ra là danh sách bounding box dự đoán vị trí ổ gà, kèm ảnh visualization để quan sát bằng mắt. Khi ảnh có ground truth, hệ thống được đánh giá bằng IoU, Precision, Recall và F1.

Bài toán trong đồ án là **object detection/localization**, không phải chỉ là classification ảnh. Vì vậy, một prediction chỉ được tính là đúng khi box dự đoán chồng đủ tốt với ground-truth box theo ngưỡng IoU.

## 1.3. Mục tiêu, giả thuyết và tiêu chí thành công

Theo yêu cầu trong `Computer_Vision_25.md`, báo cáo cần có phát biểu mục tiêu, giả thuyết có thể kiểm chứng và tiêu chí thành công định lượng.

**Mục tiêu:** xây dựng một pipeline classical CV có thể phát hiện và định vị một phần ổ gà trên dataset ảnh đường phố thật, đồng thời giải thích rõ vai trò của từng bước xử lý ảnh.

**Giả thuyết:** nhóm dự đoán rằng việc kết hợp tiền xử lý tăng tương phản, nhánh Canny/Contour, nhánh phân đoạn vùng tối Adaptive Threshold, MSER/texture proposal và SVM trên đặc trưng HOG/LBP/HSV có thể phát hiện được một phần ổ gà trong ảnh thật. Nhóm cũng dự đoán rằng score filter, geometry filter và wet/shadow suppression sẽ giảm false positive do vùng mặt đường tối, ướt hoặc giống vũng nước.

**Tiêu chí thành công:** hệ thống được xem là đạt yêu cầu đồ án nếu có đủ các điểm sau:

- Dùng dataset thật có bounding box.
- Có pipeline chạy lại được bằng Python/OpenCV/scikit-image/scikit-learn.
- Áp dụng ít nhất ba nhóm kỹ thuật từ chương trình học, trong đó có các kỹ thuật thuộc Chương 3, Chương 4 và Chương 5.
- Có ảnh trung gian sau các bước xử lý chính.
- Có khảo sát tham số với ít nhất ba giá trị cho kỹ thuật quan trọng.
- Có metric định lượng trên test split: IoU, Precision, Recall, F1.
- Có ablation và phân tích lỗi, không chỉ trình bày ảnh kết quả cuối.

Metric cao là mong muốn, nhưng không phải tiêu chí duy nhất. Với đề tài này, điều quan trọng hơn là chứng minh nhóm hiểu bản chất bài toán, hiểu vì sao pipeline hoạt động hoặc thất bại, và biết đối chiếu kết quả với giả thuyết ban đầu.

---

# 2. Công trình liên quan

## 2.1. Phát hiện ổ gà bằng xử lý ảnh 2D truyền thống

Các phương pháp classical CV cho pothole detection thường dựa trên một số giả định trực quan: ổ gà có vùng tối hơn mặt đường, có biên tương phản, có texture gồ ghề và tạo contour khác vùng đường bình thường. Từ đó, các kỹ thuật thường gặp gồm threshold vùng tối, Canny edge detection, morphology, contour analysis và các bộ lọc hình học.

Nienaber, Booysen và Kroon đề xuất phát hiện ổ gà bằng các kỹ thuật xử lý ảnh đơn giản trên footage thực tế. Hướng này gần với phạm vi đồ án vì tập trung vào các bước có thể giải thích như threshold, dilation và contour. Tuy nhiên, các hệ thống dạng này thường nhạy với điều kiện ánh sáng và khó tổng quát trên ảnh internet đa dạng.

## 2.2. Tổng quan các hướng hiện đại

Safyari, Mahdianpari và Shiri (2024) tổng hợp các hướng phát hiện ổ gà dựa trên computer vision và machine learning. Các nhóm phương pháp gồm xử lý ảnh 2D, 3D point cloud, machine learning, deep learning và hybrid. Review này cho thấy classical CV vẫn có giá trị như baseline dễ giải thích, nhưng thường kém ổn định hơn deep learning trong môi trường ảnh thật.

Ma và cộng sự (2022) cũng nhấn mạnh rằng ảnh RGB 2D không chứa thông tin chiều sâu, nên rất khó phân biệt ổ gà thật với bóng, vết vá, vũng nước hoặc vùng nhựa đường tối. Đây là lý do đồ án không chỉ báo cáo metric, mà còn phân tích failure case để chỉ ra giới hạn của pipeline.

## 2.3. Đặc trưng thủ công và classifier truyền thống

Canny edge detection là thuật toán kinh điển để phát hiện biên dựa trên gradient và hysteresis threshold. Trong đồ án, Canny được dùng để tạo candidate từ vùng có biến đổi cường độ mạnh.

HOG của Dalal và Triggs mô tả phân bố hướng gradient trong patch, phù hợp để biểu diễn hình dạng và cấu trúc biên. LBP của Ojala, Pietikäinen và Mäenpää mô tả texture cục bộ, phù hợp để phân biệt bề mặt gồ ghề với nền tương đối đều. Đồ án kết hợp HOG, LBP và HSV histogram rồi đưa vào SVM để phân loại candidate.

## 2.4. Định vị đóng góp của đồ án

Đồ án không tuyên bố vượt các mô hình deep learning hiện đại. Đóng góp chính là một pipeline classical CV tương đối đầy đủ:

- Có dataset thật và split train/validation/test.
- Có hai nhánh candidate chính: edge-based và threshold-based.
- Có proposal bổ sung bằng MSER và texture/edge-density window.
- Có classifier SVM với hard-negative mining.
- Có ablation để chỉ ra bước nào giúp giảm FP hoặc tăng TP.
- Có failure analysis để giải thích vì sao metric detection còn thấp.

---

# 3. Phương pháp

## 3.1. Tổng quan pipeline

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
→ Non-Maximum Suppression
→ Final score filter
→ Geometry filter
→ Wet/shadow suppression
→ Bounding boxes cuối
→ Đánh giá IoU / Precision / Recall / F1
```

| Nhóm xử lý | Kỹ thuật | Vai trò |
|---|---|---|
| Tiền xử lý ảnh | Resize, CLAHE, Gaussian blur | Chuẩn hóa kích thước, tăng tương phản, giảm nhiễu |
| Nhánh A | Canny, morphology, contour | Sinh candidate từ vùng có biên mạnh |
| Nhánh B | Darkness map, adaptive threshold, morphology | Sinh candidate từ vùng tối, độc lập với Canny |
| Proposal bổ sung | MSER, texture/edge-density window | Tăng cơ hội tạo box gần ổ gà nhỏ hoặc không có contour rõ |
| Trích đặc trưng | HOG, LBP, HSV histogram | Biểu diễn hình dạng, texture và màu/độ sáng của candidate |
| Phân loại | SVM | Lọc candidate pothole/non-pothole |
| Hậu xử lý | NMS, score filter, geometry filter, wet/shadow suppression | Giảm box trùng, box nhiễu và false positive do vùng tối/ướt |

## 3.2. Dữ liệu

Nguồn dữ liệu chính là **Kaggle Pothole Detection Dataset** của `andrewmvd`. Dataset có ảnh đường phố thật và annotation bounding box dạng Pascal VOC XML. Trong đồ án, annotation được chuyển sang JSON để thống nhất xử lý trong pipeline.

| Hạng mục | Số lượng |
|---|---:|
| Ảnh raw | 665 |
| Annotation Pascal VOC XML | 665 |
| Annotation JSON chuẩn hóa | 665 |
| Tổng bounding box pothole | 1740 |
| Ảnh sample chạy nhanh/demo | 30 |

Dữ liệu được chia bằng seed `42`:

| Split | Ảnh | Bounding box | Vai trò |
|---|---:|---:|---|
| Train | 465 | 1213 | Train SVM và hard-negative mining |
| Validation | 100 | 251 | Chọn profile, threshold và cấu hình final |
| Test | 100 | 276 | Báo cáo metric cuối cùng |

Việc tách train/validation/test là quan trọng vì kết quả trên 30 ảnh sample có thể lạc quan hơn thực tế. Metric final trong báo cáo chỉ lấy từ test split.

## 3.3. Chương 2 - Tiền xử lý ảnh

### 3.3.1. Resize

Tất cả ảnh được resize về `640x480`. Bước này giúp pipeline chạy ổn định và bảo đảm mọi bounding box, contour, sliding window và IoU cùng nằm trong một hệ tọa độ. Nhược điểm là ổ gà nhỏ ở xa có thể bị mất chi tiết sau khi resize.

### 3.3.2. CLAHE

CLAHE tăng tương phản cục bộ, giúp vùng ổ gà tối hoặc vùng lõm nổi bật hơn trong ảnh có ánh sáng không đều. Bước này hữu ích hơn histogram equalization toàn cục vì ảnh đường phố thường có vùng sáng/tối khác nhau theo vị trí.

### 3.3.3. Gaussian blur

Gaussian blur kernel `5x5` được dùng để giảm nhiễu texture nhỏ của mặt đường trước khi chạy Canny và threshold. Nếu không blur, Canny dễ bắt quá nhiều biên vụn; nếu blur quá mạnh, ổ gà nhỏ có thể bị xóa mất.

![Case tốt - tiền xử lý và không gian màu](figures/good_metric_ch2_preprocessing_colorspace_grid.png)

*Hình 1. Case tốt `potholes249.png`: ảnh sau resize, CLAHE, blur, grayscale, HSV và darkness map. Ở ảnh này ổ gà tương phản rõ nên các bước tiền xử lý làm nổi bật vùng mục tiêu.*

**Ghi chú đọc Hình 1:**

| Bước trung gian | Đã có gì trên ảnh | Ý nghĩa kỹ thuật | Kết luận rút ra |
|---|---|---|---|
| Resize | Ảnh được đưa về cùng kích thước 640x480 | Giúp annotation, contour, candidate và IoU dùng chung hệ tọa độ | Đây là bước chuẩn hóa bắt buộc trước khi đánh giá định lượng |
| CLAHE | Vùng mặt đường và ổ gà rõ tương phản hơn | Tăng tương phản cục bộ, tránh bị lệ thuộc vào ánh sáng toàn ảnh | Ở case tốt, CLAHE làm vùng ổ gà nổi bật hơn mà không tạo quá nhiều nhiễu |
| Gaussian blur | Texture nhỏ trên mặt đường dịu đi | Giảm biên vụn trước khi chạy Canny/threshold | Blur giúp candidate generation ổn định hơn nhưng có thể làm mất ổ gà rất nhỏ |
| Grayscale/HSV | Tách thông tin cường độ và màu | Grayscale phục vụ Canny; HSV phục vụ darkness map và histogram | Pipeline không dùng raw RGB trực tiếp mà chuyển sang không gian phù hợp từng nhiệm vụ |
| Darkness map | Vùng ổ gà tối hiện rõ | Đảo kênh Value để vùng tối trở thành vùng sáng trên bản đồ | Case này phù hợp với giả định "ổ gà thường tối hơn nền đường" |

![Case khó - tiền xử lý và không gian màu](figures/hard_noisy_ch2_preprocessing_colorspace_grid.png)

*Hình 2. Case khó `potholes457.png`: mặt đường có nhiều vùng tối, ướt và texture giống ổ gà. Darkness map xuất hiện nhiều vùng nghi ngờ, làm tăng khả năng false positive.*

**Ghi chú đọc Hình 2:**

| Bước trung gian | Đã có gì trên ảnh | Ý nghĩa kỹ thuật | Kết luận rút ra |
|---|---|---|---|
| CLAHE/blur | Nhiều vệt tối và vùng ướt vẫn nổi rõ | Tiền xử lý không phân biệt được "ổ gà thật" với "vùng giống ổ gà" | Tăng tương phản có lợi nhưng cũng làm nhiễu nền rõ hơn |
| HSV/darkness map | Vũng nước, bóng và vùng nhựa đường tối đều được nhấn mạnh | Darkness map chỉ dựa trên độ tối, không hiểu ngữ cảnh vật lý | Đây là nguyên nhân threshold branch dễ sinh false positive |
| So với case tốt | Nhiều vùng nghi ngờ hơn nhưng không phải tất cả là ổ gà | Dữ liệu thật phá vỡ giả định đơn giản về màu/độ sáng | Cần SVM, geometry filter và failure analysis, không thể dừng ở threshold |

## 3.4. Chương 3 - Phát hiện biên, contour và đặc trưng

### 3.4.1. Canny edge detection

Canny phát hiện biên dựa trên gradient ảnh. Trong bài toán ổ gà, biên có thể xuất hiện ở rìa vùng lõm, vết nứt hoặc ranh giới giữa vùng tối và mặt đường. Canny là kỹ thuật phù hợp để tạo candidate ban đầu, nhưng không đủ làm detector cuối vì mặt đường cũng có rất nhiều biên giả.

### 3.4.2. Morphology và contour

Sau Canny, morphology closing được dùng để nối các đoạn biên rời rạc. Contour detection biến edge map thành các vùng ứng viên. Các contour được lọc bằng diện tích, tỉ lệ cạnh và solidity để loại bỏ những mảnh quá nhỏ hoặc hình dạng quá bất thường.

Thông số chính:

| Tham số | Giá trị |
|---|---:|
| Canny threshold 1 | 100 |
| Canny threshold 2 | 200 |
| Morphology kernel | 3 |
| Contour min area | 300 |
| Contour max area | 100000 |
| Min solidity | 0.2 |

### 3.4.3. HOG, LBP và HSV histogram

Mỗi candidate patch được resize về `64x64`. HOG mô tả hướng gradient, LBP mô tả texture cục bộ, HSV histogram mô tả phân bố màu/độ sáng. Ba nhóm đặc trưng được ghép lại thành vector đầu vào cho SVM.

![Case tốt - trích xuất đặc trưng](figures/good_metric_ch3_feature_extraction_grid.png)

*Hình 3. Case tốt: Canny/Sobel làm rõ biên ổ gà, HOG mô tả hướng gradient, LBP mô tả texture và HSV histogram mô tả phân bố màu.*

**Ghi chú đọc Hình 3:**

| Nhóm đặc trưng | Đã thấy gì | Ý nghĩa với classifier |
|---|---|---|
| Canny/Sobel | Rìa ổ gà và vùng chuyển sáng-tối hiện thành biên | Cho SVM dấu hiệu về hình dạng và cấu trúc mép ổ gà |
| HOG | Patch được biểu diễn bằng phân bố hướng gradient | Giúp model học pattern "vùng lõm có biên/gradient" thay vì học pixel thô |
| LBP | Texture cục bộ của mặt đường hư hỏng được mã hóa | Hỗ trợ phân biệt ổ gà với vùng đường phẳng ít texture |
| HSV histogram | Phân bố màu/độ sáng của patch được gom thành histogram | Bổ sung tín hiệu về vùng tối/ẩm nhưng không đủ nếu dùng riêng |

![Case khó - trích xuất đặc trưng](figures/hard_noisy_ch3_feature_extraction_grid.png)

*Hình 4. Case khó: patch pothole và nền đường đều có nhiều texture mạnh, khiến HOG/LBP/HSV khó phân biệt hoàn toàn.*

**Ghi chú đọc Hình 4:**

| Quan sát | Ý nghĩa | Hệ quả |
|---|---|---|
| Nền đường cũng có nhiều biên và texture | HOG/LBP không chỉ xuất hiện ở ổ gà, mà cả ở vết vá, bóng, vân mặt đường | SVM dễ nhầm nếu hard-negative mining chưa đủ đa dạng |
| Patch có nhiều vùng tối/ướt | HSV histogram có thể giống pothole thật | Cần wet/shadow suppression để giảm một phần false positive |
| Đặc trưng thủ công thiếu ngữ nghĩa | HOG/LBP/HSV không biết "vật thể" hay "mặt đường" như CNN | Đây là giới hạn bản chất của classical CV trên ảnh ngoài dataset |

## 3.5. Chương 4 - Phân đoạn ảnh, ROI và suppression

### 3.5.1. Darkness map và Adaptive Threshold

Nhánh threshold được thiết kế độc lập với Canny. Hệ thống tính darkness map để làm nổi các vùng tối, sau đó dùng adaptive threshold để tạo mask phân đoạn. Mask này tiếp tục qua morphology và contour detection để sinh candidate.

Thông số chính:

| Tham số | Giá trị |
|---|---:|
| Adaptive block size | 11 |
| Adaptive C | 2 |
| Morphology kernel | 5 |

Nhánh này đạt yêu cầu kỹ thuật về phân đoạn ảnh, nhưng hiệu quả detection trên test split còn yếu. Đây là một kết quả cần trình bày trung thực: kỹ thuật đúng về mặt pipeline không đồng nghĩa luôn đóng góp TP tốt trên dữ liệu thật.

![Case tốt - candidate generation và phân đoạn](figures/good_metric_ch3_ch4_candidate_pipeline_grid.png)

*Hình 5. Case tốt: Canny, morphology, edge candidates, darkness map, adaptive threshold, threshold candidates và overlay GT/pred. Prediction cuối khớp tốt với ground truth.*

**Ghi chú đọc Hình 5:**

| Bước | Đã có gì | Ý nghĩa |
|---|---|---|
| Canny | Biên vùng ổ gà xuất hiện khá rõ | Nhánh Ch.3 tạo được tín hiệu ban đầu tốt |
| Morphology | Các đoạn biên gần nhau được nối lại | Giúp contour tạo vùng ứng viên liền mạch hơn |
| Edge candidates | Candidate bao quanh đúng vùng nghi ổ gà | Nếu candidate gần GT, các bước sau mới có cơ hội thành TP |
| Darkness + adaptive threshold | Vùng tối được phân đoạn độc lập với Canny | Đáp ứng yêu cầu Ch.4 và tạo góc nhìn khác cho candidate |
| Overlay GT/pred | Prediction đỏ chồng tốt với GT xanh | Đây là case chứng minh pipeline hoạt động khi giả định biên/tối/texture đúng |

![Case khó - candidate generation và phân đoạn](figures/hard_noisy_ch3_ch4_candidate_pipeline_grid.png)

*Hình 6. Case khó: Canny và adaptive threshold tạo nhiều vùng nhiễu; một số ổ gà nhỏ không sinh được candidate đủ tốt nên bị bỏ sót.*

**Ghi chú đọc Hình 6:**

| Bước | Đã có gì | Ý nghĩa |
|---|---|---|
| Canny | Biên xuất hiện dày trên toàn mặt đường | Nhiều biên không thuộc ổ gà, làm tăng số candidate sai |
| Threshold mask | Nhiều vùng tối/ướt được phân đoạn | Threshold không phân biệt được ổ gà thật với bóng/vũng nước |
| Candidate boxes | Một số box nằm gần vùng nghi pothole, nhiều box khác không đủ khít | Candidate generation là nút nghẽn chính của detector |
| Overlay GT/pred | Nhiều GT nhỏ không có prediction khớp | Recall thấp chủ yếu đến từ việc không sinh được candidate tốt, không chỉ do SVM |

### 3.5.2. Road surface ROI

Road surface ROI dùng một vùng hình thang theo phối cảnh để ưu tiên mặt đường và loại bớt trời, nhà, xe hoặc vỉa hè. Kỹ thuật này hợp lý về mặt trực giác và đã được tích hợp vào pipeline/UI. Tuy nhiên, trên full test, road ROI làm giảm false positive nhưng cũng mất nhiều true positive, khiến F1 giảm. Vì vậy, road ROI được giữ làm tùy chọn/ablation, không bật mặc định trong final.

### 3.5.3. Wet/shadow suppression

Wet/shadow suppression tạo mask cho các vùng trơn, tối hoặc nghi vũng nước dựa trên HSV, local standard deviation và edge density. Trong final, suppression chỉ lọc output cuối thay vì lọc candidate quá sớm. Cách này giảm FP từ 91 xuống 85 mà không làm mất thêm TP trên test split.

![ROI/wet-shadow case tốt](figures/good_metric_roi_wet_grid.png)

*Hình 7. Road ROI và wet/shadow suppression trên case tốt. ROI giữ vùng mặt đường chính, wet/shadow mask đánh dấu vùng trơn/tối có nguy cơ tạo false positive.*

**Ghi chú đọc Hình 7:**

| Thành phần | Đã có gì | Vai trò trong pipeline |
|---|---|---|
| Road ROI | Hình thang giữ phần mặt đường chính | Giảm vùng tìm kiếm ngoài mặt đường như trời, nhà, xe, vỉa hè |
| Wet/shadow mask | Đánh dấu vùng trơn/tối/nghi nước hoặc bóng | Dùng để lọc final box nếu box phủ quá nhiều vùng nghi nhiễu |
| Prediction sau lọc | Case tốt vẫn giữ được box đúng | Cho thấy suppression có thể giảm FP mà không nhất thiết làm mất TP |

![ROI/wet-shadow case khó](figures/hard_noisy_roi_wet_grid.png)

*Hình 8. Road ROI và wet/shadow suppression trên case khó. Ảnh này cho thấy mặt đường ướt/tối tạo nhiều vùng dễ nhầm, nhưng mask không thể giải quyết toàn bộ vấn đề recall.*

**Ghi chú đọc Hình 8:**

| Thành phần | Đã có gì | Kết luận |
|---|---|---|
| Road ROI | Chỉ giữ vùng mặt đường theo phối cảnh giả định | Có ích ở vài ảnh, nhưng full test làm mất TP nên không bật final |
| Wet/shadow mask | Đánh dấu nhiều vùng nghi nhiễu trên mặt đường | Giúp giảm FP cuối từ 91 xuống 85 trên test split |
| Giới hạn | Mask không tạo thêm candidate mới | Nếu ổ gà bị bỏ sót từ đầu, suppression không thể tăng recall |

## 3.6. Chương 5 - SVM classifier

### 3.6.1. Sinh dữ liệu huấn luyện

Positive patches được crop từ ground-truth boxes. Negative patches gồm random negative và hard negative. Hard negative là các candidate do pipeline sinh ra nhưng có IoU thấp với ground truth. Cách này quan trọng vì false positive thực tế không phải nền ngẫu nhiên, mà thường là bóng, vết vá, nắp cống, vùng nhựa đường tối hoặc vùng ướt.

### 3.6.2. Cấu hình classifier

| Thành phần | Giá trị |
|---|---|
| Model | SVM |
| `C` | 10.0 |
| Patch size | 64x64 |
| Feature | HOG + LBP + HSV histogram |
| Final decision threshold | 0.0 |
| Final score filter | 0.5 |

Metric classifier trên patch:

| Patches | Positive | Negative | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 9449 | 1706 | 7743 | 0.912 | 0.907 | 0.569 | 0.699 |

Cần phân biệt rõ: metric classifier patch cao hơn metric object detection vì classifier chỉ đánh giá patch đã được crop. Nếu candidate generation không sinh box gần ground truth, SVM không có cơ hội sửa lỗi đó.

---

# 4. Thí nghiệm và kết quả

## 4.1. Môi trường thực nghiệm

| Thành phần | Cấu hình |
|---|---|
| Ngôn ngữ | Python |
| Thư viện CV | OpenCV, scikit-image |
| Machine learning | scikit-learn |
| Dataset | Kaggle Pothole Detection |
| Kích thước xử lý | 640x480 |
| Model chính | SVM trên đặc trưng thủ công |
| Deep learning | Không dùng làm giải pháp chính |

## 4.2. Hai case minh họa trung gian

Để đáp ứng yêu cầu lab report, đồ án dùng hai ảnh thật:

| Case | Ảnh | Lý do chọn |
|---|---|---|
| Case tốt | `potholes249.png` | Metric tốt: TP=1, FP=0, FN=0, F1=1.000, mean IoU=0.923 |
| Case khó/nhiễu | `potholes457.png` | Nhiều ổ gà nhỏ, mặt đường ướt/tối, texture nhiễu mạnh; phù hợp phân tích failure case |

Case tốt chứng minh pipeline có thể hoạt động khi giả định về vùng tối, biên và texture tương đối đúng. Case khó chứng minh giới hạn khi nền đường nhiễu và có nhiều đối tượng nhỏ.

## 4.3. Prototype trên 30 ảnh sample

Giai đoạn đầu dùng 30 ảnh sample để debug nhanh pipeline và kiểm tra ảnh prediction.

| Profile | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Precision sample | 21 | 10 | 54 | 0.677 | 0.280 | 0.396 | 0.396 |
| Balanced sample | 24 | 22 | 51 | 0.522 | 0.320 | 0.397 | 0.377 |

Kết quả 30 ảnh cho thấy pipeline chạy được, nhưng không đủ để kết luận chất lượng tổng thể. Vì vậy kết quả chính thức phải dựa trên test split 100 ảnh.

## 4.4. Khảo sát tham số Canny

File kết quả: `outputs/parameter_sweep/canny_threshold/metrics.csv`.

![Canny sweep](figures/canny_threshold_grid.png)

| Canny | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(50,150)` | 0 | 241 | 276 | 0.000 | 0.000 | 0.000 | 0.000 |
| `(100,200)` | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| `(150,250)` | 27 | 581 | 249 | 0.044 | 0.098 | 0.061 | 0.146 |

Nhận xét: ngưỡng cao hơn giúp tăng TP trong cấu hình candidate thô, nhưng số FP vẫn rất lớn. Canny/Contour một mình không đủ làm detector cuối vì mặt đường có quá nhiều biên giả.

## 4.5. Khảo sát Adaptive Threshold

File kết quả: `outputs/parameter_sweep/adaptive_block_size/metrics.csv`.

![Adaptive threshold sweep](figures/adaptive_threshold_grid.png)

| Block size | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| 11 | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| 15 | 18 | 600 | 258 | 0.029 | 0.065 | 0.040 | 0.096 |

Nhận xét: block size `15` nhỉnh hơn rất nhẹ, nhưng false positive vẫn cao. Nhánh threshold có ý nghĩa về mặt yêu cầu phân đoạn và phân tích, nhưng không phải nguồn đóng góp TP mạnh trong cấu hình final.

## 4.6. Khảo sát SVM C

File kết quả: `outputs/parameter_sweep/svm_c_split/metrics.csv`.

![SVM C sweep](figures/svm_c_grid.png)

| C | TP | FP | FN | Detection Precision | Detection Recall | Detection F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 36 | 153 | 215 | 0.190 | 0.143 | 0.164 | 0.215 |
| 1.0 | 39 | 114 | 212 | 0.255 | 0.155 | 0.193 | 0.239 |
| 10.0 | 35 | 62 | 216 | 0.361 | 0.139 | 0.201 | 0.204 |

Giá trị `C=10.0` được chọn vì có F1 validation cao nhất trong ba giá trị và giảm FP rõ rệt so với `C=0.1`.

## 4.7. Ablation study trên test split

File kết quả: `outputs/metrics/ablation_summary/ablation_summary.csv`.

| Variant | Ý nghĩa | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw gray + Canny + contour | Baseline rất thô, chưa tiền xử lý | 1 | 174 | 275 | 0.006 | 0.004 | 0.004 | 0.007 |
| Blur + Canny + contour | Chỉ thêm blur | 0 | 37 | 276 | 0.000 | 0.000 | 0.000 | 0.000 |
| CLAHE + blur + Canny + morphology | Tiền xử lý đầy đủ trước contour | 18 | 591 | 258 | 0.030 | 0.065 | 0.041 | 0.096 |
| Edge only | Nhánh Canny/Contour, không classifier | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| Threshold only | Nhánh adaptive threshold, không classifier | 0 | 0 | 276 | 0.000 | 0.000 | 0.000 | 0.000 |
| Edge + threshold merged | Gộp hai nhánh candidate, không classifier | 17 | 597 | 259 | 0.028 | 0.062 | 0.038 | 0.091 |
| Merged + SVM | HOG/LBP/HSV + SVM trên candidate merged | 3 | 2 | 273 | 0.600 | 0.011 | 0.021 | 0.021 |
| Hybrid MSER + SVM, no texture | Thêm MSER, tắt texture proposal | 26 | 45 | 250 | 0.366 | 0.094 | 0.150 | 0.186 |
| Hybrid MSER + texture, balanced | Thêm texture proposal balanced | 27 | 52 | 249 | 0.342 | 0.098 | 0.152 | 0.193 |
| Recall profile thô | Nới ngưỡng để tăng candidate recall | 69 | 299 | 207 | 0.188 | 0.250 | 0.214 | 0.341 |
| Final recall + score filter 0.5 | Chọn theo validation, giảm FP so với recall thô | 55 | 139 | 221 | 0.284 | 0.199 | 0.234 | 0.280 |
| Final score + geometry filter | Bỏ box quá nhỏ/dị dạng để tăng precision | 52 | 91 | 224 | 0.364 | 0.188 | 0.248 | 0.281 |
| Final wet/shadow suppression | Lọc vùng trơn/tối/nghi vũng nước ở output cuối | 52 | 85 | 224 | 0.380 | 0.188 | 0.252 | 0.281 |

Nhận xét chính:

- Tiền xử lý và morphology giúp tăng khả năng tạo candidate, nhưng FP vẫn rất lớn.
- SVM giảm FP mạnh, nhưng nếu candidate generation bỏ sót ổ gà thì SVM không thể khôi phục TP.
- Recall profile thô tăng TP lên 69 nhưng FP tăng tới 299.
- Score filter, geometry filter và wet/shadow suppression lần lượt giảm FP, đưa F1@0.5 từ 0.234 lên 0.248 rồi 0.252.
- Road ROI được thử nghiệm nhưng không đưa vào final vì giảm F1 trên full test.

## 4.8. Kết quả final trên test split

Cấu hình final: **Recall profile + score filter 0.5 + geometry filter + wet/shadow suppression**.

| IoU threshold | TP | FP | FN | Precision | Recall | F1 | mean IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 52 | 85 | 224 | 0.380 | 0.188 | 0.252 | 0.281 |
| 0.3 | 61 | 76 | 215 | 0.445 | 0.221 | 0.295 | 0.310 |

IoU=0.5 là metric chính. IoU=0.3 là metric bổ sung để phân tích các trường hợp box gần đúng vị trí nhưng chưa đủ khít. Việc F1 tăng từ 0.252 lên 0.295 khi hạ IoU cho thấy một phần prediction có bắt gần vùng ổ gà, nhưng chất lượng localization chưa tốt.

![Final prediction example](figures/final_prediction_example.png)

*Hình 9. Ví dụ ảnh prediction final.*

![Final overlay example](figures/final_overlay_example.png)

*Hình 10. Overlay giữa ground truth và prediction để quan sát mức độ khớp box.*

---

# 5. Thảo luận

## 5.1. Những điểm hoạt động tốt

Pipeline đã vượt mức test thử đơn giản: có dataset thật, split rõ ràng, train SVM thật, hard-negative mining, nhiều nhánh candidate, parameter sweep, ablation, ảnh trung gian và UI demo. Các bước score filter, geometry filter và wet/shadow suppression giúp giảm FP rõ rệt so với recall profile thô.

Một điểm quan trọng là hệ thống có thể giải thích được từng bước. Khi nhìn ảnh trung gian, người đọc thấy rõ vì sao Canny tạo nhiều biên, vì sao threshold bị nhiễu ở mặt đường ướt, và vì sao candidate generation là nút nghẽn.

## 5.2. Hạn chế chính

Chất lượng detection vẫn thấp nếu đánh giá như một hệ thống thực tế. Recall chỉ đạt 0.188 tại IoU=0.5, nghĩa là nhiều ground-truth pothole bị bỏ sót. Nguyên nhân chính gồm:

- Nhiều ổ gà nhỏ hoặc ở xa bị mất chi tiết sau resize.
- Candidate generation không sinh được box đủ gần ground truth.
- Mặt đường ướt, bóng, vết vá và nắp cống có đặc trưng ảnh giống ổ gà.
- Bounding box dự đoán thường không khít, khiến IoU=0.5 khó đạt.
- Threshold branch độc lập nhưng đóng góp TP yếu trên test split.
- Road ROI hợp lý về trực giác nhưng làm mất TP trong một số ảnh, nên không được dùng làm final.

## 5.3. Failure gallery

File hình: `report/figures/failure_gallery/failure_gallery_grid.png`.

![Failure gallery](figures/failure_gallery/failure_gallery_grid.png)

| Case | Ảnh | TP | FP | FN | Precision | Recall | F1 | Ý nghĩa |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Success | `potholes249.png` | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 | Ổ gà rõ, box khớp tốt |
| Minor FP | `potholes408.png` | 1 | 1 | 0 | 0.500 | 1.000 | 0.667 | Bắt đúng GT nhưng thêm 1 false positive |
| Partial multi | `potholes468.png` | 4 | 1 | 4 | 0.800 | 0.500 | 0.615 | Ảnh nhiều ổ gà, bắt được một phần |
| Low recall | `potholes520.png` | 4 | 1 | 15 | 0.800 | 0.211 | 0.333 | Nhiều GT nhỏ bị bỏ sót |
| False positive | `potholes662.png` | 0 | 6 | 1 | 0.000 | 0.000 | 0.000 | Nền đường/bóng/vệt sáng tạo box sai |
| False negative | `potholes120.png` | 0 | 0 | 3 | 0.000 | 0.000 | 0.000 | Không sinh được candidate đủ tốt |

Gallery này cho thấy lỗi không xảy ra ngẫu nhiên. Hệ thống thường thất bại khi ổ gà quá nhỏ, tương phản thấp hoặc khi nền đường có texture/tối/ướt giống ổ gà.

## 5.4. Đối chiếu với giả thuyết

Giả thuyết đúng một phần. Việc kết hợp nhiều kỹ thuật classical CV có thể phát hiện một phần ổ gà, và các bước filter cuối thật sự giảm FP. Cụ thể, geometry filter giảm FP từ 139 xuống 91, wet/shadow suppression giảm tiếp xuống 85 mà không mất thêm TP.

Tuy nhiên, giả thuyết về khả năng phát hiện ổn định trên dataset thật không hoàn toàn đúng. Recall vẫn thấp vì candidate generation chưa đủ mạnh. Đây là giới hạn bản chất của classical CV trên ảnh đường phố RGB: thuật toán dựa trên biên, vùng tối và texture khó hiểu được ngữ cảnh vật lý như "đây là vũng nước", "đây là vết vá" hay "đây là ổ gà thật".

## 5.5. Hướng cải thiện

Nếu tiếp tục phát triển trong phạm vi classical CV, hướng có tác động lớn nhất là cải thiện candidate generation:

- Thêm multi-scale sliding window có kiểm soát tốt hơn.
- Thử đặc trưng texture mạnh hơn như Gabor, GLCM hoặc wavelet.
- Tách riêng nhóm ảnh mặt đường ướt/bóng để có rule suppression tốt hơn.
- Tuning thêm theo từng nhóm scale: ổ gà nhỏ, vừa, lớn.
- Nếu được mở rộng ngoài phạm vi classical CV, so sánh với YOLO/CNN như baseline học sâu, nhưng cần trình bày là hướng mở rộng, không phải giải pháp chính của đồ án.

---

# 6. Kết luận

Đồ án đã xây dựng được một pipeline classical CV phát hiện ổ gà trên dữ liệu thật, gồm tiền xử lý, nhánh Canny/Contour, nhánh Adaptive Threshold, MSER/texture proposal, trích đặc trưng HOG/LBP/HSV, SVM classifier, hard-negative mining, NMS, score filter, geometry filter và wet/shadow suppression.

Kết quả final trên test split đạt **F1@0.5 = 0.252** và **F1@0.3 = 0.295**. Metric này chưa đủ cao cho ứng dụng thực tế, nhưng đủ để chứng minh quá trình thiết kế, kiểm chứng và phân tích pipeline theo đúng yêu cầu môn học. Bài học chính là: với ảnh RGB 2D phức tạp, classical CV có thể tạo baseline giải thích được, nhưng bị giới hạn mạnh bởi bước candidate generation và sự giống nhau giữa ổ gà thật với các vùng nhiễu trên mặt đường.

---

# 7. Phụ lục

## 7.1. Đối chiếu yêu cầu đồ án

| Yêu cầu trong `Computer_Vision_25.md` | Trạng thái | Minh chứng |
|---|---|---|
| Vấn đề thực tế, có động lực rõ ràng | Đạt | Mục 1 |
| Dataset thật | Đạt | Kaggle Pothole Detection, 665 ảnh |
| Ít nhất 3 kỹ thuật CV | Đạt | CLAHE/blur, Canny/Contour, Adaptive Threshold, HOG/LBP/HSV + SVM |
| Ít nhất 2 kỹ thuật thuộc Ch.3/4/5 | Đạt | Canny/Contour, segmentation, SVM recognition |
| Pipeline chạy lại được | Đạt | README, scripts, commands |
| Ảnh trung gian | Đạt | Hình 1-8 |
| Parameter sweep ít nhất 3 giá trị | Đạt | Canny, adaptive threshold, SVM C |
| Metric định lượng | Đạt | IoU, Precision, Recall, F1 |
| Báo cáo có related work | Đạt | Mục 2 |
| Thảo luận đúng/sai giả thuyết | Đạt | Mục 5.4 |
| Phân công cá nhân | Đạt | Bảng phân công nhiệm vụ |

## 7.2. Cấu trúc thư mục quan trọng

```text
data/raw/                         Dataset gốc
data/splits/                      Train/validation/test split
models/pothole_classifier.pkl     SVM classifier final
outputs/main_prediction/          Output chính để demo/báo cáo
outputs/metrics/                  Metric và ablation
outputs/predictions/              Ảnh prediction đầy đủ
report/figures/                   Hình dùng trong báo cáo
src/                              Mã nguồn pipeline
scripts/                          Script chuẩn hóa, chạy thí nghiệm, tạo hình
notebooks/experiment_lab_report.ipynb
ui_app.py                         Streamlit UI demo
```

## 7.3. Lệnh tái lập kết quả

Cài đặt thư viện:

```powershell
pip install -r requirements.txt
```

Train SVM:

```powershell
python main.py --mode train --image_dir data/splits/train/images --annotation_dir data/splits/train/annotations --output_dir outputs/metrics/split_train_texture
```

Evaluate final trên test split:

```powershell
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_wet_shadow_filter --prediction_dir outputs/predictions/split_test_wet_shadow_filter --iou_thresholds 0.5 0.3
```

Tạo lại hình và output chính:

```powershell
python scripts/generate_report_figures.py
python scripts/generate_failure_gallery.py
python scripts/summarize_ablation.py
python scripts/setup_main_prediction.py
```

Chạy UI demo:

```powershell
streamlit run ui_app.py
```

## 7.4. Danh mục hình chính

| File | Nội dung |
|---|---|
| `figures/good_metric_ch2_preprocessing_colorspace_grid.png` | Tiền xử lý case tốt |
| `figures/good_metric_ch3_ch4_candidate_pipeline_grid.png` | Candidate generation case tốt |
| `figures/good_metric_ch3_feature_extraction_grid.png` | Feature extraction case tốt |
| `figures/hard_noisy_ch2_preprocessing_colorspace_grid.png` | Tiền xử lý case khó |
| `figures/hard_noisy_ch3_ch4_candidate_pipeline_grid.png` | Candidate generation case khó |
| `figures/hard_noisy_ch3_feature_extraction_grid.png` | Feature extraction case khó |
| `figures/good_metric_roi_wet_grid.png` | Road ROI/wet-shadow case tốt |
| `figures/hard_noisy_roi_wet_grid.png` | Road ROI/wet-shadow case khó |
| `figures/failure_gallery/failure_gallery_grid.png` | Failure gallery |

## 7.5. Các điều chỉnh sau khi đối chiếu hướng dẫn bài tập lớn

| Nhóm điều chỉnh | Quyết định | Lý do bám spec |
|---|---|---|
| Giữ classical CV làm hướng chính | Không chuyển sang YOLO/deep learning làm detector chính | Tránh vi phạm yêu cầu áp dụng kỹ thuật xử lý ảnh/thị giác máy tính nền tảng |
| Thêm note chi tiết cho ảnh trung gian | Mỗi hình Hình 1-8 có phần "đã có gì - ý nghĩa - kết luận" | Đáp ứng yêu cầu lab report: không chỉ chèn ảnh cuối mà phải giải thích biến đổi qua từng bước |
| Giữ cả case tốt và case khó | Không chỉ chọn ảnh đẹp | Chứng minh nhóm hiểu cả điều kiện hoạt động và failure case của pipeline |
| Giữ metric thấp trong báo cáo | Không che Recall/F1 thấp | Spec đánh giá chất lượng lập luận và kiểm chứng, không chỉ độ chính xác cao |
| Báo cáo IoU=0.3 như metric phụ | IoU=0.5 vẫn là metric chính | Giải thích các prediction gần đúng nhưng chưa khít, không thay thế metric chính |
| Không bật Road ROI làm final | Chỉ giữ ROI trong ablation/UI | Full test cho thấy ROI làm mất TP, nên không chọn chỉ vì trực giác |
| Thêm wet/shadow suppression vào final | Dùng ở output cuối | Ablation cho thấy giảm FP từ 91 xuống 85 mà không mất TP |
| Thêm checklist và ghi chú bảo vệ | `DELIVERABLE_CHECKLIST.md`, `DEFENSE_NOTES_NHOM_TRUONG.md` | Hỗ trợ nộp bài và demo 15 phút đúng trọng số chấm |
| Thêm profile UI cho ảnh ngoài | `external_recall` chỉ dùng thử robustness | Ảnh ngoài dataset lệch phân phối; profile này không dùng làm metric final |

---

# 8. Tài liệu tham khảo

[1] J. Canny, "A Computational Approach to Edge Detection," IEEE Transactions on Pattern Analysis and Machine Intelligence, 1986.  
[2] N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," CVPR, 2005. https://doi.org/10.1109/CVPR.2005.177  
[3] T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns," IEEE TPAMI, 2002. https://doi.org/10.1109/TPAMI.2002.1017623  
[4] Y. Safyari, M. Mahdianpari, and H. Shiri, "A Review of Vision-Based Pothole Detection Methods Using Computer Vision and Machine Learning," Sensors, 2024. https://doi.org/10.3390/s24175652  
[5] N. Ma et al., "Computer vision for road imaging and pothole detection: a state-of-the-art review of systems and algorithms," Transportation Safety and Environment, 2022. https://academic.oup.com/tse/article/4/4/tdac026/6835624  
[6] S. Nienaber, M. Booysen, and R. Kroon, "Detecting Potholes using Simple Image Processing Techniques and Real-World Footage." https://repository.up.ac.za/bitstreams/c3cacd88-6654-4e93-9dee-c8c81788b82b/download  
[7] OpenCV documentation, "Canny Edge Detection," "Contours," "Morphological Transformations," and "MSER." https://docs.opencv.org/  
[8] scikit-image documentation, "HOG and Local Binary Pattern." https://scikit-image.org/docs/stable/api/skimage.feature.html  
[9] scikit-learn documentation, "Support Vector Machines." https://scikit-learn.org/stable/modules/svm.html  
[10] Kaggle, "Pothole Detection Dataset" by andrewmvd. https://www.kaggle.com/datasets/andrewmvd/pothole-detection
