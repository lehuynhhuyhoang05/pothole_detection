# Ghi chú vấn đáp cho nhóm trưởng - Lê Huỳnh Huy Hoàng

File này dùng để ôn bảo vệ đồ án. Mục tiêu là nắm được toàn bộ pipeline từ tổng thể đến chi tiết, đặc biệt là phần nhóm trưởng phụ trách: kiến trúc hệ thống, SVM/HOG/LBP/HSV, hard-negative mining, đánh giá định lượng, ablation, UI demo và phản biện.

---

## 1. Tóm tắt đồ án trong 60 giây

Đồ án giải quyết bài toán phát hiện ổ gà trên ảnh đường phố RGB bằng pipeline classical computer vision. Đầu vào là ảnh đường, đầu ra là các bounding box dự đoán vị trí ổ gà. Hệ thống không dùng deep learning làm giải pháp chính; thay vào đó kết hợp các bước xử lý ảnh có thể giải thích được: resize, CLAHE, Gaussian blur, Canny/Contour, Adaptive Threshold, MSER, texture proposal, trích đặc trưng HOG/LBP/HSV, phân loại bằng SVM, sau đó lọc bằng NMS, score filter, geometry filter và wet/shadow suppression.

Dataset chính là Kaggle Pothole Detection của `andrewmvd`, gồm 665 ảnh thật và 1740 bounding box. Dữ liệu được chia thành train/validation/test: 465/100/100 ảnh. Trên test split, cấu hình final đạt Precision = 0.380, Recall = 0.188, F1 = 0.252 tại IoU = 0.5; khi đánh giá thêm tại IoU = 0.3, F1 = 0.295. Kết quả chưa cao nếu so với deep learning, nhưng phù hợp mục tiêu môn học vì pipeline có ảnh trung gian, có khảo sát tham số, có ablation, có metric và có phân tích giới hạn trung thực.

Điểm cần nói khi bị hỏi: đây là bài toán object detection/localization, không phải classification ảnh. Một box chỉ được tính đúng khi vừa phát hiện đúng vùng ổ gà vừa chồng đủ tốt với ground truth theo IoU.

---

## 2. Đồ án đáp ứng yêu cầu môn như thế nào

Theo `Computer_Vision_25.md`, bài tập lớn được chấm dựa trên chất lượng lập luận, lựa chọn kỹ thuật, pipeline chạy lại được, ảnh trung gian, khảo sát tham số, metric định lượng và khả năng thảo luận kết quả. Đồ án đáp ứng như sau:

| Yêu cầu | Cách đồ án đáp ứng |
|---|---|
| Vấn đề thực tế | Phát hiện ổ gà trên ảnh đường phố, có ý nghĩa với an toàn giao thông và bảo trì hạ tầng |
| Dữ liệu thật | Kaggle Pothole Detection, ảnh thật, Pascal VOC bounding box |
| Ít nhất 3 kỹ thuật CV | CLAHE/Gaussian blur, Canny/Contour, Adaptive Threshold, HOG/LBP/HSV + SVM |
| Ít nhất 2 kỹ thuật Ch.3/4/5 | Ch.3 Canny/edge; Ch.4 segmentation/contour; Ch.5 SVM classification |
| Pipeline chạy lại được | `README.md`, `main.py`, `scripts/`, `config.yaml` |
| Ảnh trung gian | `report/figures/`, UI hiển thị Canny, threshold mask, final prediction |
| Parameter sweep | Canny threshold, adaptive threshold, SVM C |
| Metric định lượng | Precision, Recall, F1, IoU tại 0.5 và 0.3 |
| Thảo luận giới hạn | Có failure gallery, ablation, giải thích false positive/false negative |
| Đóng góp cá nhân | Bảng phân công, `TEAM_CONTRIBUTION_GUIDE.md`, phần nhóm trưởng nắm pipeline/metric/demo |

Điểm mạnh khi bảo vệ: không nói "model rất chính xác", mà nói "pipeline được thiết kế đúng phạm vi classical CV, có kiểm chứng thực nghiệm, chỉ ra rõ bước nào có đóng góp và bước nào là giới hạn".

---

## 3. Bản chất bài toán

### 3.1. Đây là object detection, không phải classification

Classification ảnh chỉ cần trả lời ảnh có ổ gà hay không. Detection khó hơn vì phải trả lời ổ gà nằm ở đâu bằng bounding box. Vì vậy có hai điều kiện để một dự đoán được tính đúng:

1. Dự đoán đúng lớp `pothole`.
2. Bounding box dự đoán phải chồng đủ tốt với ground truth theo ngưỡng IoU.

Ví dụ: model nhìn đúng vùng ổ gà nhưng vẽ box lệch, quá nhỏ hoặc quá dài thì vẫn có thể bị tính là false positive, đồng thời ground truth tương ứng vẫn là false negative. Đây là lý do nhiều ảnh nhìn bằng mắt có vẻ "bắt được ổ gà", nhưng TP vẫn ít.

### 3.2. Vì sao bài toán khó với classical CV

Ổ gà không có hình dạng cố định. Có ổ gà tối, có ổ gà chứa nước, có ổ gà bị bóng che, có ổ gà chỉ là vùng nứt nhỏ. Nền đường cũng rất nhiễu: vết vá nhựa, bóng cây, vũng nước, nắp cống, vạch sơn, xe, người, lề đường. Classical CV thường dựa trên giả định về biên, màu, texture hoặc hình học, nhưng các giả định này dễ bị phá vỡ trên ảnh ngoài thực tế.

Điểm cần nhấn mạnh: kết quả thấp không đồng nghĩa pipeline sai. Nó cho thấy giả thuyết classical CV chỉ đúng một phần trên dataset thật có nhiễu mạnh.

---

## 4. Luồng chạy tổng thể

Luồng chính nằm ở `src/pipeline.py`, các module con nằm trong `src/`.

```text
Ảnh RGB đầu vào
  -> resize 640x480
  -> CLAHE + Gaussian blur
  -> sinh candidate bằng nhiều nhánh:
       1. Canny/Contour
       2. Adaptive Threshold / darkness map
       3. MSER
       4. Texture / edge-density window
  -> lọc candidate sơ bộ bằng hình học
  -> trích đặc trưng HOG/LBP/HSV cho từng candidate
  -> SVM phân loại pothole / non-pothole
  -> gộp box bằng NMS
  -> score filter + geometry filter
  -> wet/shadow suppression
  -> ảnh prediction + bảng box + metric nếu có ground truth
```

Tư duy thiết kế: classical CV khó sinh box hoàn hảo ngay từ đầu, nên pipeline chia thành hai pha. Pha 1 sinh nhiều candidate để không bỏ sót ổ gà. Pha 2 dùng SVM và filter để loại bớt candidate sai.

---

## 5. Giải thích từng bước kỹ thuật

### 5.1. Resize về 640x480

Mục đích là chuẩn hóa kích thước ảnh để tham số Canny, contour, sliding window và box filter hoạt động ổn định hơn. Nếu ảnh quá lớn, kernel và threshold sẽ không cùng ý nghĩa; nếu ảnh quá nhỏ, chi tiết ổ gà dễ mất. 640x480 là mức cân bằng: đủ chi tiết để nhìn texture, nhưng chạy nhanh để demo và sweep.

Khi bị hỏi "tại sao không giữ ảnh gốc?": vì dataset có kích thước ảnh khác nhau. Classical CV phụ thuộc mạnh vào scale, nên cần chuẩn hóa trước.

### 5.2. CLAHE

CLAHE tăng tương phản cục bộ. Ổ gà thường khác vùng đường xung quanh ở độ sáng, nhưng ánh sáng trên ảnh đường rất không đều. Histogram equalization toàn ảnh có thể làm cháy sáng hoặc tăng nhiễu quá mạnh; CLAHE chia ảnh thành các vùng nhỏ và giới hạn mức khuếch đại tương phản, nên phù hợp hơn.

Ý nghĩa trên ảnh trung gian: sau CLAHE, vùng nứt, mép ổ gà và cấu trúc mặt đường hiện rõ hơn. Giới hạn là nó cũng có thể làm nổi cả nhiễu như đá dăm, vết vá, bóng cây.

### 5.3. Gaussian blur

Gaussian blur giảm nhiễu cao tần trước khi chạy Canny hoặc threshold. Nếu không blur, Canny bắt quá nhiều cạnh nhỏ trên mặt đường, dẫn đến rất nhiều contour giả. Nếu blur quá mạnh, mép ổ gà bị mờ và mất candidate.

Khi bị hỏi "blur có làm mất chi tiết không?": có, nên blur chỉ dùng kernel vừa phải. Đây là trade-off giữa giảm nhiễu và giữ biên.

### 5.4. Canny/Contour branch

Canny phát hiện biên dựa trên gradient cường độ sáng. Ổ gà thường có mép hoặc vùng chuyển sáng/tối, nên Canny có thể phát hiện đường biên. Sau đó contour grouping gom các cạnh thành vùng ứng viên.

Lý do dùng Canny:

- Dễ giải thích, đúng nội dung Ch.3.
- Cho ảnh trung gian rõ ràng.
- Phù hợp với giả định ổ gà có biên hoặc mép tối.

Giới hạn:

- Mặt đường cũng có rất nhiều cạnh giả.
- Bóng, vết nứt, vạch sơn, xe và lề đường đều tạo cạnh.
- Canny không hiểu ngữ nghĩa, chỉ thấy gradient.

### 5.5. Adaptive Threshold / darkness map

Nhánh threshold dựa trên giả định ổ gà thường tối hơn vùng xung quanh. Adaptive threshold dùng ngưỡng cục bộ thay vì một ngưỡng toàn ảnh, nên chịu được ảnh có ánh sáng không đều.

Lý do không dùng threshold toàn cục: cùng một ảnh có vùng sáng, vùng tối, bóng và phản xạ. Một ngưỡng cố định dễ làm mất ổ gà ở vùng tối hoặc bắt nhầm bóng ở vùng sáng.

Giới hạn:

- Vũng nước, bóng cây, vệt dầu và vùng nhựa đường đen cũng bị xem như ổ gà.
- Một số ổ gà chứa nước sáng hoặc bị phản chiếu lại không tối.

### 5.6. MSER proposal

MSER tìm các vùng ổn định theo thay đổi ngưỡng cường độ. Với ổ gà có vùng tối/tương phản rõ, MSER có thể sinh proposal tốt hơn contour thường.

Lý do thêm MSER: Canny/Contour có thể bị đứt biên; MSER dựa vào vùng ổn định nên bổ sung một hướng sinh candidate khác. Tuy nhiên MSER cũng dễ bắt nhầm vùng chữ, biển báo, vết tối hoặc vùng texture mạnh.

### 5.7. Texture / edge-density window

Texture proposal quét các cửa sổ trên vùng đường và ưu tiên vùng có mật độ cạnh/texture cao. Ổ gà thường có bề mặt gồ ghề, nứt, mép không đều; các đặc trưng texture giúp bổ sung candidate khi contour không khép kín.

Điểm quan trọng: texture branch giúp tăng recall vì nó tạo thêm cơ hội bắt ổ gà, nhưng cũng dễ tăng false positive. Vì vậy nó cần đi cùng SVM và filter cuối.

### 5.8. Road surface ROI

Road ROI cố gắng bỏ các vùng không phải mặt đường như trời, nhà, xe, lề đường. Về nguyên tắc, bước này giảm false positive ngoài mặt đường.

Vì sao không luôn bật mạnh trong final: trên dataset thật, ảnh có góc chụp rất đa dạng. Nếu ROI sai, nó cắt mất ổ gà thật và làm recall giảm. Do đó road ROI được xem là bước hỗ trợ/demo/ablation, không phải một phép màu.

### 5.9. Wet/shadow suppression

Wet/shadow suppression giảm nhầm lẫn với vùng ướt, bóng và phản xạ. Các vùng này thường tối, biên rõ và giống ổ gà về mặt pixel-level, nên dễ tạo false positive.

Lý do có bước này: nhiều ảnh failure cho thấy classical CV nhầm vũng nước/bóng với ổ gà. Bộ lọc này dùng các dấu hiệu về độ phủ vùng tối/ướt và độ mịn để loại bớt box đáng nghi.

Giới hạn: nếu ổ gà thật có nước hoặc nằm trong bóng, filter này có thể loại nhầm TP. Đây là trade-off precision-recall.

### 5.10. HOG/LBP/HSV feature extraction

Sau khi có candidate box, hệ thống cần quyết định candidate có phải ổ gà không. Vì không dùng deep learning, ta phải tự thiết kế đặc trưng.

HOG mô tả hướng gradient. Nó hữu ích vì ổ gà thường có mép, nứt, cấu trúc biên không đều.

LBP mô tả texture cục bộ. Nó hữu ích vì bề mặt ổ gà thường gồ ghề, khác vùng đường mịn hoặc vùng sơn.

HSV histogram mô tả màu sắc/độ sáng. Nó giúp phân biệt vùng tối, vùng nhựa đường, vùng nước/bóng ở mức thống kê màu.

Lý do dùng feature fusion: mỗi nhóm đặc trưng nhìn một khía cạnh khác nhau. HOG nhìn biên, LBP nhìn texture, HSV nhìn màu. Một đặc trưng đơn lẻ không đủ ổn định trên ảnh đường phố thật.

### 5.11. SVM classifier

SVM phân loại candidate thành pothole hoặc non-pothole dựa trên vector đặc trưng HOG/LBP/HSV. SVM phù hợp với đồ án vì:

- Là mô hình classical ML, không phải deep learning.
- Dễ giải thích hơn CNN.
- Hoạt động tốt với feature vector thủ công khi dữ liệu không quá lớn.
- Có thể điều chỉnh ngưỡng decision score để đổi precision/recall.

Khi bị hỏi "tại sao không dùng YOLO?": vì yêu cầu đồ án là thể hiện kiến thức xử lý ảnh/thị giác máy tính cổ điển. YOLO có thể cho metric cao hơn, nhưng sẽ biến bài thành dùng mô hình deep learning hộp đen, không phù hợp mục tiêu học phần.

### 5.12. Hard-negative mining

Hard-negative mining lấy những candidate bị model nhầm là pothole nhưng thật ra không phải, rồi đưa chúng vào tập negative để train lại. Đây là bước rất quan trọng vì ảnh đường có nhiều vùng giống ổ gà: bóng, vết vá, vũng nước, nắp cống.

Ý nghĩa: thay vì chỉ cho model học negative ngẫu nhiên dễ phân biệt, ta bắt model học từ các negative khó nhất. Nhờ vậy precision tăng rõ hơn so với SVM đơn giản.

### 5.13. NMS

NMS loại các box trùng lặp. Candidate generation thường tạo nhiều box quanh cùng một vùng. Nếu giữ hết, false positive tăng và ảnh prediction rất rối. NMS giữ box có score cao hơn và loại box chồng lấn nhiều.

Khi bị hỏi "NMS có làm mất TP không?": có thể, nếu hai ổ gà gần nhau hoặc box chồng nhau. Nhưng nếu không NMS, output nhiều box trùng và metric precision giảm.

### 5.14. Final score filter và geometry filter

Score filter loại box có confidence thấp. Geometry filter loại box có hình dạng/kích thước bất thường so với ổ gà thường gặp, ví dụ quá dài, quá cao, quá nhỏ hoặc nằm ở vùng ít hợp lý.

Hai filter này tăng precision, nhưng có thể giảm recall. Vì vậy final profile là một lựa chọn cân bằng: không cố bắt mọi thứ, mà giữ output đủ sạch để báo cáo và demo.

---

## 6. Phần Lê Huỳnh Huy Hoàng cần nắm sâu

### 6.1. Vai trò tổng thể

Lê Huỳnh Huy Hoàng là nhóm trưởng, nên phần cần nắm không chỉ là một module riêng mà là logic nối các module thành hệ thống hoàn chỉnh:

- Phát biểu mục tiêu/giả thuyết/tiêu chí thành công.
- Thiết kế pipeline tổng thể.
- Tích hợp candidate generation, feature extraction, SVM và post-processing.
- Chọn metric và giải thích IoU/Precision/Recall/F1.
- Chạy ablation để chứng minh bước nào có đóng góp.
- Chuẩn bị UI demo và cách xử lý khi ảnh ngoài dataset detect kém.
- Trả lời phản biện về vì sao metric thấp, vì sao không dùng deep learning, vì sao vẫn đạt mục tiêu môn.

### 6.2. Vì sao phần SVM/classifier quan trọng

Candidate generation chỉ trả ra "vùng nghi ngờ", không biết vùng đó thật sự là ổ gà hay không. Nếu chỉ dùng Canny/Contour, output có rất nhiều false positive. SVM đóng vai trò lớp quyết định thứ hai: nhìn đặc trưng của từng candidate và học ranh giới giữa pothole và non-pothole.

Điểm phải nói rõ: SVM không tự tìm vị trí ổ gà trên toàn ảnh. Nó chỉ phân loại các box đã được sinh ra. Vì vậy nếu candidate generation không tạo box gần ổ gà, SVM không có cơ hội sửa. Đây là nút nghẽn lớn nhất của pipeline.

### 6.3. Vì sao metric thấp dù ảnh demo đôi khi nhìn đúng

Có ba nguyên nhân chính:

1. Box lệch IoU: nhìn bằng mắt đúng vùng ổ gà nhưng box không chồng đủ với ground truth ở IoU 0.5.
2. Candidate thiếu: ổ gà thật không được sinh candidate tốt, SVM không có gì để phân loại.
3. Filter loại nhầm: để giảm false positive, score/geometry/wet-shadow filter có thể loại một số box thật.

Câu trả lời ngắn khi bị hỏi: "Model không chỉ bị giới hạn bởi classifier, mà bị giới hạn bởi cả candidate generation và độ chính xác hình học của box. Đây là khác biệt giữa phát hiện bằng mắt và tính TP theo IoU."

### 6.4. Vì sao dùng thêm IoU = 0.3

IoU = 0.5 là chuẩn chặt hơn. Với classical CV, box sinh từ contour/texture thường gần vùng ổ gà nhưng không khớp sát ground truth. IoU = 0.3 được dùng như metric bổ sung để chứng minh một số prediction có định vị gần đúng, dù chưa đạt chuẩn 0.5.

Không được nói IoU = 0.3 thay thế IoU = 0.5. Phải nói đây là metric phụ để phân tích localization quality.

### 6.5. Vì sao có nhiều profile: precision, balanced, recall, external_recall

Các profile là các cấu hình trade-off:

- `precision`: giữ box ít hơn, sạch hơn, nhưng bỏ sót nhiều ổ gà.
- `balanced`: cân bằng tương đối giữa số box và độ sạch.
- `recall`: cố bắt nhiều ổ gà hơn, chấp nhận false positive cao hơn.
- `external_recall`: dùng cho ảnh ngoài dataset để tăng khả năng thấy nhiều box hơn, nhưng không dùng làm metric final vì dễ tăng false positive.

Khi demo trước lớp: nên mở đầu bằng ảnh có ground truth trong dataset để có metric rõ. Ảnh upload ngoài chỉ dùng sau cùng như kiểm tra robustness, không dùng để khẳng định chất lượng định lượng.

### 6.6. Vì sao ablation quan trọng

Ablation chứng minh từng thay đổi có đóng góp thật hay không. Nếu chỉ trình bày final result, người chấm không biết pipeline được xây dựng có cơ sở hay chỉ thử may rủi.

Kết quả ablation cho thấy:

- Canny/Contour raw gần như không đủ vì FP nhiều và TP ít.
- SVM đơn giản có precision cao hơn nhưng recall rất thấp.
- Thêm hybrid proposal và texture giúp tăng số TP.
- Recall profile tăng khả năng bắt ổ gà nhưng kéo FP lên.
- Score/geometry/wet-shadow filter giúp làm output sạch hơn và tăng precision.

Kết luận nên nói: pipeline cải thiện dần có bằng chứng, nhưng giới hạn chính vẫn là sinh box và phân biệt nhiễu giống ổ gà.

---

## 7. Số liệu cần nhớ

### 7.1. Dataset

| Split | Số ảnh | Số box |
|---|---:|---:|
| Train | 465 | 1213 |
| Validation | 100 | 251 |
| Test | 100 | 276 |
| Tổng | 665 | 1740 |

### 7.2. Final metric trên test split

| IoU | TP | FP | FN | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 52 | 85 | 224 | 0.380 | 0.188 | 0.252 | 0.281 |
| 0.3 | 61 | 76 | 215 | 0.445 | 0.221 | 0.295 | 0.310 |

Cách đọc: tại IoU 0.5, trong các box model dự đoán thì khoảng 38% là đúng; trong toàn bộ ground truth thì model bắt được khoảng 18.8%. F1 = 0.252 là trung bình điều hòa giữa precision và recall.

### 7.3. Ablation rút gọn

| Phiên bản | Precision | Recall | F1 | Ý nghĩa |
|---|---:|---:|---:|---|
| Raw Canny/Contour | 0.006 | 0.004 | 0.004 | Biên thô không đủ để detect ổ gà |
| CLAHE + Canny + Morph | 0.030 | 0.065 | 0.041 | Tiền xử lý giúp có thêm TP nhưng FP rất nhiều |
| Merged SVM | 0.600 | 0.011 | 0.021 | SVM lọc sạch hơn nhưng quá khắt khe, recall thấp |
| Hybrid no texture | 0.366 | 0.094 | 0.150 | Kết hợp proposal cải thiện rõ |
| Hybrid texture balanced | 0.342 | 0.098 | 0.152 | Texture tăng candidate nhưng cũng thêm FP |
| Recall raw | 0.188 | 0.250 | 0.214 | Recall tăng nhưng output bẩn hơn |
| Final wet/shadow filter | 0.380 | 0.188 | 0.252 | Final cân bằng hơn, precision tốt hơn |

Điểm cần nói: final không phải metric cao tuyệt đối, nhưng tốt hơn baseline rất nhiều và có quá trình cải thiện có kiểm chứng.

---

## 8. Bản đồ source code

| File | Vai trò |
|---|---|
| `main.py` | CLI chính: train, predict, evaluate, sweep, visualize |
| `config.yaml` | Tham số pipeline mặc định |
| `src/pipeline.py` | Điều phối toàn bộ luồng xử lý một ảnh |
| `src/preprocessing.py` | Resize, grayscale, CLAHE, Gaussian blur |
| `src/edge_detection.py` | Canny, morphology phục vụ nhánh biên |
| `src/segmentation.py` | Darkness map, adaptive threshold, mask phân đoạn |
| `src/contour_detection.py` | Tìm contour, chuyển contour thành bounding box, lọc hình học |
| `src/detector.py` | Kết hợp MSER, texture proposal, candidate merging, scoring |
| `src/classification.py` | Trích HOG/LBP/HSV, train/load SVM, predict candidate |
| `src/data_sampling.py` | Tạo positive/negative patches, hard-negative mining |
| `src/evaluation.py` | Tính IoU, TP/FP/FN, Precision, Recall, F1 |
| `src/road_filter.py` | Road ROI, wet/shadow suppression |
| `src/runtime_profiles.py` | Profile precision/balanced/recall/external_recall |
| `src/visualization.py` | Vẽ ground truth, prediction, intermediate output |
| `ui_app.py` | Streamlit UI phục vụ demo và test ảnh ngoài |
| `src/ui_runtime.py` | Backend chạy prediction cho UI |
| `scripts/prepare_dataset.py` | Chuẩn bị dataset từ file zip/Kaggle |
| `scripts/create_dataset_split.py` | Tạo train/validation/test split |
| `scripts/generate_report_figures.py` | Tạo ảnh trung gian cho báo cáo |
| `scripts/generate_failure_gallery.py` | Tạo bộ ảnh good/partial/FP/FN |
| `scripts/summarize_ablation.py` | Tổng hợp bảng ablation |

Khi vấn đáp, nếu bị hỏi luồng chạy ở đâu, trả lời: `main.py` nhận lệnh, cấu hình được đọc từ `config.yaml` và `runtime_profiles.py`, xử lý từng ảnh qua `src/pipeline.py`, các module con thực hiện từng bước, kết quả được đánh giá bởi `src/evaluation.py` hoặc hiển thị qua `ui_app.py`.

---

## 9. Cách giải thích ảnh trung gian

Khi trình bày ảnh trung gian, không chỉ nói "đây là ảnh Canny". Nên nói theo mẫu:

1. Ảnh này là đầu ra của bước nào.
2. Bước này đang cố làm gì.
3. Ảnh cho thấy điều gì đã được.
4. Ảnh cũng lộ ra giới hạn gì.
5. Bước sau dùng thông tin này như thế nào.

Ví dụ với Canny:

- Đây là ảnh biên sau CLAHE/blur.
- Mục tiêu là làm nổi mép ổ gà và vết nứt.
- Ảnh cho thấy vùng ổ gà có biên, nhưng mặt đường cũng có rất nhiều biên giả.
- Vì vậy không thể dùng Canny trực tiếp làm kết quả cuối.
- Các contour từ Canny chỉ được dùng làm candidate, sau đó cần SVM và filter.

Ví dụ với threshold mask:

- Đây là mask vùng tối/có tương phản cục bộ.
- Mục tiêu là bắt vùng ổ gà tối hơn nền.
- Ảnh cho thấy nhiều vùng nghi ngờ được tách ra.
- Nhưng vũng nước/bóng/vết vá cũng bị bắt nhầm.
- Vì vậy cần wet/shadow suppression và classifier.

Ví dụ với final prediction:

- Đây là box sau khi đã qua candidate generation, SVM, NMS và filter.
- Nếu box trùng ground truth đủ IoU thì tính TP.
- Nếu box gần ổ gà nhưng lệch nhiều thì vẫn là lỗi localization.
- Nếu box nằm trên vùng nước/bóng/vết vá thì là false positive.

---

## 10. Kịch bản demo 15 phút

### 10.1. Mở đầu

Nói ngắn: "Nhóm em chọn bài toán phát hiện ổ gà từ ảnh đường phố bằng classical CV. Mục tiêu không phải cạnh tranh với YOLO, mà là xây pipeline giải thích được, có ảnh trung gian, có sweep tham số và có đánh giá định lượng."

### 10.2. Demo nên đi theo thứ tự

1. Chạy hoặc mở ảnh có ground truth tốt, ví dụ `potholes249`.
2. Bật overlay GT/pred để giải thích TP/FP/FN.
3. Mở ảnh trung gian Canny và threshold mask.
4. Mở một ảnh partial/failure để nói giới hạn.
5. Chỉ sau cùng mới upload ảnh ngoài dataset.

Không nên mở đầu bằng ảnh ngoài dataset vì ảnh ngoài lệch phân phối, không có ground truth và dễ làm demo xấu.

### 10.3. Nếu ảnh ngoài detect kém

Không nên chống chế. Nói thẳng:

"Ảnh ngoài dataset có domain shift: góc chụp, độ phân giải, loại mặt đường và ánh sáng khác tập train. Vì pipeline classical CV dựa nhiều vào biên, texture và màu, nó nhạy với domain shift. UI có profile `external_recall` để tăng số proposal, nhưng profile này chỉ dùng demo robustness, không dùng làm metric final."

---

## 11. Câu hỏi phản biện thường gặp

### Hỏi: Vì sao không dùng deep learning để kết quả cao hơn?

Trả lời: Vì mục tiêu môn học là thiết kế pipeline xử lý ảnh/thị giác máy tính có thể giải thích, có ảnh trung gian và khảo sát tham số. Deep learning như YOLO chắc chắn phù hợp hơn cho sản phẩm thực tế, nhưng nếu dùng làm giải pháp chính thì phần kiến thức Ch.2-Ch.5 bị che bởi mô hình hộp đen. Đồ án này cố ý giới hạn trong classical CV để học và chứng minh từng bước.

### Hỏi: Metric thấp vậy có đạt yêu cầu không?

Trả lời: Có, nếu xét theo tiêu chí môn học. Yêu cầu không bắt buộc metric cao tuyệt đối, mà yêu cầu có vấn đề thực tế, dữ liệu thật, pipeline chạy lại được, ít nhất 3 kỹ thuật, ảnh trung gian, sweep, metric và thảo luận. Metric thấp được báo cáo trung thực và được phân tích qua ablation/failure case. Tuy nhiên nếu chuyển sang sản phẩm thực tế, cần dùng mô hình detection hiện đại hoặc thêm dữ liệu/annotation tốt hơn.

### Hỏi: Vì sao nhìn ảnh có vẻ detect đúng nhưng TP ít?

Trả lời: Vì TP phụ thuộc IoU. Box phải chồng đủ với ground truth. Nếu box nằm gần ổ gà nhưng quá nhỏ, quá lệch hoặc bao cả vùng nước/bóng thì IoU thấp và bị tính sai. Đây là lỗi localization, không chỉ là lỗi phân loại.

### Hỏi: Bước nào đóng góp nhiều nhất?

Trả lời: SVM + hybrid proposal + final filter đóng góp rõ nhất. Baseline Canny/Contour gần như không đủ. Thêm SVM giúp lọc false positive, thêm MSER/texture giúp tăng cơ hội sinh candidate, final score/geometry/wet-shadow filter giúp làm output sạch hơn.

### Hỏi: Bước nào là nút nghẽn lớn nhất?

Trả lời: Candidate generation và localization. Nếu không sinh được box gần ổ gà, classifier không thể sửa. Nếu sinh box gần nhưng hình học lệch, IoU vẫn thấp. Đây là lý do recall thấp.

### Hỏi: Tại sao dùng HOG/LBP/HSV?

Trả lời: HOG mô tả biên và hướng gradient, LBP mô tả texture cục bộ, HSV mô tả màu/độ sáng. Ổ gà khác nền đường ở cả biên, texture và màu, nên kết hợp ba nhóm đặc trưng ổn định hơn dùng một đặc trưng riêng lẻ.

### Hỏi: Tại sao có hard-negative mining?

Trả lời: Vì negative ngẫu nhiên thường quá dễ, model học không đủ phân biệt các vùng giống ổ gà. Hard-negative mining lấy những vùng bị nhầm như bóng, vũng nước, vết vá để train lại, giúp model giảm false positive.

### Hỏi: Road ROI và wet/shadow suppression có cải thiện chắc không?

Trả lời: Không chắc tuyệt đối. Về lý thuyết chúng giảm false positive ngoài mặt đường và vùng ướt/bóng. Nhưng nếu ROI hoặc suppression sai, chúng có thể loại nhầm ổ gà thật. Vì vậy đồ án đưa vào ablation và giải thích trade-off thay vì khẳng định luôn tốt.

### Hỏi: Nếu muốn cải thiện tiếp mà vẫn classical CV thì làm gì?

Trả lời: Có thể cải thiện bằng cách train thêm dữ liệu đa dạng nhưng phải giữ split sạch, thêm đặc trưng shape/texture tốt hơn, cải thiện road segmentation, dùng proposal theo phối cảnh mặt đường, tune threshold theo validation, hoặc dùng ensemble SVM/KNN/RandomForest. Tuy nhiên cải thiện sẽ có trần vì classical CV không học được ngữ nghĩa mạnh như deep learning.

### Hỏi: Nếu muốn hệ thống thực tế thì làm gì?

Trả lời: Dùng detector hiện đại như YOLO/Faster R-CNN/DETR, train trên dataset lớn và đa dạng, kết hợp calibration camera hoặc video tracking. Pipeline classical CV trong đồ án có thể làm baseline giải thích hoặc preprocessing/analysis, nhưng không nên là giải pháp sản phẩm cuối.

---

## 12. Điểm cần tránh khi thuyết trình

- Không nói "độ chính xác cao" vì metric final không cao.
- Không lấy ảnh ngoài dataset làm bằng chứng chính.
- Không nói road ROI/wet-shadow suppression luôn cải thiện; phải nói có trade-off.
- Không nói SVM tự phát hiện ổ gà; SVM chỉ phân loại candidate.
- Không giấu false negative/false positive.
- Không so sánh trực tiếp metric với bài classification trái cây hoặc bài không dùng IoU; đó là bài toán khác.

---

## 13. Tình trạng source code sau rà soát

Các kiểm tra gần nhất đã chạy:

```powershell
python -m compileall src scripts main.py ui_app.py
python main.py --help
python scripts/prepare_dataset.py --help
```

Kết quả: source code compile được, CLI chính chạy help được, script chuẩn bị dataset chạy help được, notebook parse JSON hợp lệ, backend UI chạy smoke test được trên ảnh test và trả về box. Các thư mục cache Python đã được dọn. Không phát hiện dấu xung đột merge hoặc ghi chú sửa lỗi khẩn cấp trong source chính.

Một lỗi đã sửa: `main.py` trước đó thiếu lựa chọn `external_recall` trong CLI `--profile`, dù UI/runtime profile đã có. Hiện `external_recall` đã được thêm vào choices để CLI và UI thống nhất.

---

## 14. Cách trả lời tổng kết cuối buổi

Nếu giảng viên hỏi "em rút ra gì từ đồ án?", câu trả lời nên là:

"Điều quan trọng nhất nhóm em rút ra là phát hiện ổ gà bằng ảnh 2D không chỉ là tìm vùng tối hay cạnh mạnh. Khi chuyển sang object detection, box phải đúng vị trí theo IoU, nên candidate generation và localization trở thành nút nghẽn lớn. Các kỹ thuật classical CV giúp pipeline giải thích được và có cải thiện qua từng bước, nhưng trên dataset thật có nhiều nhiễu thì chúng bị giới hạn bởi domain shift, bóng/vũng nước/vết vá và hình dạng ổ gà không ổn định. Vì vậy kết quả final chưa cao, nhưng đồ án đã kiểm chứng được giả thuyết, chỉ ra bước nào hiệu quả, bước nào thất bại và vì sao nếu làm hệ thống thực tế cần chuyển sang detector học sâu hoặc bổ sung dữ liệu/feature mạnh hơn."
