# SPEC ĐỒ ÁN: Phát hiện ổ gà trên mặt đường bằng pipeline Xử lý ảnh & Thị giác máy tính

> File này dùng để đưa cho Codex/AI coding assistant triển khai code. Mỗi mục đều có yêu cầu cụ thể, input/output rõ ràng để Codex sinh code đúng hướng.

---

## 0. Bối cảnh & ràng buộc của đồ án (KHÔNG được vi phạm)

- Đồ án nhóm, môn Xử lý ảnh & Thị giác máy tính, KHÔNG dùng deep learning làm giải pháp duy nhất.
- Phải dùng **ít nhất 3 kỹ thuật CV**, trong đó **ít nhất 2 kỹ thuật** thuộc nhóm phát hiện đặc trưng / đối sánh ảnh / phân đoạn / nhận dạng-phân loại (không được chỉ tính kỹ thuật tiền xử lý Chương 2).
- Phải có **ảnh trung gian** sau mỗi bước xử lý chính.
- Phải có **khảo sát tham số**: mỗi kỹ thuật chính tối thiểu 3 giá trị tham số khác nhau, có ảnh minh họa kèm theo.
- **Yêu cầu riêng của giảng viên (bổ sung):** với mỗi tham số được khảo sát, phải trình bày rõ **ảnh thay đổi như thế nào** và **kết quả/metric thay đổi như thế nào**, có **bằng chứng cụ thể** (ảnh chụp màn hình/ảnh xuất ra + bảng số liệu thực thi thật, không phải mô tả lý thuyết) — xem chi tiết ở Mục 7.
- Phải có **đánh giá định lượng** (Precision, Recall, F1, IoU...).
- Nếu dùng model pretrained (YOLO/CNN...) thì chỉ được đóng vai trò **một module trong pipeline rộng hơn**, không được là input → model → output.
- Phải dùng **dữ liệu thực tế** (dataset thật hoặc ảnh tự chụp), có nêu rõ nguồn gốc.
- Sản phẩm cuối: source code chạy lại được + README + báo cáo + demo.

---

## 1. Tên đề tài

**Phát hiện ổ gà trên mặt đường từ ảnh đường phố bằng pipeline xử lý ảnh và thị giác máy tính**

Phạm vi: 1 lớp đối tượng chính là `pothole`. Phần mở rộng (nếu còn thời gian): thêm lớp `crack` (vết nứt).

---

## 2. Pipeline kỹ thuật cần implement

> **Lưu ý quan trọng:** Pipeline có 2 NHÁNH phát hiện ứng viên độc lập (Nhánh A: dựa trên biên/contour, Nhánh B: dựa trên threshold/độ tối — KHÔNG phụ thuộc vào output của Canny). Tách 2 nhánh là chủ đích, để đảm bảo có ≥2 kỹ thuật phân biệt rõ ràng thuộc Ch.3–5, không bị xem là một pipeline biên/contour tích hợp.

```
Ảnh đầu vào (RGB)
  → Resize chuẩn hóa kích thước
  → CLAHE (tăng tương phản)
  → Gaussian/Median Blur (giảm nhiễu)
  │
  ├── NHÁNH A — Edge-based (Ch.3):
  │     → Canny Edge Detection
  │     → Morphology (closing) để nối biên đứt
  │     → Contour Detection trên edge map
  │
  ├── NHÁNH B — Threshold-based segmentation (Ch.4, ĐỘC LẬP với Canny):
  │     → Tính "darkness map" (hoặc kênh V/S trong HSV)
  │     → Otsu / Adaptive Threshold trực tiếp trên ảnh đã tiền xử lý (KHÔNG qua Canny)
  │     → Morphology (open/close) làm sạch mask nhị phân
  │     → Contour Detection trên mask này
  │
  → Hợp nhất ứng viên từ 2 nhánh (union theo IoU giữa 2 box, hoặc giữ riêng để so sánh nhánh nào tốt hơn)
  → Lọc contour theo diện tích / aspect ratio / độ đặc (solidity)
  → Trích đặc trưng (HOG/LBP/color histogram) cho mỗi ứng viên
  → Phân loại bằng SVM/KNN đã train (pothole / not-pothole)
  → Vẽ bounding box dự đoán (chỉ giữ ứng viên được classifier gán nhãn pothole)
  → So khớp với ground-truth bounding box → tính IoU/Precision/Recall/F1
```

### Bảng map kỹ thuật → chương → vai trò

| Kỹ thuật | Thuộc nhóm | Vai trò | Độc lập? |
|---|---|---|---|
| CLAHE, Gaussian/Median Blur | Tiền xử lý (Ch.2) | Tăng tương phản, giảm nhiễu | KHÔNG tính là 1 trong 3 kỹ thuật chính |
| Canny Edge Detection + Contour (Nhánh A) | Phát hiện đặc trưng (Ch.3) | Tìm ứng viên qua biên | Kỹ thuật #1 |
| Otsu/Adaptive Threshold segmentation (Nhánh B) | Phân đoạn (Ch.4) | Tìm ứng viên qua vùng tối/texture, **không dùng output Canny** | Kỹ thuật #2 — tách bạch khỏi Nhánh A |
| SVM/KNN trên đặc trưng HOG/LBP/color (có train thật, có negative samples) | Nhận dạng/phân loại (Ch.5) | Phân loại ứng viên là ổ gà hay không | Kỹ thuật #3 |

→ Như vậy có 3 kỹ thuật chính tách bạch rõ ràng (Ch.3, Ch.4, Ch.5), đáp ứng chắc chắn ràng buộc "≥2 kỹ thuật thuộc Ch.3-5" mà không sợ bị tính chung 1 pipeline.

---

## 3. Giả thuyết & tiêu chí thành công

**Giả thuyết:** Áp dụng CLAHE + lọc nhiễu trước Canny giúp phát hiện vùng ổ gà ổn định hơn (Recall, IoU cao hơn) so với Canny áp dụng trực tiếp trên ảnh gốc, vì ảnh đường phố có thay đổi ánh sáng, bóng cây, nhiễu nền.

**Tiêu chí thành công:** Pipeline có tiền xử lý (CLAHE + Blur) đạt Recall trung bình và mean IoU cao hơn pipeline baseline (không tiền xử lý) trên cùng tập test.

---

## 4. Dữ liệu

- Nguồn chính: dataset ảnh ổ gà có gán nhãn bounding box (ví dụ Roboflow Pothole Dataset hoặc tương đương). Format annotation cần chuẩn hóa về JSON, mỗi ảnh có list box `[x_min, y_min, x_max, y_max]`.
- Tập mẫu (`data/sample/`): 20–30 ảnh để chạy thử nhanh, kèm annotation tương ứng.
- Ghi rõ trong README nguồn dataset và cách tải full dataset (script hoặc link), không commit toàn bộ dataset nặng vào repo.

### Format annotation chuẩn hóa (Codex cần parse theo format này)

```json
{
  "image_id": "sample_001.jpg",
  "width": 640,
  "height": 480,
  "boxes": [
    {"x_min": 120, "y_min": 80, "x_max": 210, "y_max": 160, "label": "pothole"}
  ]
}
```

---

## 5. Cấu trúc repo cần tạo

```
pothole-detection-cv/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── data/
│   ├── raw/{images,annotations}/
│   ├── sample/{images,annotations}/
│   └── processed/
├── outputs/
│   ├── intermediate/
│   ├── predictions/
│   ├── parameter_sweep/
│   └── metrics/
├── models/
│   └── pothole_classifier.pkl
├── notebooks/
│   └── experiment_lab_report.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── edge_detection.py
│   ├── segmentation.py
│   ├── contour_detection.py
│   ├── data_sampling.py
│   ├── classification.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── utils.py
└── report/
    ├── report.md
    └── figures/
```

---

## 6. Spec từng module (để Codex sinh code)

### `src/preprocessing.py`
- `resize_image(image, target_size: tuple) -> np.ndarray`
- `apply_clahe(image, clip_limit=2.0, tile_grid_size=(8,8)) -> np.ndarray`
- `denoise(image, method: Literal["gaussian","median"], kernel_size=5) -> np.ndarray`
- Mỗi hàm phải có khả năng được gọi rời để tạo ảnh trung gian lưu ra `outputs/intermediate/`.

### `src/edge_detection.py`
- `apply_canny(gray_image, threshold1: int, threshold2: int) -> np.ndarray`
- `apply_sobel(gray_image) -> np.ndarray` (dùng để so sánh, không bắt buộc)

### `src/segmentation.py` (NHÁNH B — phải độc lập với Canny, không nhận edge map làm input)
- `compute_darkness_map(image) -> np.ndarray` — ví dụ lấy kênh V nghịch đảo trong HSV, hoặc grayscale nghịch đảo sau CLAHE.
- `otsu_threshold(gray_or_map) -> np.ndarray` — nhị phân hóa tự động bằng Otsu.
- `adaptive_threshold(gray_image, block_size=11, c=2) -> np.ndarray` — phương án khảo sát tham số thay thế Otsu.
- `apply_morphology(binary_mask, operation: Literal["open","close"], kernel_size=5) -> np.ndarray`
- **Ràng buộc bắt buộc:** input của các hàm trên là ảnh đã tiền xử lý (CLAHE/Blur), KHÔNG được nhận `canny_edges` làm input — để đảm bảo đây là kỹ thuật phân đoạn độc lập, không phải bước "dọn dẹp" cho Nhánh A.

### `src/contour_detection.py`
- `find_contours(binary_mask) -> list[np.ndarray]` — dùng chung cho cả Nhánh A và Nhánh B, truyền mask khác nhau.
- `filter_contours(contours, min_area, max_area, min_solidity) -> list[np.ndarray]`
- `contours_to_boxes(contours) -> list[tuple[int,int,int,int]]` trả về `(x_min, y_min, x_max, y_max)`
- `merge_candidate_boxes(boxes_a, boxes_b, iou_threshold=0.3) -> list[tuple]` — hợp nhất ứng viên từ Nhánh A và Nhánh B (loại box trùng lặp theo IoU), giữ cờ `source` ("edge"/"threshold"/"both") để phân tích sau.

### `src/data_sampling.py` (MODULE MỚI — sinh dữ liệu train cho classifier)
- `extract_positive_patches(image, gt_boxes) -> list[np.ndarray]` — crop patch từ ground-truth box (ảnh ổ gà thật).
- `extract_negative_patches(image, gt_boxes, candidate_boxes, n_random=5) -> list[np.ndarray]`:
  - Lấy các `candidate_boxes` (từ contour Nhánh A/B) KHÔNG trùng (IoU < 0.1) với bất kỳ `gt_boxes` nào → **hard negative** (những vùng pipeline nhầm là ổ gà nhưng thực ra không phải — bóng cây, vết dầu, nắp cống...).
  - Sinh thêm `n_random` patch ngẫu nhiên trên vùng mặt đường không trùng `gt_boxes` → **random negative**.
- `build_training_dataset(image_dir, annotation_dir) -> tuple[list[np.ndarray], list[int]]` — chạy qua toàn bộ ảnh train, trả về `(patches, labels)` với `label=1` là pothole, `label=0` là negative (gộp cả hard negative + random negative).
- **Lưu ý:** đây là module quan trọng nhất để bước classification ở dưới không bị xem là "rule-based filter trá hình" — phải có cả positive và negative patch thật để train.

### `src/classification.py`
- `extract_features(patch: np.ndarray) -> np.ndarray` — ghép HOG + LBP histogram + color histogram (BGR hoặc HSV) thành 1 vector đặc trưng cố định chiều dài (resize patch về kích thước chuẩn, ví dụ 64×64, trước khi trích đặc trưng).
- `train_classifier(features: np.ndarray, labels: np.ndarray, model_type: Literal["svm","knn"]="svm") -> sklearn estimator` — dùng `sklearn.svm.SVC` hoặc `sklearn.neighbors.KNeighborsClassifier`, có `train/val split`, lưu model ra `models/pothole_classifier.pkl` bằng `joblib`.
- `predict(model, patch_or_features) -> int` — trả `1` (pothole) / `0` (not pothole).
- `evaluate_classifier(model, X_val, y_val) -> dict` — accuracy, precision, recall, F1 riêng cho bước classifier (khác với metric IoU của toàn pipeline) — dùng cho phần "ablation: pipeline có classifier vs không có classifier (chỉ lọc hình học)".

### `src/parameter_sweep.py` (MODULE MỚI — bắt buộc, phục vụ yêu cầu riêng của giảng viên về minh chứng tham số)
- `run_single_image_sweep(stage_fn, param_name: str, param_values: list, sample_image: np.ndarray, **fixed_kwargs) -> dict[Any, np.ndarray]` — chạy `stage_fn` (ví dụ `apply_canny`, `adaptive_threshold`, `apply_clahe`...) trên CÙNG 1 ảnh mẫu với từng giá trị tham số, các tham số khác giữ cố định ở `fixed_kwargs`. Trả về dict `{giá trị: ảnh kết quả}` để ghép thành ảnh so sánh.
- `run_dataset_sweep(pipeline_fn, param_name: str, param_values: list, test_images: list, ground_truths: dict, **fixed_kwargs) -> pd.DataFrame` — chạy toàn bộ pipeline trên cả test set với từng giá trị tham số, trả bảng `Precision/Recall/F1/mean_IoU` theo từng giá trị.
- `generate_sweep_report(param_name: str, image_results: dict, metric_table: pd.DataFrame, output_dir: str) -> None` — tự động: (1) gọi `make_comparison_grid()` từ `visualization.py` để ghép ảnh so sánh các giá trị tham số, lưu PNG; (2) lưu `metric_table` ra CSV; (3) sinh file `notes_template.md` có sẵn khung để nhóm điền nhận xét định tính/định lượng.
- **Output chuẩn cho MỖI tham số khảo sát:** `outputs/parameter_sweep/<param_name>/comparison_grid.png` + `outputs/parameter_sweep/<param_name>/metrics.csv` + `outputs/parameter_sweep/<param_name>/notes.md`.

### `src/evaluation.py`
- `compute_iou(box_a, box_b) -> float`
- `match_predictions(pred_boxes, gt_boxes, iou_threshold=0.5) -> dict` (TP, FP, FN)
- `compute_precision_recall_f1(tp, fp, fn) -> dict`
- `evaluate_dataset(predictions: dict, ground_truths: dict, iou_threshold=0.5) -> pd.DataFrame` — trả bảng metric theo từng ảnh + dòng trung bình.

### `src/visualization.py`
- `draw_boxes(image, boxes, color, label=None) -> np.ndarray`
- `save_pipeline_steps(steps: dict[str, np.ndarray], output_dir)` — lưu toàn bộ ảnh trung gian theo tên bước.
- `make_comparison_grid(images: list, titles: list) -> np.ndarray` — dùng cho khảo sát tham số.

### `main.py`
- CLI nhận `--image` hoặc `--dataset_dir`, đọc `config.yaml` cho tham số pipeline, chạy toàn bộ pipeline, lưu output + in metric ra console.

---

## 7. Khảo sát tham số toàn diện — yêu cầu riêng của giảng viên (BẮT BUỘC)

> Đây là yêu cầu giảng viên nhấn mạnh riêng: không chỉ làm mỗi kỹ thuật một lần với tham số mặc định, mà phải cho thấy **khi đổi tham số → ảnh thay đổi ra sao → kết quả (metric) thay đổi ra sao**, có bằng chứng thực thi thật (ảnh + bảng số liệu), không phải mô tả lý thuyết suông.

### 7.1. Protocol chuẩn (áp dụng cho MỌI tham số được khảo sát)

1. Chọn cố định 1–2 "ảnh mẫu khảo sát" (representative test image) — nên chọn ảnh có cả ổ gà và yếu tố gây nhiễu (bóng, vết bẩn) để thấy rõ sự khác biệt.
2. Khi khảo sát 1 tham số: **giữ nguyên mọi tham số khác ở giá trị mặc định**, chỉ thay đổi tham số đang xét, tối thiểu 3 giá trị.
3. Với mỗi giá trị tham số, phải có đủ 3 loại bằng chứng:
   - **Ảnh:** ảnh kết quả (trung gian hoặc cuối) trên ảnh mẫu, ghép thành 1 hàng ảnh so sánh side-by-side.
   - **Số liệu:** chạy trên toàn bộ test set, tính Precision/Recall/F1/mean IoU cho từng giá trị, trình bày bảng.
   - **Nhận xét:** 2–4 câu mô tả ảnh thay đổi gì (ví dụ "biên dày hơn", "mất chi tiết nhỏ") và số liệu thay đổi gì (ví dụ "recall tăng từ 0.52 → 0.61 nhưng precision giảm").
4. Dùng module `parameter_sweep.py` (mục 6) để tự động hóa bước 2–3, tránh làm tay từng tham số.

### 7.2. Bảng đầy đủ các tham số cần khảo sát

| # | Tham số | Module | Giá trị khảo sát (≥3) | Mức độ | Người phụ trách |
|---|---|---|---|---|---|
| 1 | Canny threshold (low, high) | `edge_detection.py` (Nhánh A) | (50,150), (100,200), (150,250) | **Bắt buộc** — kỹ thuật chính #1 | Thành viên 1 |
| 2 | Block size Adaptive Threshold / Otsu | `segmentation.py` (Nhánh B) | 7, 11, 15 | **Bắt buộc** — kỹ thuật chính #2 | Thành viên 2 |
| 3 | Tham số classifier: k (KNN) hoặc C (SVM) | `classification.py` | KNN: k=3,5,7 / SVM: C=0.1,1,10 | **Bắt buộc** — kỹ thuật chính #3 | Thành viên 3 |
| 4 | CLAHE clip_limit | `preprocessing.py` | 1.0, 2.0, 4.0 | Khuyến khích | Thành viên 1 |
| 5 | Kernel Gaussian/Median Blur | `preprocessing.py` | 3, 5, 7 | Khuyến khích | Thành viên 1 |
| 6 | Kernel morphology (cả 2 nhánh) | Nhánh A & B | 3×3, 5×5, 7×7 | Khuyến khích | Thành viên 1 (Nhánh A), Thành viên 2 (Nhánh B) |
| 7 | Ngưỡng diện tích contour (min_area) | `contour_detection.py` | 100, 300, 500 px | Khuyến khích | Thành viên 2 |
| 8 | Ngưỡng solidity contour | `contour_detection.py` | 0.5, 0.7, 0.9 | Khuyến khích (bonus) | Thành viên 2 |
| 9 | Số negative sample/ảnh khi sinh data train | `data_sampling.py` | 3, 5, 10 | Khuyến khích (bonus) | Thành viên 3 |
| 10 | Ngưỡng IoU khi match prediction–ground truth | `evaluation.py` | 0.3, 0.5, 0.7 | Khuyến khích (bonus) | Thành viên 4 |

3 tham số đầu (đánh dấu **Bắt buộc**) tương ứng đúng 3 kỹ thuật chính của đồ án (Ch.3, Ch.4, Ch.5) — phải hoàn thành đầy đủ cả 3 loại bằng chứng (ảnh/số liệu/nhận xét). Các tham số còn lại làm thêm tùy thời gian, ưu tiên theo thứ tự trong bảng.

### 7.3. Định dạng trình bày trong báo cáo (report.md)

Mỗi tham số (mục 7.2) tương ứng 1 mục con trong chương "Thí nghiệm & kết quả" của báo cáo, theo khung:

```
### Khảo sát [tên tham số]
- Mục tiêu khảo sát: ...
- Ảnh so sánh: [chèn comparison_grid.png]
- Bảng kết quả:
  | Giá trị | Precision | Recall | F1 | mean IoU |
  |---|---|---|---|---|
  | ... | ... | ... | ... | ... |
- Nhận xét: ...
- Giá trị được chọn làm mặc định cho pipeline cuối: ... (vì sao)
```

---

## 8. Thí nghiệm so sánh pipeline (biến thể, khác với khảo sát tham số đơn ở Mục 7)

### Thí nghiệm 1 — So sánh baseline vs có tiền xử lý
| Phiên bản | Pipeline |
|---|---|
| Baseline | Grayscale → Canny → Contour |
| Method 1 | Blur → Canny → Contour |
| Method 2 | CLAHE → Blur → Canny → Morphology → Contour |

Output: bảng CSV so sánh Precision/Recall/F1/IoU giữa 3 phiên bản trên cùng test set.

### Thí nghiệm 2 — Khảo sát ngưỡng Canny (≥3 giá trị)
`(50,150)`, `(100,200)`, `(150,250)` — lưu ảnh Canny + bounding box cho mỗi cấu hình, lưu bảng metric theo từng cấu hình.

### Thí nghiệm 3 — Khảo sát kernel morphology (≥3 giá trị)
`3×3`, `5×5`, `7×7` — lưu ảnh mask sau morphology + nhận xét tự động (số lượng contour giữ lại, nhiễu còn lại).

### Thí nghiệm 4 — So sánh có/không classifier thật (BẮT BUỘC, không còn là tùy chọn)
| Phiên bản | Bước sau khi có ứng viên contour |
|---|---|
| A — Chỉ lọc hình học | Lọc theo diện tích/aspect ratio/solidity, không có classifier |
| B — Có classifier (SVM) | Thêm bước trích đặc trưng + SVM phân loại pothole/not-pothole |
| C — Có classifier (KNN) | Thêm bước trích đặc trưng + KNN phân loại pothole/not-pothole |

Output: bảng so sánh Precision/Recall/F1/IoU giữa 3 phiên bản — đây chính là minh chứng cho việc bước classifier (Ch.5) thực sự cải thiện kết quả, không phải bước trang trí.

### Thí nghiệm 5 (tùy chọn nếu còn thời gian) — So sánh Nhánh A vs Nhánh B vs Hợp nhất
So sánh recall/precision khi chỉ dùng ứng viên từ Nhánh A (edge), chỉ Nhánh B (threshold), và khi hợp nhất cả 2 — chứng minh 2 nhánh bổ trợ cho nhau.

Mỗi thí nghiệm cần có script riêng trong `notebooks/experiment_lab_report.ipynb` hoặc file `scripts/run_experiment_X.py`, output ra `outputs/parameter_sweep/` và `outputs/metrics/`.

---

## 9. Checklist công việc theo ngày

- [ ] **Ngày 1:** Setup repo, tải/parse dataset, chuẩn hóa annotation, tạo `data/sample/`, viết `requirements.txt`, chạy được `main.py --image ...` đọc ảnh + annotation.
- [ ] **Ngày 2:** Implement `preprocessing.py`, `edge_detection.py` (Nhánh A), `segmentation.py` (Nhánh B — Otsu/adaptive threshold ĐỘC LẬP với Canny), `contour_detection.py` (gồm `merge_candidate_boxes`), `visualization.py`. Xuất đủ ảnh trung gian cho cả 2 nhánh trên 1 ảnh test.
- [ ] **Ngày 3:** Implement `data_sampling.py` (sinh positive/negative patches từ toàn bộ tập train), `classification.py` (trích đặc trưng HOG/LBP/color, train SVM/KNN, lưu model), `evaluation.py`. Chạy toàn bộ pipeline trên test set, xuất `outputs/metrics/results.csv` (per-image + trung bình).
- [ ] **Ngày 4:** Implement `parameter_sweep.py` và chạy đủ 3 tham số BẮT BUỘC ở Mục 7.2 (Canny threshold, block size threshold Nhánh B, tham số classifier) — mỗi tham số phải có ảnh + bảng + nhận xét. Code thêm các thí nghiệm so sánh pipeline ở Mục 8.
- [ ] **Ngày 5:** Viết `notebooks/experiment_lab_report.ipynb` tổng hợp toàn bộ kết quả + ảnh; viết `report/report.md` (gồm chương khảo sát tham số theo khung Mục 7.3); viết `README.md`.
- [ ] **Ngày 6:** Viết demo script, kiểm tra chạy lại từ đầu trên máy sạch, dọn code, đóng gói nộp.

---

## 10. Deliverables cuối cùng

- [ ] Source code đầy đủ trong repo theo cấu trúc mục 5.
- [ ] `README.md`: hướng dẫn cài đặt (`pip install -r requirements.txt`), cấu trúc thư mục, cách chạy pipeline, cách chạy từng thí nghiệm/khảo sát tham số.
- [ ] `data/sample/`: tập ảnh mẫu nhỏ để chạy thử ngay.
- [ ] `notebooks/experiment_lab_report.ipynb`: ảnh trung gian, khảo sát tham số, bảng metric.
- [ ] `outputs/parameter_sweep/<param_name>/`: đủ 3 tham số bắt buộc, mỗi tham số có `comparison_grid.png` + `metrics.csv` + `notes.md` đã điền nhận xét.
- [ ] `report/report.md`: đặt vấn đề, công trình liên quan, phương pháp (kèm sơ đồ pipeline), **chương khảo sát tham số riêng** (theo khung Mục 7.3), thí nghiệm so sánh pipeline & kết quả, thảo luận lỗi (bóng cây, vạch đường, mặt đường tối...), kết luận.
- [ ] Demo chạy được: ảnh đầu vào → ảnh có bounding box + chỉ số đánh giá.
