# TV2 - Data and preprocessing task

Bạn phụ trách dữ liệu và tiền xử lý.

File nên đọc/sửa:

```text
scripts/prepare_dataset.py
scripts/convert_annotations.py
scripts/create_dataset_split.py
src/preprocessing.py
data/README.md
```

Nội dung cần nắm để trình bày:

- Dataset Kaggle có 665 ảnh và 1740 bounding box.
- XML được convert sang JSON chuẩn hóa.
- Split chính thức: train 465, val 100, test 100.
- Resize giúp thống nhất hệ tọa độ.
- CLAHE tăng tương phản cục bộ.
- Gaussian blur giảm nhiễu trước Canny/threshold.

Branch:

```powershell
git checkout -b tv2-data-preprocessing
```

Commit:

```powershell
git add scripts/prepare_dataset.py scripts/convert_annotations.py scripts/create_dataset_split.py src/preprocessing.py data/README.md
git commit -m "Document dataset preparation and preprocessing"
git push -u origin tv2-data-preprocessing
```
