# Data folder

Dataset ảnh thật không được commit lên Git vì dung lượng lớn.

Cách tạo lại dữ liệu:

```powershell
python scripts/prepare_dataset.py --source C:\Users\LENOVO\Downloads\archive.zip --clean
python scripts/create_dataset_split.py --clean
```

Dataset chính: Kaggle Pothole Detection của `andrewmvd`.

Thư mục cần có sau khi chuẩn bị dữ liệu:

```text
data/raw/images/
data/raw/annotations/
data/raw/annotations_json/
data/sample/images/
data/sample/annotations/
data/splits/train/
data/splits/val/
data/splits/test/
```
