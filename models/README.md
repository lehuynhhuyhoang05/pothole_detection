# Models folder

File model `.pkl` không commit lên Git vì có thể lớn và được sinh lại từ dữ liệu.

Train lại model:

```powershell
python main.py --mode train --image_dir data/splits/train/images --annotation_dir data/splits/train/annotations --output_dir outputs/metrics/split_train_texture
```

Model final mặc định:

```text
models/pothole_classifier.pkl
```
