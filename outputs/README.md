# Outputs folder

Các output prediction/metrics/intermediate không commit lên Git vì dung lượng lớn.

Tạo lại output chính:

```powershell
python scripts/setup_main_prediction.py
python scripts/generate_report_figures.py
python scripts/generate_failure_gallery.py
python scripts/summarize_ablation.py
```

Evaluate final:

```powershell
python main.py --mode evaluate --profile recall --image_dir data/splits/test/images --annotation_dir data/splits/test/annotations --output_dir outputs/metrics/split_test_wet_shadow_filter --prediction_dir outputs/predictions/split_test_wet_shadow_filter --iou_thresholds 0.5 0.3
```
