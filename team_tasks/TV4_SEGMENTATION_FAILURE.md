# TV4 - Segmentation, ROI, wet-shadow and failure analysis task

Bạn phụ trách phân đoạn và phân tích lỗi.

File nên đọc/sửa:

```text
src/segmentation.py
src/road_filter.py
scripts/generate_failure_gallery.py
report/DEMO_FLOW_15_MIN.md
report/figures/failure_gallery/failure_gallery_notes.md
```

Nội dung cần nắm để trình bày:

- Darkness map đảo kênh Value để làm nổi vùng tối.
- Adaptive threshold phân đoạn theo ngưỡng cục bộ.
- Road ROI dùng hình thang phối cảnh nhưng không bật final vì làm mất TP.
- Wet/shadow suppression giảm FP do vùng trơn/tối/vũng nước.
- Failure gallery gồm success, partial, low recall, false positive và false negative.

Branch:

```powershell
git checkout -b tv4-segmentation-failure-analysis
```

Commit:

```powershell
git add src/segmentation.py src/road_filter.py scripts/generate_failure_gallery.py report/DEMO_FLOW_15_MIN.md report/figures/failure_gallery/failure_gallery_notes.md
git commit -m "Document segmentation suppression and failure analysis"
git push -u origin tv4-segmentation-failure-analysis
```
