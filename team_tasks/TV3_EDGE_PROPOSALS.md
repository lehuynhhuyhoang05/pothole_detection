# TV3 - Edge, contour, MSER and texture proposal task

Bạn phụ trách nhánh biên và proposal.

File nên đọc/sửa:

```text
src/edge_detection.py
src/contour_detection.py
src/detector.py
src/parameter_sweep.py
scripts/summarize_ablation.py
```

Nội dung cần nắm để trình bày:

- Canny phát hiện vùng có gradient mạnh.
- Morphology nối biên bị đứt.
- Contour biến edge map thành candidate boxes.
- MSER bổ sung vùng ổn định theo cường độ.
- Texture window tăng recall bằng edge density/texture/darkness score.
- Candidate generation là nút nghẽn chính của detector.

Branch:

```powershell
git checkout -b tv3-edge-contour-proposals
```

Commit:

```powershell
git add src/edge_detection.py src/contour_detection.py src/detector.py src/parameter_sweep.py scripts/summarize_ablation.py
git commit -m "Document edge contour and proposal generation"
git push -u origin tv3-edge-contour-proposals
```
