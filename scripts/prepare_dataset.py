from __future__ import annotations

"""Chuẩn bị dataset Kaggle về đúng cấu trúc của đồ án.

Input có thể là file zip tải từ Kaggle hoặc thư mục đã giải nén. Script sẽ copy
ảnh/XML vào `data/raw`, đổi annotation Pascal VOC sang JSON chuẩn hóa, rồi chọn
một sample nhỏ để demo nhanh.
"""

import argparse
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.convert_annotations import convert_voc
from src.utils import IMAGE_EXTENSIONS, ensure_dir, load_annotation


def main() -> None:
    """Điểm vào CLI cho bước ingest dataset."""
    parser = argparse.ArgumentParser(
        description="Prepare the Kaggle andrewmvd/pothole-detection VOC dataset for this project."
    )
    parser.add_argument("--source", required=True, help="Path to Kaggle zip file or extracted dataset folder.")
    parser.add_argument("--sample_count", type=int, default=30)
    parser.add_argument("--label_filter", default="pothole")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Clear existing raw/sample dataset files first.")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists():
        raise FileNotFoundError(f"Source does not exist: {source}")

    if args.clean:
        _clear_dataset_dirs()

    # Nếu input là zip, giải nén tạm; nếu là folder thì dùng trực tiếp.
    dataset_root = _extract_if_zip(source)
    raw_images = ensure_dir("data/raw/images")
    raw_xml = ensure_dir("data/raw/annotations")
    raw_json = ensure_dir("data/raw/annotations_json")
    sample_images = ensure_dir("data/sample/images")
    sample_annotations = ensure_dir("data/sample/annotations")

    copied_images = _copy_files(_find_images(dataset_root), raw_images)
    copied_xml = _copy_files(_find_xml(dataset_root), raw_xml)
    if not copied_images:
        raise FileNotFoundError(f"No images found under {dataset_root}")
    if not copied_xml:
        raise FileNotFoundError(f"No Pascal VOC XML annotations found under {dataset_root}")

    # Chuẩn hóa annotation về JSON để toàn pipeline không phụ thuộc Pascal VOC XML.
    convert_voc(raw_images, raw_xml, raw_json, args.label_filter)
    selected = _make_sample(raw_images, raw_json, sample_images, sample_annotations, args.sample_count, args.seed)
    summary = _write_summary(raw_images, raw_xml, raw_json, sample_annotations)

    print("Dataset prepared.")
    print(f"Source root: {dataset_root}")
    print(f"Copied images: {len(copied_images)}")
    print(f"Copied XML annotations: {len(copied_xml)}")
    print(f"Converted JSON annotations: {summary['json_annotations']}")
    print(f"Total boxes: {summary['total_boxes']}")
    print(f"Sample pairs: {len(selected)}")
    print("")
    print("Next commands:")
    print("python main.py --mode visualize-gt --image_dir data/sample/images --annotation_dir data/sample/annotations")
    print("python main.py --mode evaluate --image_dir data/sample/images --annotation_dir data/sample/annotations")


def _extract_if_zip(source: Path) -> Path:
    """Trả về thư mục dataset, tự giải nén nếu source là file zip."""
    if source.is_dir():
        return source
    if source.suffix.lower() != ".zip":
        raise ValueError(f"Expected a .zip file or folder, got: {source}")
    output_dir = ensure_dir(Path("downloads") / "extracted" / source.stem)
    with zipfile.ZipFile(source, "r") as zip_file:
        zip_file.extractall(output_dir)
    return output_dir


def _find_images(root: Path) -> list[Path]:
    """Tìm toàn bộ ảnh trong cây thư mục dataset."""
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _find_xml(root: Path) -> list[Path]:
    """Tìm toàn bộ Pascal VOC XML annotation."""
    return sorted(p for p in root.rglob("*.xml") if p.is_file())


def _copy_files(files: list[Path], output_dir: Path) -> list[Path]:
    """Copy file và tránh đè nếu trùng tên từ nhiều thư mục con."""
    copied = []
    for path in files:
        destination = output_dir / path.name
        if destination.exists() and destination.resolve() != path.resolve():
            destination = output_dir / f"{path.stem}_{abs(hash(str(path.parent))) % 100000}{path.suffix}"
        shutil.copy2(path, destination)
        copied.append(destination)
    return copied


def _make_sample(
    raw_images: Path,
    raw_json: Path,
    sample_images: Path,
    sample_annotations: Path,
    sample_count: int,
    seed: int,
) -> list[Path]:
    """Chọn sample có ít nhất một box để demo/predict nhanh."""
    candidates = []
    for ann_path in sorted(raw_json.glob("*.json")):
        annotation = load_annotation(ann_path)
        if not annotation.get("boxes"):
            continue
        image_path = raw_images / annotation["image_id"]
        if image_path.exists():
            candidates.append((image_path, ann_path))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:sample_count]
    for image_path, ann_path in selected:
        shutil.copy2(image_path, sample_images / image_path.name)
        shutil.copy2(ann_path, sample_annotations / ann_path.name)
    return [ann for _, ann in selected]


def _write_summary(raw_images: Path, raw_xml: Path, raw_json: Path, sample_annotations: Path) -> dict[str, int]:
    """Ghi thống kê dataset để report/README dùng lại."""
    total_boxes = 0
    json_count = 0
    sample_count = len(list(sample_annotations.glob("*.json")))
    for ann_path in raw_json.glob("*.json"):
        json_count += 1
        total_boxes += len(load_annotation(ann_path).get("boxes", []))
    summary = {
        "raw_images": len([p for p in raw_images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]),
        "xml_annotations": len(list(raw_xml.glob("*.xml"))),
        "json_annotations": json_count,
        "sample_annotations": sample_count,
        "total_boxes": total_boxes,
    }
    Path("data/processed/dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _clear_dataset_dirs() -> None:
    """Dọn dữ liệu cũ khi chạy lại ingest với `--clean`."""
    for folder in [
        Path("data/raw/images"),
        Path("data/raw/annotations"),
        Path("data/raw/annotations_json"),
        Path("data/sample/images"),
        Path("data/sample/annotations"),
    ]:
        ensure_dir(folder)
        for path in folder.iterdir():
            if path.name == ".gitkeep":
                continue
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)


if __name__ == "__main__":
    main()
