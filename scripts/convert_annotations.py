from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ensure_dir, list_images, save_annotation


def _label_matches(label: str, label_filter: str) -> bool:
    normalized = label.lower().strip()
    target = label_filter.lower().strip()
    return normalized == target or normalized == f"{target}s"


def convert_voc(image_dir: Path, annotation_dir: Path, output_dir: Path, label_filter: str) -> None:
    ensure_dir(output_dir)
    for xml_path in sorted(annotation_dir.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        filename = root.findtext("filename") or f"{xml_path.stem}.jpg"
        size = root.find("size")
        width = int(size.findtext("width")) if size is not None else 0
        height = int(size.findtext("height")) if size is not None else 0
        boxes = []
        for obj in root.findall("object"):
            label = obj.findtext("name") or "pothole"
            if label_filter and not _label_matches(label, label_filter):
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            boxes.append(
                {
                    "x_min": int(float(bnd.findtext("xmin"))),
                    "y_min": int(float(bnd.findtext("ymin"))),
                    "x_max": int(float(bnd.findtext("xmax"))),
                    "y_max": int(float(bnd.findtext("ymax"))),
                    "label": "pothole",
                }
            )
        save_annotation(output_dir / f"{Path(filename).stem}.json", {"image_id": filename, "width": width, "height": height, "boxes": boxes})


def convert_yolo(image_dir: Path, annotation_dir: Path, output_dir: Path, class_names: list[str], label_filter: str) -> None:
    ensure_dir(output_dir)
    for image_path in list_images(image_dir):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        txt_path = annotation_dir / f"{image_path.stem}.txt"
        boxes = []
        if txt_path.exists():
            for line in txt_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                class_id, x_center, y_center, box_w, box_h = map(float, line.split()[:5])
                label = class_names[int(class_id)] if int(class_id) < len(class_names) else str(int(class_id))
                if label_filter and not _label_matches(label, label_filter):
                    continue
                x_min = int(round((x_center - box_w / 2) * width))
                y_min = int(round((y_center - box_h / 2) * height))
                x_max = int(round((x_center + box_w / 2) * width))
                y_max = int(round((y_center + box_h / 2) * height))
                boxes.append({"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max, "label": "pothole"})
        save_annotation(output_dir / f"{image_path.stem}.json", {"image_id": image_path.name, "width": width, "height": height, "boxes": boxes})


def convert_coco(coco_json: Path, output_dir: Path, label_filter: str) -> None:
    ensure_dir(output_dir)
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    categories = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
    images = {img["id"]: img for img in data.get("images", [])}
    grouped = defaultdict(list)
    for ann in data.get("annotations", []):
        label = categories.get(ann["category_id"], "pothole")
        if label_filter and not _label_matches(label, label_filter):
            continue
        x, y, w, h = ann["bbox"]
        grouped[ann["image_id"]].append(
            {"x_min": int(x), "y_min": int(y), "x_max": int(x + w), "y_max": int(y + h), "label": "pothole"}
        )
    for image_id, image in images.items():
        save_annotation(
            output_dir / f"{Path(image['file_name']).stem}.json",
            {
                "image_id": image["file_name"],
                "width": int(image["width"]),
                "height": int(image["height"]),
                "boxes": grouped.get(image_id, []),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert VOC/YOLO/COCO annotations to project JSON format.")
    parser.add_argument("--format", choices=["voc", "yolo", "coco"], required=True)
    parser.add_argument("--image_dir", default="data/raw/images")
    parser.add_argument("--annotation_dir", default="data/raw/annotations")
    parser.add_argument("--output_dir", default="data/processed/annotations")
    parser.add_argument("--coco_json")
    parser.add_argument("--class_names", default="pothole", help="Comma-separated YOLO class names.")
    parser.add_argument("--label_filter", default="pothole")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    annotation_dir = Path(args.annotation_dir)
    output_dir = Path(args.output_dir)
    if args.format == "voc":
        convert_voc(image_dir, annotation_dir, output_dir, args.label_filter)
    elif args.format == "yolo":
        convert_yolo(image_dir, annotation_dir, output_dir, [name.strip() for name in args.class_names.split(",")], args.label_filter)
    else:
        if not args.coco_json:
            raise ValueError("--coco_json is required for COCO conversion")
        convert_coco(Path(args.coco_json), output_dir, args.label_filter)


if __name__ == "__main__":
    main()
