from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import IMAGE_EXTENSIONS, ensure_dir, load_annotation


def main() -> None:
    parser = argparse.ArgumentParser(description="Create train/val/test split folders from normalized raw data.")
    parser.add_argument("--image_dir", default="data/raw/images")
    parser.add_argument("--annotation_dir", default="data/raw/annotations_json")
    parser.add_argument("--output_dir", default="data/splits")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    ratios = [args.train_ratio, args.val_ratio, args.test_ratio]
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    image_dir = Path(args.image_dir)
    annotation_dir = Path(args.annotation_dir)
    output_dir = Path(args.output_dir)
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    pairs = _collect_pairs(image_dir, annotation_dir)
    if not pairs:
        raise FileNotFoundError(f"No image/annotation pairs found in {image_dir} and {annotation_dir}")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    n_total = len(pairs)
    n_train = int(round(n_total * args.train_ratio))
    n_val = int(round(n_total * args.val_ratio))
    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    summary = {
        "source_images": str(image_dir),
        "source_annotations": str(annotation_dir),
        "seed": args.seed,
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "splits": {},
    }

    for split_name, split_pairs in splits.items():
        split_image_dir = ensure_dir(output_dir / split_name / "images")
        split_annotation_dir = ensure_dir(output_dir / split_name / "annotations")
        box_count = 0
        for image_path, ann_path in split_pairs:
            shutil.copy2(image_path, split_image_dir / image_path.name)
            shutil.copy2(ann_path, split_annotation_dir / ann_path.name)
            box_count += len(load_annotation(ann_path).get("boxes", []))
        summary["splits"][split_name] = {
            "images": len(split_pairs),
            "annotations": len(split_pairs),
            "boxes": box_count,
            "image_dir": str(split_image_dir),
            "annotation_dir": str(split_annotation_dir),
        }

    ensure_dir(output_dir)
    summary_path = output_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Saved split summary to {summary_path}")


def _collect_pairs(image_dir: Path, annotation_dir: Path) -> list[tuple[Path, Path]]:
    images = {path.stem: path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS}
    pairs = []
    for ann_path in sorted(annotation_dir.glob("*.json")):
        image_id = load_annotation(ann_path).get("image_id", "")
        image_path = image_dir / image_id
        if not image_path.exists():
            image_path = images.get(ann_path.stem)
        if image_path and image_path.exists():
            pairs.append((image_path, ann_path))
    return pairs


if __name__ == "__main__":
    main()
