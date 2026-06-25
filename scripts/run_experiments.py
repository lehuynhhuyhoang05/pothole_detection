from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments import run_baseline_experiments, run_branch_experiments, run_classifier_experiments
from src.utils import ensure_dir, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run required experiment comparisons for the pothole CV project.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image_dir", default="data/sample/images")
    parser.add_argument("--annotation_dir", default="data/sample/annotations")
    parser.add_argument("--output_dir", default="outputs/metrics/experiments")
    parser.add_argument("--group", choices=["baseline", "branches", "classifier", "all"], default="all")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = ensure_dir(args.output_dir)

    if args.group in {"baseline", "all"}:
        summary = run_baseline_experiments(args.image_dir, args.annotation_dir, config, output_dir)
        print("\nBaseline summary")
        print(summary.to_string(index=False))
    if args.group in {"branches", "all"}:
        summary = run_branch_experiments(args.image_dir, args.annotation_dir, config, output_dir)
        print("\nBranch summary")
        print(summary.to_string(index=False))
    if args.group in {"classifier", "all"}:
        summary = run_classifier_experiments(args.image_dir, args.annotation_dir, config, output_dir)
        print("\nClassifier summary")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

