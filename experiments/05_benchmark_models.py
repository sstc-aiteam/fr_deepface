"""Benchmark accuracy/speed of model x detector combinations on labeled image pairs.

Expects a CSV of labeled pairs (e.g. data/raw/pairs.csv) with columns:
    img1,img2,same
where img1/img2 are paths (absolute or relative to the CSV's folder) and same is
1 if they're the same identity, 0 otherwise.

Usage:
    python experiments/05_benchmark_models.py data/raw/pairs.csv \
        --models Facenet512 ArcFace --detectors retinaface opencv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fr_deepface import config, pipeline  # noqa: E402


def load_pairs(csv_path: Path):
    base = csv_path.parent
    pairs = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            img1 = Path(row["img1"])
            img2 = Path(row["img2"])
            pairs.append((
                img1 if img1.is_absolute() else base / img1,
                img2 if img2.is_absolute() else base / img2,
                bool(int(row["same"])),
            ))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs_csv")
    parser.add_argument("--models", nargs="+", default=[config.MODEL_NAME])
    parser.add_argument("--detectors", nargs="+", default=[config.DETECTOR_BACKEND])
    parser.add_argument("--metric", default=config.DISTANCE_METRIC)
    args = parser.parse_args()

    pairs = load_pairs(Path(args.pairs_csv))
    print(f"Loaded {len(pairs)} labeled pairs from {args.pairs_csv}")

    results = []
    for model in args.models:
        for detector in args.detectors:
            correct = 0
            errors = 0
            total_time = 0.0
            for img1, img2, same in pairs:
                try:
                    timed = pipeline.verify(
                        img1, img2, model_name=model, detector_backend=detector, distance_metric=args.metric
                    )
                except Exception as exc:  # face not found, corrupt image, etc.
                    print(f"  [{model}/{detector}] error on {img1} vs {img2}: {exc}")
                    errors += 1
                    continue
                total_time += timed.seconds
                if timed.result["verified"] == same:
                    correct += 1

            n_scored = len(pairs) - errors
            accuracy = correct / n_scored if n_scored else float("nan")
            avg_time = total_time / n_scored if n_scored else float("nan")
            results.append((model, detector, accuracy, avg_time, errors))
            print(f"{model:12s} {detector:12s} accuracy={accuracy:.3f} "
                  f"avg_time={avg_time:.3f}s errors={errors}")

    out_path = config.OUTPUTS_DIR / f"benchmark_{int(time.time())}.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "detector", "accuracy", "avg_time_s", "errors"])
        writer.writerows(results)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
