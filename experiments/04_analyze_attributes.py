"""Predict age, gender, emotion and race for each face in an image.

Usage:
    python experiments/04_analyze_attributes.py path/to/img.jpg
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fr_deepface import pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("img")
    args = parser.parse_args()

    timed = pipeline.analyze(args.img)
    for i, face in enumerate(timed.result):
        print(f"--- face {i} ---")
        print(json.dumps({
            "age": face["age"],
            "dominant_gender": face["dominant_gender"],
            "dominant_emotion": face["dominant_emotion"],
            "dominant_race": face["dominant_race"],
            "region": face["region"],
        }, indent=2))
    print(f"\nAnalyzed {len(timed.result)} face(s) in {timed.seconds:.2f}s")


if __name__ == "__main__":
    main()
