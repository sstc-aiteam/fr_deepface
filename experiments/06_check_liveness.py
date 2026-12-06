"""Check whether each face in an image looks like a live face or a spoof
(printed photo, phone/monitor replay) using DeepFace's Fasnet anti-spoofing model.

Unlike verify()/find()/analyze(), this never raises on a spoof - it reports
every detected face's is_real/antispoof_score so you can inspect all of them.

Usage:
    python experiments/06_check_liveness.py path/to/img.jpg
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fr_deepface import config, pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("img")
    parser.add_argument("--detector", default=config.DETECTOR_BACKEND)
    args = parser.parse_args()

    timed = pipeline.extract_faces(args.img, detector_backend=args.detector, anti_spoofing=True)
    faces = timed.result

    if not faces:
        print("No face detected.")
        return

    for i, face in enumerate(faces):
        verdict = "REAL" if face["is_real"] else "SPOOF"
        print(f"face {i}: {verdict}  score={face['antispoof_score']:.3f}  "
              f"confidence={face['confidence']:.2f}  region={face['facial_area']}")

    print(f"\nChecked {len(faces)} face(s) in {timed.seconds:.2f}s")


if __name__ == "__main__":
    main()
