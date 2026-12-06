"""Verify whether two images show the same person.

Usage:
    python experiments/01_verify_pair.py path/to/img1.jpg path/to/img2.jpg
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepface.modules.exceptions import SpoofDetected  # noqa: E402

from fr_deepface import config, pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("img1")
    parser.add_argument("img2")
    parser.add_argument("--model", default=config.MODEL_NAME)
    parser.add_argument("--detector", default=config.DETECTOR_BACKEND)
    parser.add_argument("--metric", default=config.DISTANCE_METRIC)
    parser.add_argument("--anti-spoofing", action="store_true", default=config.ANTI_SPOOFING,
                         help="reject printed-photo/screen-replay spoofs instead of comparing them")
    args = parser.parse_args()

    try:
        timed = pipeline.verify(
            args.img1, args.img2, model_name=args.model, detector_backend=args.detector,
            distance_metric=args.metric, anti_spoofing=args.anti_spoofing,
        )
    except SpoofDetected as exc:
        print(f"SPOOF DETECTED: {exc}")
        return
    result = timed.result
    print(json.dumps(result, indent=2, default=str))
    verdict = "SAME person" if result["verified"] else "DIFFERENT people"
    print(f"\n{verdict} | distance={result['distance']:.4f} threshold={result['threshold']:.4f} "
          f"| {timed.seconds:.2f}s")


if __name__ == "__main__":
    main()
