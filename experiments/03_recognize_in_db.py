"""Identify a person by searching data/db/<identity>/*.jpg for the closest match.

Usage:
    python experiments/03_recognize_in_db.py path/to/query.jpg
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepface.modules.exceptions import SpoofDetected  # noqa: E402

from fr_deepface import config, pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query_img")
    parser.add_argument("--db", default=str(config.DB_DIR))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--anti-spoofing", action="store_true", default=config.ANTI_SPOOFING,
                         help="reject the query image if it looks like a printed-photo/screen-replay spoof")
    args = parser.parse_args()

    try:
        timed = pipeline.find(args.query_img, db_path=args.db, anti_spoofing=args.anti_spoofing)
    except SpoofDetected as exc:
        print(f"SPOOF DETECTED: {exc}")
        return
    matches_df = timed.result[0]  # one DataFrame per detected face in the query image

    if matches_df.empty:
        print("No match found in the database.")
        return

    cols = ["identity", "distance", "threshold"]
    print(matches_df[cols].head(args.top_k).to_string(index=False))
    print(f"\nSearched in {timed.seconds:.2f}s")


if __name__ == "__main__":
    main()
