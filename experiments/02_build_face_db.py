"""Pre-compute and cache embeddings for everyone in data/db/<identity>/*.jpg.

DeepFace.find() builds this cache (a .pkl next to the images) automatically on first
call, but running it explicitly makes the one-time cost visible and lets you rebuild
after adding new identities.

Usage:
    python experiments/02_build_face_db.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepface import DeepFace  # noqa: E402

from fr_deepface import config  # noqa: E402


def main() -> None:
    identities = [p for p in config.DB_DIR.iterdir() if p.is_dir()]
    if not identities:
        print(f"No identity folders found under {config.DB_DIR}.")
        print("Add images as data/db/<person_name>/*.jpg and rerun.")
        return

    print(f"Found {len(identities)} identities: {[p.name for p in identities]}")

    # DeepFace.find needs a query image; feed it the first image of the first
    # identity purely to trigger (and time) the database embedding/caching step.
    probe_identity = identities[0]
    probe_img = next(probe_identity.glob("*"))

    start = time.perf_counter()
    DeepFace.find(
        img_path=str(probe_img),
        db_path=str(config.DB_DIR),
        model_name=config.MODEL_NAME,
        detector_backend=config.DETECTOR_BACKEND,
        distance_metric=config.DISTANCE_METRIC,
        enforce_detection=config.ENFORCE_DETECTION,
    )
    print(f"Database embedded/cached in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
