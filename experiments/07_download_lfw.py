"""Download the LFW (Labeled Faces in the Wild) face-verification benchmark.

Fetches the official 10-fold, 6000-pair verification protocol (3000 positive +
3000 negative pairs) from the Hugging Face mirror `marcelohaps/lfw`, which
repackages the canonical LFW `pairs.txt` alongside the original images. Only
the images actually referenced by the requested folds are downloaded (not the
full ~13k-image archive), and this script is safe to re-run: it skips images
already on disk.

Usage:
    python experiments/07_download_lfw.py                # all 10 folds (6000 pairs)
    python experiments/07_download_lfw.py --folds 1       # just fold 1 (600 pairs)

Writes images under data/raw/lfw/ and a pairs list to data/raw/lfw_pairs.csv in
the img1,img2,same format that experiments/05_benchmark_models.py expects:

    python experiments/05_benchmark_models.py data/raw/lfw_pairs.csv \\
        --models Facenet512 --detectors retinaface
"""

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fr_deepface import config  # noqa: E402

HF_DATASET = "marcelohaps/lfw"
HF_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
OUT_DIR = config.RAW_DIR / "lfw"
PAIRS_OUT = config.RAW_DIR / "lfw_pairs.csv"


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))
    return s


def _download_one(session: requests.Session, rel_path: str) -> None:
    dest = OUT_DIR / rel_path
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = session.get(f"{HF_BASE}/train/{rel_path}", timeout=30)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=10,
                         help="how many of the 10 LFW folds to fetch, 1-10 (default: all)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    session = _session()

    print(f"Fetching pairs list from huggingface.co/datasets/{HF_DATASET}...")
    pairs_resp = session.get(f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/pairs.csv", timeout=30)
    pairs_resp.raise_for_status()
    rows = [r for r in csv.DictReader(pairs_resp.text.splitlines()) if int(r["fold_id"]) <= args.folds]
    print(f"{len(rows)} pairs across {args.folds} fold(s)")

    needed = sorted({r["image_a_path"] for r in rows} | {r["image_b_path"] for r in rows})
    print(f"Downloading {len(needed)} unique images into {OUT_DIR}...")

    done = 0
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_download_one, session, rel): rel for rel in needed}
        for fut in as_completed(futures):
            rel = futures[fut]
            try:
                fut.result()
            except Exception as exc:
                errors.append((rel, exc))
            done += 1
            if done % 200 == 0 or done == len(needed):
                print(f"  {done}/{len(needed)}")

    if errors:
        print(f"\n{len(errors)} image(s) failed to download:")
        for rel, exc in errors[:10]:
            print(f"  {rel}: {exc}")

    with open(PAIRS_OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["img1", "img2", "same"])
        for r in rows:
            writer.writerow([f"lfw/{r['image_a_path']}", f"lfw/{r['image_b_path']}", r["is_same"]])

    print(f"\nWrote {len(rows)} pairs to {PAIRS_OUT}")
    print(f"Run the benchmark with:\n  python experiments/05_benchmark_models.py {PAIRS_OUT}")


if __name__ == "__main__":
    main()
