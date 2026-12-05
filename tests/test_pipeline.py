"""Smoke tests. Face-detection tests are skipped unless you've dropped real face
images into data/db/ or data/raw/ (we don't ship anyone's photo with this repo).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fr_deepface import config  # noqa: E402


def test_deepface_imports():
    from deepface import DeepFace  # noqa: F401


def test_config_dirs_exist():
    for d in (config.DATA_DIR, config.DB_DIR, config.RAW_DIR, config.OUTPUTS_DIR):
        assert d.is_dir()


def _first_image(folder: Path):
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        found = next(folder.rglob(ext), None)
        if found:
            return found
    return None


@pytest.mark.skipif(
    _first_image(config.RAW_DIR) is None and _first_image(config.DB_DIR) is None,
    reason="no sample images in data/raw or data/db",
)
def test_represent_on_sample_image():
    from fr_deepface import pipeline

    img = _first_image(config.RAW_DIR) or _first_image(config.DB_DIR)
    timed = pipeline.represent(img)
    assert len(timed.result) > 0
    assert len(timed.result[0]["embedding"]) > 0
