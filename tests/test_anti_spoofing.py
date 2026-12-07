"""Anti-spoofing tests. Mock the Fasnet model's verdict instead of needing a real
printed-photo/screen-replay image (DeepFace's own test suite does the same) -
this exercises our wrapper's exception handling deterministically and fast.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepface.modules.exceptions import SpoofDetected  # noqa: E402

from fr_deepface import config, pipeline  # noqa: E402


def _first_image(folder: Path):
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        found = next(folder.rglob(ext), None)
        if found:
            return found
    return None


SAMPLE_IMG = _first_image(config.RAW_DIR) or _first_image(config.DB_DIR)

requires_sample_image = pytest.mark.skipif(
    SAMPLE_IMG is None, reason="no sample images in data/raw or data/db"
)


def _mock_fasnet(is_real: bool):
    return patch(
        "deepface.models.spoofing.pytorch.FasNet.Fasnet.analyze",
        return_value=(is_real, 0.99),
    )


@requires_sample_image
def test_verify_raises_spoof_detected_on_fake():
    with _mock_fasnet(is_real=False):
        with pytest.raises(SpoofDetected):
            pipeline.verify(SAMPLE_IMG, SAMPLE_IMG, anti_spoofing=True)


@requires_sample_image
def test_verify_passes_through_on_real():
    with _mock_fasnet(is_real=True):
        timed = pipeline.verify(SAMPLE_IMG, SAMPLE_IMG, anti_spoofing=True)
    assert timed.result["verified"] is True


@requires_sample_image
def test_represent_raises_spoof_detected_on_fake():
    with _mock_fasnet(is_real=False):
        with pytest.raises(SpoofDetected):
            pipeline.represent(SAMPLE_IMG, anti_spoofing=True)


@requires_sample_image
def test_find_raises_spoof_detected_on_fake():
    with _mock_fasnet(is_real=False):
        with pytest.raises(SpoofDetected):
            pipeline.find(SAMPLE_IMG, anti_spoofing=True)


@requires_sample_image
@pytest.mark.parametrize("is_real", [True, False])
def test_extract_faces_reports_verdict_without_raising(is_real):
    with _mock_fasnet(is_real=is_real):
        timed = pipeline.extract_faces(SAMPLE_IMG, anti_spoofing=True)
    assert timed.result[0]["is_real"] is is_real
    assert timed.result[0]["antispoof_score"] == pytest.approx(0.99)


@requires_sample_image
def test_anti_spoofing_disabled_skips_fasnet_entirely():
    with _mock_fasnet(is_real=False) as mocked:
        pipeline.represent(SAMPLE_IMG, anti_spoofing=False)
    mocked.assert_not_called()
