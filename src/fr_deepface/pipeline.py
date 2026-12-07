"""Thin wrappers around deepface.DeepFace with this project's default config and timing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from deepface import DeepFace
from deepface.modules.exceptions import SpoofDetected

from fr_deepface import config


@dataclass
class TimedResult:
    result: Any
    seconds: float


def _timed(fn, *args, **kwargs) -> TimedResult:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return TimedResult(result=result, seconds=time.perf_counter() - start)


def verify(
    img1: Union[str, Path],
    img2: Union[str, Path],
    model_name: str = config.MODEL_NAME,
    detector_backend: str = config.DETECTOR_BACKEND,
    distance_metric: str = config.DISTANCE_METRIC,
    anti_spoofing: bool = config.ANTI_SPOOFING,
) -> TimedResult:
    """Compare two face images and report whether they're the same identity.

    Raises deepface.modules.exceptions.SpoofDetected if anti_spoofing is True and
    either image looks like a printed photo/screen replay rather than a live face.

    DeepFace.verify() itself re-raises a caught spoof as a plain ValueError
    (SpoofDetected chained as __cause__) rather than letting it propagate
    directly, unlike represent()/find()/analyze(). We unwrap that here so every
    wrapper in this module raises the same SpoofDetected type for callers.
    """
    try:
        return _timed(
            DeepFace.verify,
            img1_path=str(img1),
            img2_path=str(img2),
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            enforce_detection=config.ENFORCE_DETECTION,
            anti_spoofing=anti_spoofing,
        )
    except ValueError as err:
        if isinstance(err.__cause__, SpoofDetected):
            raise err.__cause__ from err
        raise


def represent(
    img: Union[str, Path],
    model_name: str = config.MODEL_NAME,
    detector_backend: str = config.DETECTOR_BACKEND,
    anti_spoofing: bool = config.ANTI_SPOOFING,
) -> TimedResult:
    """Extract the face embedding(s) for an image. Raises SpoofDetected; see verify()."""
    return _timed(
        DeepFace.represent,
        img_path=str(img),
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=config.ENFORCE_DETECTION,
        anti_spoofing=anti_spoofing,
    )


def find(
    img: Union[str, Path],
    db_path: Union[str, Path] = config.DB_DIR,
    model_name: str = config.MODEL_NAME,
    detector_backend: str = config.DETECTOR_BACKEND,
    distance_metric: str = config.DISTANCE_METRIC,
    anti_spoofing: bool = config.ANTI_SPOOFING,
) -> TimedResult:
    """Search a face database (one folder per identity) for the closest match(es).

    Raises SpoofDetected on the query image; see verify(). Database images are
    not spoof-checked (anti_spoofing only applies to the incoming query).
    """
    return _timed(
        DeepFace.find,
        img_path=str(img),
        db_path=str(db_path),
        model_name=model_name,
        detector_backend=detector_backend,
        distance_metric=distance_metric,
        enforce_detection=config.ENFORCE_DETECTION,
        anti_spoofing=anti_spoofing,
    )


def analyze(
    img: Union[str, Path],
    actions: tuple = ("age", "gender", "emotion", "race"),
    detector_backend: str = config.DETECTOR_BACKEND,
    anti_spoofing: bool = config.ANTI_SPOOFING,
) -> TimedResult:
    """Predict demographic/attribute data for each detected face. Raises SpoofDetected; see verify()."""
    return _timed(
        DeepFace.analyze,
        img_path=str(img),
        actions=list(actions),
        detector_backend=detector_backend,
        enforce_detection=config.ENFORCE_DETECTION,
        anti_spoofing=anti_spoofing,
    )


def extract_faces(
    img: Union[str, Path],
    detector_backend: str = config.DETECTOR_BACKEND,
    anti_spoofing: bool = config.ANTI_SPOOFING,
) -> TimedResult:
    """Detect and crop/align faces from an image.

    Unlike the other wrappers, this does NOT raise on a spoof - each face dict in
    the result instead gets 'is_real' (bool) and 'antispoof_score' (float) keys
    when anti_spoofing is True, so you can inspect every face rather than abort
    on the first fake one.
    """
    return _timed(
        DeepFace.extract_faces,
        img_path=str(img),
        detector_backend=detector_backend,
        enforce_detection=config.ENFORCE_DETECTION,
        anti_spoofing=anti_spoofing,
    )
