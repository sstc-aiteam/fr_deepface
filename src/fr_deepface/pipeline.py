"""Thin wrappers around deepface.DeepFace with this project's default config and timing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from deepface import DeepFace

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
) -> TimedResult:
    """Compare two face images and report whether they're the same identity."""
    return _timed(
        DeepFace.verify,
        img1_path=str(img1),
        img2_path=str(img2),
        model_name=model_name,
        detector_backend=detector_backend,
        distance_metric=distance_metric,
        enforce_detection=config.ENFORCE_DETECTION,
    )


def represent(
    img: Union[str, Path],
    model_name: str = config.MODEL_NAME,
    detector_backend: str = config.DETECTOR_BACKEND,
) -> TimedResult:
    """Extract the face embedding(s) for an image."""
    return _timed(
        DeepFace.represent,
        img_path=str(img),
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=config.ENFORCE_DETECTION,
    )


def find(
    img: Union[str, Path],
    db_path: Union[str, Path] = config.DB_DIR,
    model_name: str = config.MODEL_NAME,
    detector_backend: str = config.DETECTOR_BACKEND,
    distance_metric: str = config.DISTANCE_METRIC,
) -> TimedResult:
    """Search a face database (one folder per identity) for the closest match(es)."""
    return _timed(
        DeepFace.find,
        img_path=str(img),
        db_path=str(db_path),
        model_name=model_name,
        detector_backend=detector_backend,
        distance_metric=distance_metric,
        enforce_detection=config.ENFORCE_DETECTION,
    )


def analyze(
    img: Union[str, Path],
    actions: tuple = ("age", "gender", "emotion", "race"),
    detector_backend: str = config.DETECTOR_BACKEND,
) -> TimedResult:
    """Predict demographic/attribute data for each detected face."""
    return _timed(
        DeepFace.analyze,
        img_path=str(img),
        actions=list(actions),
        detector_backend=detector_backend,
        enforce_detection=config.ENFORCE_DETECTION,
    )


def extract_faces(
    img: Union[str, Path],
    detector_backend: str = config.DETECTOR_BACKEND,
) -> TimedResult:
    """Detect and crop/align faces from an image."""
    return _timed(
        DeepFace.extract_faces,
        img_path=str(img),
        detector_backend=detector_backend,
        enforce_detection=config.ENFORCE_DETECTION,
    )
