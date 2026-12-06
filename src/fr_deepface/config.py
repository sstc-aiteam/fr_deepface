"""Central place to pick models/detectors for all experiment scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_DIR = DATA_DIR / "db"          # one subfolder per known identity, e.g. data/db/alice/*.jpg
RAW_DIR = DATA_DIR / "raw"        # arbitrary input images for one-off experiments
OUTPUTS_DIR = ROOT / "outputs"

# Recognition model. Options: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace,
# DeepID, ArcFace, Dlib, SFace, GhostFaceNet, Buffalo_L
MODEL_NAME = "Facenet512"

# Face detector backend. Options: opencv, ssd, dlib, mtcnn, retinaface, mediapipe,
# yolov8, yolov11n/s/m, yunet, fastmtcnn, centerface
DETECTOR_BACKEND = "retinaface"

# Distance metric for verify()/find(). Options: cosine, euclidean, euclidean_l2
DISTANCE_METRIC = "cosine"

# Set True for sanity checks on synthetic/no-face images; False for real experiments.
ENFORCE_DETECTION = True

# Liveness check (printed photo / screen replay detection) via DeepFace's Fasnet model.
# verify()/represent()/find()/analyze() raise SpoofDetected when a fake is caught;
# extract_faces() instead returns is_real/antispoof_score per face.
ANTI_SPOOFING = False

for _d in (DATA_DIR, DB_DIR, RAW_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
