# fr_deepface

Sandbox for face-recognition experiments built on top of
[DeepFace](https://github.com/serengil/deepface).

## Setup

```bash
conda create -n fr_deepface python=3.11
conda activate fr_deepface

# CPU-only PyTorch first. Skipping --index-url here pulls PyPI's default build,
# which drags in the full CUDA/NVIDIA stack (~2GB) even on machines with no GPU.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

DeepFace now supports three interchangeable backends (TensorFlow, PyTorch, ONNX
Runtime). This repo installs the **PyTorch** backend (`deepface[pytorch]`) since
it's lighter than TensorFlow and well supported. To force a different backend at
runtime, set `DEEPFACE_BACKEND_ENGINE=tensorflow|pytorch|onnx` before installing
the matching extra and running a script. If you have an NVIDIA GPU and want it
used, install the matching CUDA build of torch instead of the CPU-only one above.

Model weights are downloaded automatically on first use into `~/.deepface/weights`.

## Layout

```
src/fr_deepface/      reusable config + pipeline wrappers around DeepFace.*
experiments/          runnable scripts, one per experiment
data/db/<name>/*.jpg  known-identity face database used by find()/recognition
data/raw/             scratch input images for one-off experiments
outputs/              benchmark results, plots, etc. (gitignored)
tests/                smoke tests (pytest)
```

## Experiments

```bash
# 1. Verify whether two images are the same person
python experiments/01_verify_pair.py path/to/a.jpg path/to/b.jpg

# 2. Pre-embed everyone in data/db/<name>/*.jpg (optional; find() does this lazily anyway)
python experiments/02_build_face_db.py

# 3. Identify a face by searching data/db/
python experiments/03_recognize_in_db.py path/to/query.jpg

# 4. Predict age/gender/emotion/race
python experiments/04_analyze_attributes.py path/to/img.jpg

# 5. Benchmark model/detector combos against a labeled pairs CSV
python experiments/05_benchmark_models.py data/raw/pairs.csv \
    --models Facenet512 ArcFace SFace \
    --detectors retinaface opencv yolov8

# 6. Check whether faces look live or like a printed-photo/screen-replay spoof
python experiments/06_check_liveness.py path/to/img.jpg
```

Pass `--anti-spoofing` to scripts 1 and 3 to reject spoofed faces (raises/handles
`SpoofDetected` instead of comparing a fake). Script 6 always runs the spoof
check and reports every face's `is_real`/score rather than aborting on one.

Default model/detector/metric live in [src/fr_deepface/config.py](src/fr_deepface/config.py)
— edit there to change the defaults every script uses, or pass `--model`/`--detector`
flags where a script supports them.

## Notes

- No face images are checked into this repo. Put your own under `data/db/` (one
  folder per identity) and `data/raw/` — both are gitignored.
- `DeepFace.find()` caches embeddings as a `.pkl` next to the images in `data/db/`;
  delete it (or the folder) after adding/removing identities to force a rebuild.
- Run `pytest` for smoke tests; face-detection tests auto-skip until you add
  sample images.
