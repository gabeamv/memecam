# Tech Stack

[← Back to documentation index](README.md)

## Runtime

| Component | Version in use | Role |
|---|---|---|
| **Python** | 3.11+ (developed on 3.13.9) | Application language |
| **OpenCV** (`opencv-python`) | 5.1.0 | Camera capture, colour conversion, drawing, display window, keyboard input |
| **MediaPipe** | 1.4.0 | Pretrained face, hand and pose landmark models, run on the CPU through its Tasks API |
| **NumPy** | (pulled in by the above) | All landmark data is held in `ndarray`s; vectorized coordinate maths, matching, and alpha blending |

## Models

The models are downloaded by `scripts/download_models.py` into `models/`,
which is not committed to git. Versions are pinned (`/float16/1/` in the URL)
so behaviour stays reproducible.

| File | Size | Output |
|---|---|---|
| `face_landmarker.task` | 3.8 MB | 478 landmarks + 52 blendshapes |
| `hand_landmarker.task` | 7.8 MB | 21 landmarks + handedness per hand |
| `pose_landmarker_lite.task` | 5.8 MB | 33 landmarks + visibility |

A `.task` file is a bundle that holds a detector network, a landmark network
and (for the face) a blendshape network, plus metadata. All models use
**float16** weights: half the size of float32, with negligible accuracy loss.
The pose model uses the **lite** variant, the fastest of lite, full and heavy.

## Development tooling

| Tool | Role |
|---|---|
| `venv` (in `.venv/`) | Isolated environment. `uv` also works. |
| `pytest` | Unit tests in `tests/`, configured in `pyproject.toml` |
| git / GitHub | Version control (`github.com/gabeamv/memecam`, public) |

## Planned

| Component | Stage | Role |
|---|---|---|
| **scikit-learn** or **PyTorch** | 2 | Training a small classifier that maps landmark features to memes, from several recorded examples per meme. scikit-learn fits small tabular datasets well (k-NN, logistic regression, SVM, random forests). PyTorch is the choice if a small MLP is used. |

## Why these choices

- **MediaPipe rather than training a vision model.** Accurate landmark
  detection would need large labelled datasets and a GPU to train. MediaPipe
  provides models that run in real time on the CPU, so this project can focus
  on the parts worth learning: turning landmarks into features, matching them
  against memes, and anchoring overlays.
- **The MediaPipe Tasks API rather than `mp.solutions`.** `mp.solutions` was
  the legacy API, with models bundled in the package. It no longer exists in
  current releases. The Tasks API is maintained, works the same way across
  platforms, and loads models from separate files.
- **OpenCV for the user interface.** `cv2.imshow` and `cv2.waitKey` are enough
  for a single video window with keyboard controls, and need no GUI framework.
  A GUI toolkit can be added later if the interface grows.
- **Stage 1 matching in plain NumPy, without scikit-learn.** With about 10
  memes and fewer than 60 numbers per part, a linear scan takes 0.4 ms per
  frame. scikit-learn's `NearestNeighbors` would fit a single metric over one
  fixed-length vector. Here each meme is compared on a different set of parts
  and visible points, and against its mirror image as well, which is easier
  to write, test and explain directly. scikit-learn is introduced in stage 2,
  where it earns its place: training and cross-validation.
- **Animated memes through OpenCV, without Pillow.** OpenCV 5's
  `cv2.imreadanimation` reads GIF, APNG and WebP animations with each frame's
  duration (checked by a write/read round trip in the tests), so animation
  needs no extra dependency.
- **The overlay's transform fit written by hand.** `cv2.estimateAffinePartial2D`
  fits the same kind of transform, but with RANSAC, which is designed for
  point matches that include outliers. Here the point pairs are known
  correspondences, so a 6-line closed-form least-squares fit is exact,
  faster and easier to explain.
- **Only the standard library in scripts.** `download_models.py` uses `urllib`
  rather than `requests`, so it adds no dependency.
- **pip install list rather than a lockfile (for now).** `pyproject.toml`
  currently holds only pytest settings. Moving the dependencies into it is a
  planned cleanup.
