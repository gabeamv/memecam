# MemeCam

A webcam app that detects face, hand and body gestures and shows a matching meme.

## Working with the owner

This is a learning project. Build in small stages and explain each piece as it is
added: what it does, why it is designed that way, and what alternatives were
rejected. Prefer readable code over clever code. Show a plan before large changes.

## Documentation must stay in sync (required)

`docs/` documents the project for a master's-level CS reader. **Every change to
code, behaviour, dependencies or plans must update the affected docs in the
same change**, so the docs always describe the code as it currently is:

- `docs/README.md`: title, purpose and goal, stage status, links to the pages
  below
- `docs/usage.md`: how it works, install/run, controls, features, known issues
- `docs/tech-stack.md`: libraries, models, versions, rationale
- `docs/architecture.md`: layout, modules, data types, design decisions, tests
- `docs/concepts.md`: CV / ML / software-engineering concepts (used or planned)
- `docs/prompts.md`: **append every user prompt verbatim**, with a one-line
  outcome, under the current session's date

## Stack

- Python 3.11+ (the dev machine runs 3.13)
- OpenCV (`opencv-python`): webcam capture, drawing, display window
- MediaPipe Tasks API: `FaceLandmarker`, `HandLandmarker`, `PoseLandmarker`
- NumPy
- pytest
- Stage 2 only: scikit-learn or PyTorch
- Environment: `venv` in `.venv/` (uv is also fine)

### MediaPipe: use the Tasks API, not `mp.solutions`

The legacy `mp.solutions` API is gone from current mediapipe releases (1.4.0 has
no `mp.solutions`). Use `mediapipe.tasks.python.vision`:

- Models are separate `.task` files in `models/`. They are downloaded by a
  script, not committed.
- Use `RunningMode.VIDEO` with `detect_for_video(image, timestamp_ms)`. It is
  synchronous (easy to follow) and tracks landmarks between frames.
  Timestamps must strictly increase.
- Prefer face **blendshapes** (`jawOpen`, `mouthSmileLeft`, …) over raw
  landmark geometry for face gestures.

## Plan

The user makes a face, hand sign or body pose; MemeCam finds the meme in its
library that is most similar and overlays it on the user's face, hand or
body, anchored to their landmarks. There are no hand-written gesture rules:
each meme carries its own reference pose.

### Stage 1: similarity matching against a meme library

1. Webcam viewer with face, hand and pose landmarks drawn ✓
2. **Meme library** ✓ (`memecam/library.py`, `python -m memecam.library
   [--force] [--preview]`): settings in `memes/memes.json` (`name`, `file`,
   `source: image|acted`, `anchor: auto|face|hand|body`, optional `crop`);
   generated references in `memes/references/<id>.json` (a serialized
   `Detections`). Detection uses `Detector(mode="image")`.
3. **Matching** ✓ (`memecam/features.py`, `memecam/matcher.py`;
   `python -m memecam.matcher` re-measures `PART_SCALES`): face =
   51 blendshapes; hand/body = 2D points, aspect-corrected (`Detections.image_size`),
   translation- and scale-normalized, rotation kept. Compared against each
   meme and its mirror image; parts scaled by median between-meme distance;
   threshold (`--threshold`, default 0.8), EMA smoothing, hysteresis. App
   shows the match; `m` toggles a scores panel.
4. **Overlay** ✓ (`memecam/overlay.py`, `MemeOverlay`): cut out the meme's
   anchor region (+ margin), fit a similarity transform on rigid points
   (closed-form complex least squares), feathered-oval alpha, EMA on the
   matrix; mirrored matches flip the cutout and swap point labels. GIFs via
   `cv2.imreadanimation`. `o` toggles it. Image-source memes only. Shown only
   after the same match is held `HOLD_SECONDS` = 1.5 s (`HoldTimer` in
   app.py, `--hold`), with a progress bar.
5. **Act-it-out mode** ✓ (`memecam/act.py`, `python -m memecam.act [ids]`):
   for memes MediaPipe can't read, the user holds the pose; 3 s countdown,
   1 s recorded and averaged (`average_detections`, parts kept if seen in
   ≥ 50% of frames), saved by `library.save_acted` (source → acted). Acted
   memes are drawn box-fitted (`live_anchor_box`, `box_transform`).

Stage 1 is complete. **Next: stage 2.**

### Stage 2: learned matching

1. Record several examples per meme (act-it-out, repeated)
2. Train a small scikit-learn or PyTorch classifier over the same features
3. Swap it in behind the same `Detections → (meme, score) | None` interface
   as nearest-neighbour matching; evaluate with session-grouped splits

## Design rules

- Keep detection, matching logic and display separate. Matching logic must be
  testable with fake landmark data, without a webcam or a model file.
- One shared result type for "what was detected this frame" (`Detections`)
  that both stage 1 nearest-neighbour matching and the stage 2 classifier
  consume.
- Tests go in `tests/`. Don't write tests that require a camera.

## Commands

```sh
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux
pip install mediapipe opencv-python numpy pytest
python scripts/download_models.py   # once; models/ is gitignored
python scripts/download_memes.py    # once; meme images are gitignored
python -m memecam.library --preview # build meme references; check memes/preview/
python -m memecam.matcher           # print measured part scales for matching
python -m memecam.act               # act out memes MediaPipe can't read
python -m memecam.app               # run the app
pytest
```
