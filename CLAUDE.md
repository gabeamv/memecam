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

### Stage 1: rule-based gestures
1. Webcam viewer with face, hand and pose landmarks drawn ← *current*
2. Gesture rules: pure functions from landmarks/blendshapes to a gesture name
3. Meme lookup: `memes/memes.json` maps gesture name → image file in `memes/`
4. Show the meme next to the webcam feed, with smoothing so it doesn't flicker

### Stage 2: learned classifier
1. Recording mode: press a key to save labelled landmark samples to disk
2. Feature extraction: normalize landmarks (relative to wrist/face, scale-invariant)
3. Train a small scikit-learn or PyTorch classifier on those samples
4. Swap it in behind the same "landmarks → gesture name" interface as the rules

## Design rules

- Keep detection, gesture logic and display separate. Gesture logic must be
  testable with fake landmark data, without a webcam or a model file.
- One shared result type for "what was detected this frame" that both the
  stage 1 rules and the stage 2 classifier consume.
- Tests go in `tests/`. Don't write tests that require a camera.

## Commands

```sh
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux
pip install mediapipe opencv-python numpy pytest
python scripts/download_models.py   # once; models/ is gitignored
python -m memecam.app               # run the viewer
pytest
```
