# How It Works, Usage and Features

[← Back to documentation index](README.md)

## How it works

MemeCam is a loop that runs once per webcam frame, typically 15–30 times a
second.

```mermaid
flowchart LR
    A[Webcam] -->|BGR frame| B[Capture & mirror]
    B --> C[Landmark detection<br/>face · hands · pose]
    C -->|Detections| D[Gesture recognition<br/><i>planned</i>]
    D -->|gesture name| E[Meme lookup<br/><i>planned</i>]
    C -->|Detections| F[Render overlay]
    E --> F
    F --> G[Display window]
```

1. **Capture.** OpenCV reads a 640×480 frame from the webcam. The frame is a
   NumPy array of shape `(480, 640, 3)` in BGR order. It is flipped
   horizontally so the feed behaves like a mirror.
2. **Detect landmarks.** The frame is converted to RGB and run through three
   pretrained MediaPipe models:
   - **Face:** 478 3-D landmarks and 52 expression coefficients
     ("blendshapes", e.g. `jawOpen`, `mouthSmileLeft`)
   - **Hands:** up to two hands, 21 landmarks each, plus a Left/Right label
     and its confidence
   - **Pose:** 33 body landmarks, each with a visibility score

   The results are packed into a single `Detections` object made of plain
   NumPy arrays.
3. **Recognize the gesture** *(planned)*. A function maps `Detections` to a
   gesture name such as `"shocked"` or `"thumbs_up"`. In stage 1 this is
   hand-written rules. In stage 2 it is a trained classifier.
4. **Look up the meme** *(planned)*. `memes/memes.json` maps the gesture name
   to an image file in `memes/`.
5. **Render and display.** Landmarks and skeleton lines are drawn over the
   frame, along with an FPS counter, a detection summary and a key-help line.
   The result is shown in an OpenCV window, and key presses are handled.

## Installation

Requirements: Python 3.11+ and a webcam. Development uses Windows 10 and
Python 3.13.

```sh
git clone https://github.com/gabeamv/memecam.git
cd memecam
python -m venv .venv
.venv\Scripts\activate             # Windows (PowerShell)
source .venv/bin/activate          # macOS / Linux
pip install mediapipe opencv-python numpy pytest
python scripts/download_models.py  # one-time, ~17 MB into models/
```

`download_models.py` skips files that already exist, so it is safe to run
again. If PowerShell refuses to run `activate`, run
`.venv\Scripts\python <command>` directly.

## Running

```sh
python -m memecam.app
```

| Option | Effect |
|---|---|
| `--camera N` | Use video device `N` (default `0`). Useful when virtual cameras such as OBS take index 0. |
| `--swap-handedness` | Swap the Left/Right hand labels if they appear reversed. |
| `--help` | List all options. |

### Controls

| Key | Action |
|---|---|
| `q` | Quit (closing the window also quits) |
| `f` | Toggle face landmarks |
| `h` | Toggle hand landmarks |
| `p` | Toggle pose skeleton |

### On-screen display

- **Top left:** smoothed frames per second, and a summary such as
  `face: yes  hands: 2  pose: yes`
- **Hands:** white skeleton lines. Points are blue for a Left hand and orange
  for a Right hand, with a label such as `Right 0.97` under the wrist.
- **Face:** 478 small grey points
- **Body:** green skeleton for shoulders, arms, torso and legs. Points the
  model thinks are out of view (visibility < 0.5) are hidden.

### Running the tests

```sh
pytest
```

The tests do not need a camera or model files.

## Features

### Implemented

- Live webcam capture with mirroring and a fast camera backend on Windows
- Face, hand and pose landmark detection running together on every frame
- Face blendshape extraction (52 expression coefficients)
- Landmark visualization, with each overlay switchable on and off
- Smoothed FPS readout and detection status
- Model download script that pins model versions and writes files atomically
- Unit test suite (16 tests) covering every part that does not need a camera

### Planned

| Feature | Stage |
|---|---|
| Rule-based gesture recognition (e.g. mouth open, thumbs up, hands up) | 1 |
| JSON gesture-to-meme mapping and meme display beside the feed | 1 |
| Temporal smoothing so the meme doesn't flicker | 1 |
| Recording mode: press a key to save labelled landmark samples | 2 |
| Feature normalization and a trained gesture classifier | 2 |

## Platform support

| Platform | Status |
|---|---|
| Windows 10, Python 3.13 | Tested. Uses the DirectShow camera backend. |
| macOS | Written to be portable but **not yet tested**. Uses OpenCV's default camera backend (AVFoundation). |
| Linux | Not tested. Uses OpenCV's default camera backend (usually V4L2). |

**macOS camera permission:** macOS only lets apps it has approved use the
camera. The first run will show a permission prompt for the app that launched
Python (Terminal, iTerm or VS Code). If it is denied or never appears, the
camera fails to open with `CameraError`, or gives black frames. Allow it under
**System Settings → Privacy & Security → Camera**, then restart that app.

## Known issues and open questions

- **Handedness direction not yet verified.** It is not yet confirmed whether
  MediaPipe's Left/Right labels are correct for mirrored frames. Raise your
  right hand and check its label. If it reads `Left`, use `--swap-handedness`.
- **Frame rate with people in view not yet measured.** On a blank frame,
  detection takes about 20 ms. With a face, hands and body in view, all three
  models do more work, so it will be slower.
- **Media Foundation camera hang (worked around).** On the development
  machine, OpenCV's default Windows backend (MSMF) did not open the camera
  within 45 s. The app now uses DirectShow on Windows. See
  [architecture](architecture.md#design-decisions).
