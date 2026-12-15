# How It Works, Usage and Features

[← Back to documentation index](README.md)

## How it works

MemeCam is a loop that runs once per webcam frame, typically 15–30 times a
second.

```mermaid
flowchart LR
    A[Webcam] -->|BGR frame| B[Capture & mirror]
    B --> C[Landmark detection<br/>face · hands · pose]
    C -->|Detections| D[Match against<br/>meme library<br/><i>planned</i>]
    L[(Meme library<br/>reference poses)] -.-> D
    D -->|meme + anchor| E[Warp meme onto<br/>face / hand / body<br/><i>planned</i>]
    C -->|Detections| F[Render landmarks + HUD]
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
3. **Match** *(planned)*. The user's landmarks are turned into normalized
   features: blendshapes for the face, and translation- and scale-invariant
   landmarks for hands and body. They are compared with each meme's reference
   features. The nearest meme within a distance threshold wins; otherwise no
   meme is shown. Smoothing over recent frames stops the result from
   flickering. In stage 2, a trained classifier replaces the single-reference
   comparison.
4. **Overlay** *(planned)*. The matched meme is drawn on its *anchor*, the
   user's face, hand or body. It is transformed to follow the anchor's
   position, scale and tilt, and blended so transparent areas stay
   transparent. GIFs play animated.
5. **Render and display.** Landmarks and skeleton lines are drawn over the
   frame, along with an FPS counter, a detection summary and a key-help line.
   The result is shown in an OpenCV window, and key presses are handled.

### Building the meme library

Each meme needs a **reference pose**: the landmarks that represent "doing this
meme".

```mermaid
flowchart LR
    M[Meme image / GIF<br/>optionally cropped] --> Q{MediaPipe finds a<br/>face, hand or body?}
    Q -->|yes| A[Reference = meme's own landmarks<br/>source: image]
    Q -->|no: cartoon, drawing,<br/>animal, text| B[User acts it out on camera<br/>Reference = user's landmarks<br/>source: acted <i>planned</i>]
    A --> J[(memes/references/id.json)]
    B --> J
```

The *anchor*, meaning where the meme is drawn on you, follows from the
reference. With `anchor: auto`, it is the first of face, hand, body that the
reference contains. You can set it explicitly in `memes/memes.json`.

### Adding a meme

1. Put the image (`.jpg`, `.png`, `.gif`, `.webp`, `.bmp`) in `memes/`.
2. Run:
   ```sh
   python -m memecam.library --preview
   ```
   New images get an entry in `memes/memes.json`. MediaPipe looks for a face,
   hands and a body in each image, and a table shows the result. Open
   `memes/preview/<id>.jpg` to see what was found.
3. If it's wrong, edit the meme's entry in `memes/memes.json` and run the
   command again. Only changed memes are re-processed.
   - **Multi-panel meme:** add `"crop": [left, top, right, bottom]` (fractions
     of the image) to use one panel, e.g. `[0, 0.5, 1, 1]` for the bottom half.
   - **Wrong body part:** set `"anchor"` to `"face"`, `"hand"` or `"body"`.
   - **Detection is junk:** set `"source": "acted"` and act it out (mode
     planned).

`--force` re-detects every image meme, for example after a model update.

### Starter memes

`scripts/download_memes.py` fetches 14 blank templates from Imgflip's
popular-memes list. They were chosen for a single clear face, hand or body
pose; obviously multi-panel templates (Drake, Gru's Plan) were left out.
Current library state:

| Meme | Found | Anchor | Status | Notes |
|---|---|---|---|---|
| Absolute Cinema | face, body | face | ready | Raised hands not found by the hand model; the pose wrists are correct |
| Ancient Aliens | face, 1 hand, body | face | ready | |
| Bad Luck Brian | face, body | face | ready | |
| Disaster Girl | face, body | face | ready | |
| Hide the Pain Harold | face, body | face | ready | **Two panels**: cropped to the bottom one. Uncropped, the face was missed and the skeleton spanned both panels |
| Laughing Leo | face, 1 hand, body | face | ready | |
| Leonardo DiCaprio Cheers | face, 1 hand, body | face | ready | |
| Oprah You Get A | face, 1 hand, body | face | ready | |
| Roll Safe | face, 1 hand, body | face | ready | Finger on the temple detected well |
| Something of a Scientist | face, body | face | ready | |
| Futurama Fry | – | – | act it out | Cartoon |
| Mocking Spongebob | – | – | act it out | Cartoon |
| Monkey Puppet | – | – | act it out | **Two panels**: cropped to the right one. Uncropped, a junk "face" was found |
| Surprised Pikachu | – | – | act it out | Cartoon |

10 of 14 are ready. The four that need act-it-out are the expected ones.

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
python scripts/download_memes.py   # one-time, 14 starter memes (~1 MB) into memes/
python -m memecam.library          # detect references for the memes
```

Both scripts skip files that already exist, so they are safe to run again. If PowerShell refuses to run `activate`, run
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
- Starter meme download script (14 Imgflip templates)
- Meme library: automatic reference extraction from images and GIFs,
  incremental rebuilds, per-meme crop and anchor settings, status table and
  annotated previews
- Unit test suite (37 tests) covering every part that does not need a camera

### Planned

| Feature | Stage |
|---|---|
| Nearest-neighbour matching with a "no match" threshold | 1 |
| Temporal smoothing so the meme doesn't flicker | 1 |
| Overlay anchored to face, hand or body, following position, scale and tilt; animated GIFs | 1 |
| Act-it-out mode: perform a meme on camera to set its reference (for cartoons and drawings) | 1 |
| Several recorded examples per meme and a trained classifier | 2 |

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
