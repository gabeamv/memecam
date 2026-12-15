# System Architecture

[← Back to documentation index](README.md)

## Repository layout

```
memecam/
├── memecam/                  # application package
│   ├── __init__.py
│   ├── camera.py             # webcam I/O
│   ├── detector.py           # MediaPipe wrapper; defines Detections
│   ├── drawing.py            # renders Detections onto a frame
│   ├── library.py            # meme library: settings, references, build CLI
│   └── app.py                # CLI, main loop, on-screen text, input
├── scripts/
│   ├── download_models.py    # fetches the .task model files
│   └── download_memes.py     # fetches 14 starter meme templates
├── memes/
│   ├── *.jpg / *.png / ...   # meme images (not in git)
│   ├── memes.json            # library settings, hand-editable (in git)
│   ├── references/<id>.json  # generated reference landmarks (in git)
│   └── preview/              # annotated images from --preview (not in git)
├── tests/                    # pytest: no camera or models needed
│   ├── test_app.py
│   ├── test_detector.py
│   ├── test_drawing.py
│   └── test_library.py
├── models/                   # downloaded models (not in git)
├── docs/                     # this documentation
├── pyproject.toml            # pytest configuration
├── CLAUDE.md                 # instructions for the AI assistant
└── README.md
```

Planned additions (names may change when built):

| Path | Responsibility |
|---|---|
| `memecam/features.py` | `Detections` to normalized feature vectors per anchor type |
| `memecam/matcher.py` | Nearest-neighbour matching, "no match" threshold, temporal smoothing |
| `memecam/overlay.py` | Warp and alpha-blend the meme onto its anchor; GIF frame timing |
| act-it-out mode | Capture the user's landmarks as a meme's reference (likely a mode of `app.py`) |
| stage 2 | Multi-example recording, classifier training and evaluation |

## Module dependency graph

```mermaid
flowchart TD
    app[app.py<br/>main loop · CLI · HUD] --> camera[camera.py<br/>Camera]
    app --> detector[detector.py<br/>Detector · Detections]
    app --> drawing[drawing.py<br/>draw_detections]
    drawing --> detector
    detector --> mp[(MediaPipe Tasks)]
    camera --> cv[(OpenCV VideoCapture)]
    library[library.py<br/>Meme · build_library] --> detector
    library --> drawing
    features[features.py<br/><i>planned</i>] -.-> detector
    matcher[matcher.py<br/><i>planned</i>] -.-> features
    matcher -.-> library
    overlay[overlay.py<br/><i>planned</i>] -.-> library
    app -.-> matcher
    app -.-> library
    app -.-> overlay
```

`library.py` runs the same models on meme images that `app.py` runs on webcam
frames, using `Detector(mode="image")`.

Dependencies only point one way, and **only `detector.py` imports
MediaPipe**. All other modules work with the `Detections` type.

## Core data types (`detector.py`)

```python
@dataclass
class Face:
    landmarks: np.ndarray            # (478, 3) normalized x, y, z
    blendshapes: dict[str, float]    # 52 coefficients in [0, 1]

@dataclass
class Hand:
    landmarks: np.ndarray            # (21, 3)
    handedness: str                  # "Left" | "Right"
    score: float                     # handedness confidence

@dataclass
class Pose:
    landmarks: np.ndarray            # (33, 3)
    visibility: np.ndarray           # (33,) in [0, 1]

@dataclass
class Detections:                    # everything found in one frame
    face: Face | None = None
    hands: list[Hand] = field(default_factory=list)
    pose: Pose | None = None
```

`Detections` is the **interface between perception and the rest of the
app**. Stage 1 nearest-neighbour matching and the stage 2 classifier both take
it as input. The planned interface:

```python
match(detections: Detections) -> Match | None      # None = nothing close enough

@dataclass
class Match:                 # planned
    meme_id: str
    anchor: str              # "face" | "hand" | "body": where to draw it
    distance: float          # or a probability, in stage 2
```

That makes the two matchers interchangeable. They can also be tested with
hand-built `Detections` objects, with no camera or neural network involved.

### Library data (`library.py`)

The library keeps **settings** and **data** in separate files:

**`memes/memes.json`** holds the settings, one entry per meme, meant to be
edited by hand:

```json
"hide_the_pain_harold": {
  "name": "Hide The Pain Harold",
  "file": "hide_the_pain_harold.jpg",
  "source": "image",
  "anchor": "auto",
  "crop": [0, 0.5, 1, 1]
}
```

| Field | Values | Meaning |
|---|---|---|
| `source` | `image` / `acted` | Reference detected in the meme by MediaPipe, or recorded from the user (act-it-out, planned) |
| `anchor` | `auto` / `face` / `hand` / `body` | Where the meme is drawn on the user. `auto` picks the first part the reference has, in the order face, hand, body |
| `crop` *(optional)* | `[left, top, right, bottom]` in [0, 1] | Use only this region, e.g. one panel of a multi-panel meme |

**`memes/references/<id>.json`** holds the generated data: `{source, crop,
face, hands, pose}`, a serialized `Detections` with coordinates rounded to 5
decimal places. It is written compactly, because the face mesh alone is 1,434
numbers.

At load time each entry becomes a `Meme`:

```python
@dataclass
class Meme:
    id: str; name: str; path: Path
    source: str                   # "image" | "acted"
    anchor_setting: str           # "auto" | "face" | "hand" | "body"
    reference: Detections | None  # None: not detected / not acted yet
    crop: Crop | None
    anchor -> str | None          # resolved anchor (property)
    status -> str                 # "ready", "missing file", "nothing detected: act it out", ...
```

A reference is an ordinary `Detections`, so the matcher can compare the user
and a meme with the same code. The overlay is where `image` and `acted`
references differ. An `image` reference has known landmark positions in the
meme's own pixels, so it can be aligned point to point (e.g. the meme's eyes
onto the user's eyes). An `acted` reference has no such points, so the meme
is fitted to the anchor's bounding box and tilt.

## Components

### `camera.py`: `Camera`
- Wraps `cv2.VideoCapture` and is used as a context manager
  (`with Camera() as cam:`), so the device is released even if an exception is
  raised.
- Requests a resolution (default 640×480) and reads back what the device
  actually agreed to.
- `read()` returns a mirrored BGR frame, or raises `CameraError`. OpenCV's own
  convention is to return `(False, None)` silently.
- The backend can be chosen. The default is `CAP_DSHOW` on Windows and
  `CAP_ANY` elsewhere.
- `python -m memecam.camera` shows a raw preview for checking the hardware.

### `detector.py`: `Detector`
- Builds `FaceLandmarker`, `HandLandmarker` and `PoseLandmarker`. Settings:
  one face, up to two hands (configurable), one pose; face blendshapes
  enabled.
- `mode="video"` (default, webcam): `RunningMode.VIDEO`, tracking between
  frames. `mode="image"` (memes): `RunningMode.IMAGE`, where every image is
  searched from scratch, because tracking across unrelated pictures would
  carry stale guesses over. `_run()` sends each call to `detect_for_video` or
  `detect` accordingly.
- `detect(frame_bgr, timestamp_ms=None) -> Detections`
  - The timestamp defaults to `time.monotonic()` in ms and is forced to
    increase strictly (`max(ts, last + 1)`), which VIDEO mode requires.
  - Converts BGR to RGB, wraps the frame in `mp.Image` and runs the three
    models one after another.
- Conversion helpers (`landmarks_to_array`, `blendshapes_to_dict`,
  `flip_handedness`) are pure functions and are unit-tested with
  `SimpleNamespace` stand-ins.
- Model loading, a warm-up inference on a blank frame, and `close()` all run
  inside `silence_native_stderr()`. That function redirects file descriptor 2
  to the null device to suppress about 76 lines of C++ log output. Pass
  `quiet=False` to see the logs.
- A missing model file raises `FileNotFoundError` with the command that fixes
  it.

### `drawing.py`
- `to_pixels(landmarks, w, h)` converts normalized landmarks to pixel
  coordinates with one broadcast multiply: `landmarks[:, :2] * [w, h]`.
- `HAND_CONNECTIONS` and `POSE_CONNECTIONS` are lists of landmark index pairs
  that define the skeleton edges.
- Pose landmarks 0–10 (the coarse face) are not drawn, because the face model
  is more detailed. Pose points and edges with visibility < 0.5 are skipped.
- All functions draw **in place**. Draw order is pose, then face, then hands.

### `library.py`: `Meme`, `build_library`, `load_library`
- `python -m memecam.library [--force] [--preview]`:
  1. **Sync:** every image in `memes/` without an entry gets a default one
     (name from the file name, `source: image`, `anchor: auto`). Entries are
     never deleted automatically; one whose image is gone shows as
     "missing file".
  2. **Detect:** for each `image` meme that is new, edited (image newer than
     its reference), or whose `crop` changed, it loads the image (`cv2.imread`;
     the first frame for GIFs), crops it, runs `Detector(mode="image")`, and
     saves the reference. A result with **nothing detected is saved as an
     empty reference**, so undetectable memes aren't processed again on every
     build.
  3. **Report:** a table of source, resolved anchor, parts found and status.
     `--preview` writes each meme with its reference drawn on it to
     `memes/preview/`.
- `load_library()` reads the settings and references without running any
  model. The app will use it at startup.
- `acted` references are never overwritten by a build, because they can't be
  regenerated from the image. A reference whose `source` doesn't match the
  entry's current `source` is ignored, so switching a meme to `acted` doesn't
  silently keep using its image reference.
- `memes.json` is validated on load: a typo such as `"anchor": "hnad"` or a
  malformed `crop` raises `ValueError` naming the meme.
- `build_library` accepts any object with a `detect(image)` method (a
  `typing.Protocol`), so tests pass in a fake detector.

### `app.py`
- `parse_args()`: `--camera` and `--swap-handedness`
- `main()`: loads the models, *then* opens the camera (with a progress message
  before each step), then calls `run_loop()`
- `run_loop()`: read, detect, `render()`, `imshow`, `waitKey`; exits on `q` or
  when the window is closed
- `Overlays`: toggle state, with a key-to-attribute map
- `FpsCounter`: exponential moving average of frame time; takes an injectable
  clock for testing
- `put_outlined_text()`: readable text drawn as 8 one-pixel-offset black
  copies under a white copy

## Per-frame sequence

```mermaid
sequenceDiagram
    participant L as run_loop
    participant C as Camera
    participant D as Detector
    participant M as MediaPipe
    participant R as render
    L->>C: read()
    C-->>L: frame (BGR, mirrored)
    L->>D: detect(frame)
    D->>M: face.detect_for_video(img, ts)
    D->>M: hands.detect_for_video(img, ts)
    D->>M: pose.detect_for_video(img, ts)
    D-->>L: Detections
    L->>R: render(frame, detections, overlays, fps)
    L->>L: imshow + waitKey → handle key
```

## Design decisions

| Decision | Rationale | Alternatives considered |
|---|---|---|
| `VIDEO` running mode | Synchronous and easy to follow; tracks landmarks between frames, so it is faster than `IMAGE` mode | `IMAGE` (no tracking); `LIVE_STREAM` (asynchronous callbacks, threading complexity) |
| One `Detections` type as the perception boundary | Separates the ML library from application logic; makes stage 1 and stage 2 interchangeable; testable without hardware | Passing raw MediaPipe results around |
| Models load before the camera opens | Camera light isn't on during loading; if startup stalls, the messages show which step is slow | Opening both in one `with` (made a camera hang look like a model-loading hang) |
| DirectShow backend on Windows | MSMF did not open the camera within 45 s on the development machine (5 video devices, including virtual cameras); DSHOW opened it in 0.5 s | MSMF (OpenCV's default) |
| Silencing stderr at the file-descriptor level | MediaPipe's C++ logging ignores Python logging and the `GLOG_minloglevel` / `TF_CPP_MIN_LOG_LEVEL` settings (tested) | Environment variables; replacing `sys.stderr` (does not affect C++ writes) |
| Warm-up inference at load time | Keeps the slow first inference and a one-time warning out of the live loop | None |
| Landmark drawing written by hand | Teaches the landmark indexing used later for features and overlay alignment | MediaPipe drawing utilities |
| Settings (`memes.json`) separate from generated data (`references/`) | Hand edits stay readable and never get mixed into thousands of landmark numbers; each meme's data diffs on its own | One combined JSON file |
| Empty reference saved when nothing is detected | Remembers that the meme was already processed, like a cache entry for a negative result, so cartoons aren't re-detected on every build | No file (caused re-detection on every run; found when testing) |
| `crop` setting | Two of the 14 starter memes turned out to be two-panel images. Detection merged the panels (a pose skeleton spanning both) or found junk. Cropping to one panel fixed Harold; Monkey Puppet then correctly showed "nothing detected" | Automatic panel splitting (unreliable on irregular layouts) |
| `anchor: auto` = face, then hand, then body | Most memes are about a face; photo memes usually include a face even when they also show a hand or body | Always asking the user; choosing the largest part |
| GIFs read with OpenCV (`cv2.imread`, first frame) | Checked: the installed OpenCV reads GIFs and provides `cv2.imreadanimation` for animation | Pillow (extra dependency) |
| *(planned)* Match against references taken from the memes, not named gestures | Adding a meme takes only a file, with no gesture vocabulary or hand-written rules to maintain; the matching is one similarity method | Hand-written rules per gesture plus a JSON gesture-to-meme map (the original plan) |
| *(planned)* "Act it out" fallback for unreadable memes | MediaPipe is trained on photos of real people and usually fails on cartoons. Recording the user's own landmarks gives *any* meme a reference in the same feature space | Image-embedding similarity (e.g. CLIP): captures broad meaning, not precise expression or hand shape, and is far heavier to run |
| *(planned)* Overlay on the anchor, not beside the feed | The user asked for a filter-style effect | Side-by-side panel |
| Handedness swap as a flag, default off | The correct direction for mirrored input is not yet verified; a flag avoids hard-coding a guess | Always flipping |
| 640×480 capture | MediaPipe shrinks inputs internally; larger frames only add copy and convert cost | 720p / 1080p |

## Testing strategy

- **Rule:** no test needs a camera, a display or a model file.
- Pure functions are tested directly. MediaPipe result objects are replaced
  with `SimpleNamespace` (duck typing).
- Rendering is tested by checking whether pixels changed on a blank frame. A
  manual visual check (rendering to a PNG) caught a text-outline misalignment
  that the automated tests could not detect.
- Timing code takes an injected clock (`FpsCounter.tick(now=...)`), so tests
  are deterministic.
- Library tests use a `FakeDetector` that returns canned `Detections` keyed
  by image width, and tiny images written into pytest's `tmp_path`. They cover
  the JSON round trip, anchor resolution, status, config sync and validation,
  incremental rebuilds (including after `os.utime` and crop edits),
  remembering "nothing found", and protecting acted references.
- Library previews (`--preview`) are the visual check for real memes. They
  revealed the two-panel problem, which no automated test could have caught.
- Current suite: 37 tests in `tests/`, all passing.
