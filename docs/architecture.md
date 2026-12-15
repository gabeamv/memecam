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
│   └── app.py                # CLI, main loop, on-screen text, input
├── scripts/
│   └── download_models.py    # fetches the .task model files
├── tests/                    # pytest: no camera or models needed
│   ├── test_app.py
│   ├── test_detector.py
│   └── test_drawing.py
├── models/                   # downloaded models (not in git)
├── docs/                     # this documentation
├── pyproject.toml            # pytest configuration
├── CLAUDE.md                 # instructions for the AI assistant
└── README.md
```

Planned additions: `memecam/gestures.py` (rules), `memecam/memes.py` (lookup),
`memes/` with `memes.json`, and stage 2 modules for recording, features and
the classifier.

## Module dependency graph

```mermaid
flowchart TD
    app[app.py<br/>main loop · CLI · HUD] --> camera[camera.py<br/>Camera]
    app --> detector[detector.py<br/>Detector · Detections]
    app --> drawing[drawing.py<br/>draw_detections]
    drawing --> detector
    detector --> mp[(MediaPipe Tasks)]
    camera --> cv[(OpenCV VideoCapture)]
    gestures[gestures.py<br/><i>planned</i>] -.-> detector
    app -.-> gestures
```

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
app**. Stage 1 rules and the stage 2 classifier both take it as input:

```
recognize(detections: Detections) -> str | None   # gesture name, planned
```

That makes the two recognizers interchangeable. They can also be tested with
hand-built `Detections` objects, with no camera or neural network involved.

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
- Builds `FaceLandmarker`, `HandLandmarker` and `PoseLandmarker` in
  `RunningMode.VIDEO`. Settings: one face, up to two hands (configurable), one
  pose; face blendshapes enabled.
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
| Landmark drawing written by hand | Teaches the landmark indexing used later by gesture rules | MediaPipe drawing utilities |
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
- Current suite: 16 tests in `tests/`, all passing.
