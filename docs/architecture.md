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
│   ├── features.py           # Detections -> comparable features; mirroring
│   ├── matcher.py            # nearest-meme search, smoothing; calibration CLI
│   ├── overlay.py            # warps the matched meme onto your face/hand/body
│   ├── act.py                # act-it-out: record your pose as a meme's reference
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
│   ├── test_act.py
│   ├── test_app.py
│   ├── test_detector.py
│   ├── test_drawing.py
│   ├── test_features.py
│   ├── test_library.py
│   ├── test_matcher.py
│   └── test_overlay.py
├── models/                   # downloaded models (not in git)
├── docs/                     # this documentation
├── pyproject.toml            # pytest configuration
├── CLAUDE.md                 # instructions for the AI assistant
└── README.md
```

Planned additions (names may change when built):

| Path | Responsibility |
|---|---|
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
    features[features.py<br/>extract · mirror] --> detector
    matcher[matcher.py<br/>Matcher · Match] --> features
    matcher --> library
    app --> matcher
    app --> library
    overlay[overlay.py<br/>MemeOverlay · Cutout] --> library
    overlay --> features
    overlay --> matcher
    app --> overlay
    act[act.py<br/>Recorder · average_detections] --> detector
    act --> library
    act --> camera
```

`library.py` runs the same models on meme images that `app.py` runs on webcam
frames, using `Detector(mode="image")`. `matcher.py` then compares the two
sides with the same feature code.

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
    image_size: tuple[int, int] | None = None   # (width, height) in pixels
```

`image_size` exists because landmarks are normalized separately in x and y:
on a 1200×600 meme, 0.1 in x is twice as many pixels as 0.1 in y. Features
multiply x by width/height to undo that stretch (see `features.py` below).

`Detections` is the **interface between perception and the rest of the
app**. Stage 1 nearest-neighbour matching takes it as input, and the stage 2
classifier will too:

```python
Matcher.update(detections: Detections) -> Match | None   # None = nothing close enough

@dataclass
class Match:
    meme: Meme               # includes .anchor: where to draw it
    distance: float          # smoothed, scaled: 0 = identical, ~1 = unrelated
    mirrored: bool           # you match the meme's mirror image better
```

That makes the two matchers interchangeable. They can also be tested with
hand-built `Detections` objects, with no camera or neural network involved.

### Features (`features.py`)

```python
@dataclass
class Features:
    face: np.ndarray | None          # (51,) blendshape scores, fixed order
    hands: list[np.ndarray]          # each (21, 2): wrist at origin, palm length 1
    body: np.ndarray | None          # (7, 2): nose, shoulders, elbows, wrists;
                                     #   shoulder midpoint at origin, width 1
    body_visible: np.ndarray | None  # (7,) bool: visibility >= 0.5
```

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
| `source` | `image` / `acted` | Reference detected in the meme by MediaPipe, or recorded from the user (`python -m memecam.act`) |
| `anchor` | `auto` / `face` / `hand` / `body` | Where the meme is drawn on the user. `auto` picks the first part the reference has, in the order face, hand, body |
| `crop` *(optional)* | `[left, top, right, bottom]` in [0, 1] | Use only this region, e.g. one panel of a multi-panel meme |

**`memes/references/<id>.json`** holds the generated data: `{source, crop,
face, hands, pose, image_size}`, a serialized `Detections` with coordinates
rounded to 5 decimal places. A file without the `image_size` key (the format
before step 3) counts as out of date and is redone on the next build. It is written compactly, because the face mesh alone is 1,434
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
onto the user's eyes). An `acted` reference has no such points, so the whole
meme is fitted to a box on the user's anchor: centred, sized to it, and
tilted with it.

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
  model. The app uses it at startup.
- `acted` references are never overwritten by a build, because they can't be
  regenerated from the image. A reference whose `source` doesn't match the
  entry's current `source` is ignored, so switching a meme to `acted` doesn't
  silently keep using its image reference.
- `memes.json` is validated on load: a typo such as `"anchor": "hnad"` or a
  malformed `crop` raises `ValueError` naming the meme.
- `build_library` accepts any object with a `detect(image)` method (a
  `typing.Protocol`), so tests pass in a fake detector.

### `features.py`: `extract`, `mirror`
- `extract(detections) -> Features`, built from three pure functions:
  - `face_features`: the blendshape dict as a vector in the fixed order of
    `BLENDSHAPES` (51 names; `_neutral` is left out). Missing names count as 0.
  - `hand_features`: x scaled by the aspect ratio, minus the wrist, divided
    by the wrist-to-middle-knuckle length. Returns `None` if that length is
    ~0, and such hands are dropped.
  - `body_features`: the 7 `BODY_POINTS`, centred on the shoulder midpoint and
    divided by the shoulder width. Returns `None` unless both shoulders are
    visible.
- Rotation is kept and depth (z) is dropped (see the module docstring).
- `mirror(features)`: x → −x (valid because the features are centred), then
  left/right labels swap via the permutation arrays `FACE_MIRROR` (built by
  swapping the `Left`/`Right` suffix of each blendshape name) and
  `BODY_MIRROR`.

### `matcher.py`: `Matcher`, `Match`
- Part distances (pure functions), all root-mean-square so they don't depend
  on how many values a part has:
  - `face_distance`: RMS difference of blendshape scores.
  - `hands_distance`: mean point distance under the best pairing of your
    hands to the meme's (tries every permutation; Left/Right labels are
    ignored). `None` if you show fewer hands than the meme has.
  - `body_distance`: over points visible in both; `None` if fewer than 2
    points beyond the shoulders are shared.
- `compare(reference, live)`: the mean of the part distances, each divided by
  `PART_SCALES[part]`.
  - A face or hand the meme has and you don't: `None` (ruled out).
  - A face or hand you have and the meme doesn't: counts as `EXTRA_PART`
    (1.0).
  - Body: compared only when both sides have it, otherwise skipped.
- `Matcher(memes, threshold, smoothing, switch_margin)`:
  - Precomputes each reference's features and their mirror image.
  - `distances(d)`: stateless, the raw distance per meme, taking the closer
    of plain and mirrored.
  - `update(d) -> Match | None`: EMA per meme (ruled out = `RULED_OUT`,
    3.0, which also caps outliers), then threshold and hysteresis.
  - `ranking(n)`: the n closest memes, for the HUD.
- `python -m memecam.matcher` measures the part scales on the current
  library: the median distance between different memes.

### `overlay.py`: `MemeOverlay`, `Cutout`
- **Alignment points** per anchor, as landmark indices:
  - **face** (`FACE_ALIGN`): outer and inner eye corners, cheek edges, nose
    tip, chin and forehead (9 points). Mouth corners are left out, because
    a smile would pull the overlay around.
  - **hand** (`HAND_ALIGN`): wrist, thumb base and the four knuckles. The
    palm is nearly rigid, so bending fingers doesn't move the overlay.
  - **body**: the matcher's 7 `BODY_POINTS`, masked by visibility.
- `make_cutout(meme) -> Cutout | None`, done once per meme and cached:
  1. Load every frame (`load_frames`: `cv2.imreadanimation` for GIF, APNG
     and WebP, otherwise `cv2.imread`), applying the meme's crop.
  2. Take the bounding box of the anchor's reference landmarks, grown by
     `MARGIN` (1.35 for a face, which includes the hair).
  3. Cut that box out of each frame and build an alpha mask: a feathered
     oval, multiplied by the image's own alpha channel if it has one.

  **Acted memes** get the whole (cropped) image with the oval mask and
  `points=None`. It returns `None` for a missing image or a reference
  without the anchor part.
- **Box fit for acted memes:**
  - `live_anchor_box(detections, anchor)` returns *(centre, size, angle)*:
    - **face:** the midpoint of forehead (10) and chin (152), their
      distance, and the tilt of the chin→forehead line.
    - **hand:** its bounding box, kept upright.
    - **body:** the shoulder midpoint, the shoulder width, and the shoulder
      line's slope.
  - `box_transform` builds the similarity matrix: the image centre goes to
    the anchor centre, the longer side is scaled to `ACTED_SIZE[anchor]` ×
    size (1.9 for a face), and the image is rotated by the angle.
  - `MemeOverlay.draw` uses this whenever `cutout.points is None`; the
    smoothing and compositing are shared with image memes.
- `Cutout.mirrored()`: flips the pixels and the mask, sets x → width − x,
  and permutes the points' left/right labels (`FACE_ALIGN_MIRROR`,
  `BODY_MIRROR`).
- `Cutout.frame_index(now_ms)`: which animation frame to show, looping over
  the frame durations.
- Geometry, all pure functions:
  - `fit_similarity(src, dst)`: the least-squares similarity as a 2×3
    matrix. Closed form via complex numbers, no SVD; see
    [concepts §1.10](concepts.md).
  - `feathered_oval(h, w)`: the alpha mask.
  - `expand_box`: grows a bounding box and clips it to the image.
  - `composite(frame, image, alpha, M)`: transforms the cutout's corners
    to find the frame region it can cover, then warps the image and mask
    *only into that region* and blends `α·meme + (1−α)·frame` in place.
- `MemeOverlay.draw(frame, detections, match, now_ms)`, once per frame:
  1. Get the cached cutout for `(meme, mirrored)`.
  2. Find your matching points (`live_points`; with two hands up, the hand
     shaped most like the meme's is used).
  3. Fit the transform, and drop it if its scale is implausible.
  4. Smooth it with an EMA (`TRANSFORM_SMOOTHING` = 0.5), restarting when
     the meme or its mirroring changes.
  5. Composite.
- **Cost:** 1.7 ms per frame for a face overlay.

### `act.py`: act-it-out mode
- `python -m memecam.act [ids...] [--camera N]`: with no ids, every meme
  whose status is "nothing detected: act it out" or "not acted yet". Naming
  an id redoes it, and acting a photo meme replaces its photo reference
  (with a note printed).
- **Screen:** the webcam with landmarks, and the meme's (cropped) picture in
  the top-right corner to copy. SPACE starts the recording, `s` skips the
  meme, `q` quits.
- `Recorder`: a clock-driven state machine, waiting → countdown (3 s) →
  recording (1 s, every frame's `Detections` kept) → done. A second SPACE
  during a recording is ignored. Time is passed in, so tests drive it with
  fake clocks.
- `average_detections(samples)` turns the recording into one reference:
  - A part is kept only if it was seen in at least half the frames.
  - Face: landmarks and blendshapes are averaged.
  - Hands: the most common hand count is used, only frames with that count
    are averaged, and the hands in each frame are sorted by wrist x so the
    same physical hand is averaged with itself.
  - Pose: landmarks and visibility are averaged.
  - Nothing seen gives `None`, and the screen asks you to try again.
- `library.save_acted(memes_dir, id, detections)`: writes the reference with
  `source: acted` and switches the meme's `source` in `memes.json`, so the
  next build leaves it alone and the app treats it as ready.

### `app.py`
- `parse_args()`: `--camera`, `--swap-handedness` and `--threshold`
- `main()`: loads the library and builds a `Matcher` over the ready memes,
  loads the models, *then* opens the camera (with a progress message before
  each step), then calls `run_loop()`
- `run_loop()`: read, detect, `matcher.update()`, `render()`, `imshow`,
  `waitKey`; exits on `q` or when the window is closed
- `Overlays`: toggle state, with a key-to-attribute map (`o` the meme, `m`
  the scores panel)
- `HoldTimer(seconds).update(match, now) -> progress in [0, 1]`: restarts
  whenever the matched meme changes or the match is lost (a mirror flip of
  the same meme doesn't count). `render(..., hold=)` draws the meme only at
  1.0; below that it draws a progress bar (`draw_hold_bar`) and adds
  `hold...` to the match line. `--hold` sets the time (default
  `HOLD_SECONDS` = 1.5)
- `render(..., meme_overlay)`: draws in layers, bottom to top: landmarks,
  then the meme, then the text. The meme goes over the dots so they don't
  speckle it
- `match_text()` and `ranking_lines()`: the HUD's match line and scores panel
  as plain strings, so they are testable without drawing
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
    participant X as Matcher
    participant R as render
    participant O as MemeOverlay
    L->>C: read()
    C-->>L: frame (BGR, mirrored)
    L->>D: detect(frame)
    D->>M: face.detect_for_video(img, ts)
    D->>M: hands.detect_for_video(img, ts)
    D->>M: pose.detect_for_video(img, ts)
    D-->>L: Detections
    L->>X: update(detections)
    X-->>L: Match | None (~0.4 ms for 10 memes)
    L->>R: render(frame, detections, overlays, fps, match, ranking)
    R->>R: draw landmarks
    R->>O: draw(frame, detections, match)
    O-->>R: meme warped in place (~1.7 ms)
    R->>R: draw HUD text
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
| Match against references taken from the memes, not named gestures | Adding a meme takes only a file, with no gesture vocabulary or hand-written rules to maintain; the matching is one similarity method | Hand-written rules per gesture plus a JSON gesture-to-meme map (the original plan) |
| Face features = blendshapes; hand and body = normalized 2D points | Blendshapes are already pose- and identity-normalized by MediaPipe. For hands and bodies there is no such score, so translation and scale are removed by hand | Raw face mesh (478 points, sensitive to head angle and face shape) |
| Rotation kept, depth dropped | Thumbs-up and thumbs-down differ only by rotation; z is a single-image estimate, noisy on photos | Procrustes alignment (removes rotation); 3D features |
| Image size stored in `Detections` | Normalized x and y have different units on non-square images; 13 of the 14 starter memes aren't square | Assuming square images (stretches shapes by up to 2×) |
| Compare against the meme *and* its mirror image, keep the closer | Webcam frames are mirrored and memes aren't; which side someone uses is arbitrary. This also makes matching independent of the unverified handedness labels | Fixing one convention (wrong for half of all attempts) |
| All parts the meme has, averaged after scaling | Roll Safe is a face *and* a raised hand; comparing only the anchor part would ignore the hand | One part per meme (its anchor) |
| Per-part scale = median distance between different memes | Puts face, hand and body distances in one unit ("1 ≈ unrelated") using the data instead of guessing; re-measurable with `python -m memecam.matcher` | Equal weights (face distances are ~5× smaller than hand ones, so faces would be ignored); learned weights (stage 2) |
| Extra face/hand on your side = 1.0 penalty | Found by testing: Leo Cheers (face + hand) lost to a face-only meme, because that meme was never compared on the raised hand | Ignoring extra parts (biased toward memes with fewer parts); vetoing (a stray hand in view would rule out every face meme) |
| Missing body points = unknown, not different | Memes are cropped at the chest and webcams cut off elbows; treating hidden points as different would punish framing, not pose | Comparing all 7 points regardless of visibility |
| EMA smoothing + hysteresis margin | EMA removes single-frame noise; the margin stops flicker between two memes at nearly the same distance | Majority vote over a window (needs a window buffer; reacts in steps); no smoothing (flickers) |
| "Act it out" fallback for unreadable memes | MediaPipe is trained on photos of real people and usually fails on cartoons. Recording the user's own landmarks gives *any* meme a reference in the same feature space | Image-embedding similarity (e.g. CLIP): captures broad meaning, not precise expression or hand shape, and is far heavier to run |
| Overlay on the anchor, not beside the feed | The user asked for a filter-style effect | Side-by-side panel |
| Overlay a cutout of the meme's anchor region, not the whole picture | The whole meme aligned on your face would cover most of the frame (and you); the cutout puts *the meme's face on yours* | Whole image (a "portal" effect, possibly an option later) |
| Similarity transform (4 DoF) | Follows position, size and tilt without distorting the meme | Full affine (6 DoF) or homography (8 DoF): follows a head turn only by shearing the meme, which looks broken |
| Closed-form complex least squares for the fit | Exact, 6 lines, no iterations; easy to explain | `cv2.estimateAffinePartial2D` (RANSAC, meant for outlier-heavy matches; our point pairs are known correspondences) |
| Align on rigid points (eye corners, nose, chin; palm) | Expression and finger movement shouldn't drag the meme around | All 478 face points (the mouth and brows would pull the fit as you change expression) |
| Mirrored match → flip the cutout *and* swap point labels | A similarity can't reflect (tested): fitting un-swapped points to a mirrored face gives a squashed, wrong transform | Drawing unflipped (meme faces the wrong way) |
| Feathered oval mask | The meme's face blends into yours instead of looking like a pasted rectangle | Hard-edged box; segmentation of the meme's face (an extra model) |
| EMA on the transform matrix | Calms landmark jitter. Averaging similarity matrices keeps them similarity matrices (both have the form `[[p, −q], [q, p]]`) | Smoothing the landmarks (more values, same effect) |
| Warp only the covered region | `warpAffine` over the whole frame would waste work for a meme covering a fraction of it | Full-frame warp |
| Act-it-out records 1 s and averages it | One frame's landmark noise would be stored in the reference forever. The mean of N frames of a held pose cuts that noise by about 1/√N | A single snapshot; the median (more robust to outliers, but a held pose has few) |
| A part is kept only if seen in ≥ 50% of recorded frames | A hand that drifts into view for two frames would otherwise become *required* for the meme (a missing hand rules a meme out) | Keeping every part ever seen |
| Acted memes fitted to a box: forehead–chin centre, size and tilt | A cartoon has no landmarks to align to, but your face still gives a position, size and roll angle. The meme is drawn 1.9× forehead–chin so a hairless cartoon head covers yours | Aligning to landmarks you recorded (those are *your* face, not the cartoon's, so it would place nothing) |
| Caption bars cropped off Pikachu and Monkey Puppet | Imgflip templates leave empty white space for meme text. Found when drawing acted memes, where the white block was overlaid too | Automatic trimming (would shift the coordinates of photo references, and they would need re-detecting) |
| Hold-to-show timer (1.5 s) in the app, not in the matcher | Asked for by the user: the meme appeared too early. Kept separate from matching because it is a display policy: the matcher still answers "which meme" every frame, and the timer answers "show it yet?". Stage 2's classifier will plug into the same timer | Raising the matcher's smoothing (slows every switch, not just the first appearance); a frame count (depends on FPS) |
| Meme drawn above the landmarks, below the text | Dots on the meme look like noise; the HUD must stay readable | — |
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
- Feature tests check the promised invariances directly. Moving or shrinking
  a hand changes nothing, and a wide image with the aspect ratio corrected
  equals the square original. Rotating a hand *does* change its features,
  and mirroring twice gives back the original. Mirroring the features of a
  pose equals the features of the mirrored image, with MediaPipe's left/right
  labels swapped as they would be.
- Matcher tests use made-up memes (smile, shock, a one-sided smirk) and
  cover:
  - nearest pick and mirrored matching;
  - the threshold, and no person in view;
  - hand pairing in any order, and a missing hand ruling a meme out;
  - the extra-hand penalty, and hidden body points being ignored;
  - a single odd frame not changing the match, a held new pose taking over,
    and no flicker on a near tie.
- **Real-data check (manual, not in `tests/` because it needs the models and
  meme images):** each meme image is flipped horizontally, run through
  MediaPipe, and given to the matcher as if it were the webcam. Every meme
  should pick itself, flagged `mirrored`. The result is 10 of 10, at
  distances 0.17–0.51, the detector's own noise. This check is what found the
  extra-part bias.
- Overlay tests check the geometry against known answers:
  - `fit_similarity` recovers a known transform exactly, stays close under
    noise, and returns None for degenerate input. It also *cannot* fit a
    reflection, which is why mirroring swaps labels.
  - The oval is solid in the middle and clear at the corners.
  - Compositing pastes at the transformed spot, respects alpha, and copes
    with a meme partly or fully off-frame.
  - GIF frames and durations survive a write/read round trip, with the
    crop applied.
  - Mirroring a cutout twice gives it back.
  - End to end: a synthetic meme (a red square in the middle of its
    "face") lands on the right pixel when your face is the meme's face
    moved by a known transform. Nothing is drawn with no match or no face
    in view. Smoothing moves halfway on a jump.
  - Acted memes: `live_anchor_box` reads the centre, size and tilt of a
    synthetic tilted face exactly; `box_transform` centres, scales and
    rotates as specified; an acted meme's centre lands on your face's
    centre; mirroring works without points.
- Act-it-out tests:
  - averaging, and dropping a part seen in too few frames;
  - the hand count and left-to-right hand matching;
  - nothing seen gives `None`;
  - the recorder's timeline under a fake clock, and SPACE during a
    recording being ignored;
  - choosing memes (default list, named order, unknown ids);
  - `save_acted` switching the meme to acted and making it ready.
- **Acted overlay visual check (manual):**
  - Each cartoon was made "acted" in memory, using a photo meme's
    detections, and drawn onto that photo, one of them rotated 20°.
  - Placement, size and tilt were right.
  - It also showed Imgflip's white caption bars being drawn along with the
    meme, which led to cropping them off.
- **Overlay real-data checks (manual):**
  - **Contact sheet:** memes drawn onto *other* meme photos' faces, plain
    and mirrored, then inspected visually. All aligned, and mirroring moves
    Roll Safe's finger to the other temple.
  - **Known warp:** each meme image is warped by a known similarity
    (rotation 15°, scale 0.8), MediaPipe is run on it, and the fitted
    transform is compared with the truth. For 8 memes the mean error is
    0.3–1.1 px (at most 1.1% of the face width) and the angle is within
    0.7°. For Harold and Oprah, whose faces are small, the shrunken face
    wasn't detected at all.
- Hold-timer tests use an injected clock:
  - nothing at 0 s, half at 0.75 s, shown at 1.5 s and after;
  - restarts on a new meme or a lost match, but not on a mirror flip;
  - zero hold shows at once;
  - `render` asks the overlay to draw only once the hold is complete,
    checked with a recording stand-in for `MemeOverlay`.
- Current suite: 108 tests in `tests/`, all passing. Floating-point
  comparisons use `atol=1e-5`, because landmarks are float32.
