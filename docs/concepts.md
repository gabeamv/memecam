# Essential Concepts

[← Back to documentation index](README.md)

This page covers the ideas the project relies on. Each section says whether the
concept is **used now** or **planned**.

---

## 1. Computer vision

### 1.1 Images as tensors *(used)*
A frame is a `uint8` tensor of shape `(H, W, C)` = `(480, 640, 3)`. OpenCV
stores the channels in **BGR** order, a historical convention. MediaPipe's
models were trained on **RGB**. Passing BGR to an RGB model does not crash, but
it shifts the input away from what the model was trained on, and accuracy
drops without any warning. This is why `Detector.detect` converts the colour
order.

### 1.2 Landmark detection as keypoint regression *(used)*
A *landmark model* outputs a fixed set of semantically defined points (e.g.
"index fingertip"). It does this by regressing coordinates or heatmaps from an
image crop. Unlike object detection, the output has a fixed size and a fixed
order, so `hand.landmarks[8]` is always the index fingertip. That makes it a
good feature space for later classification.

### 1.3 Two-stage detect-then-refine pipelines *(used)*
Each MediaPipe landmarker is a cascade:

1. **Detector.** A lightweight convolutional network runs on the whole frame
   and finds regions of interest (ROIs): a palm detector for hands, a
   BlazeFace-style detector for faces, a person detector for pose.
2. **Landmark model.** A second network runs only on the cropped, rotated
   ROI and regresses the landmarks precisely.

The face pipeline adds a third network that predicts **blendshape
coefficients** from the face landmarks.

This split puts most of the network's capacity on a small crop instead of the
full frame. That is the main reason it runs in real time on a CPU.

### 1.4 Temporal tracking via ROI propagation *(used)*
In `VIDEO` mode, the landmarks found in frame *t* are used to predict the ROI
for frame *t+1*. That lets the pipeline skip the expensive detector stage until
tracking is lost. Two requirements follow:
- Frames must be presented **in order, with strictly increasing timestamps**.
  `Detector` enforces this.
- Timestamps come from a **monotonic clock** (`time.monotonic()`). The wall
  clock (`time.time()`) can move backwards, for example during an NTP sync.

### 1.5 Normalized coordinates *(used)*
Landmark `x` and `y` lie in [0, 1], relative to the image width and height,
so they do not depend on resolution. `z` is relative depth on roughly the same
scale as `x`. Its origin depends on the model: the wrist for hands, the hip
midpoint for pose. Converting to pixels is a single affine scaling,
`p = (x·W, y·H)`. Values slightly outside [0, 1] are valid: they are points
estimated outside the frame.

### 1.6 Blendshapes *(used now; the face feature space for matching)*
Blendshapes are 52 named coefficients in [0, 1] (`jawOpen`, `eyeBlinkLeft`,
`mouthSmileRight`, `browInnerUp`, ...). They follow the facial-animation
convention popularized by ARKit, where a face is the neutral mesh plus a
weighted sum of basis deformations. For matching, they are an already
**disentangled, interpretable feature space**. They describe the *expression*
and are largely unaffected by head position, size and identity, which is
exactly what comparing a user's face with a meme's face needs.

### 1.7 Visibility and confidence *(used)*
Pose models predict all 33 joints even when some are out of frame, and they
attach a visibility score to each. Thresholding that score (0.5) is a simple
form of **confidence gating**: discard predictions the model itself thinks are
unreliable. Handedness also comes with a confidence score.

### 1.8 Mirroring and chirality *(used; open question)*
Flipping an image horizontally turns a left hand into a right hand. A model
that classifies handedness therefore depends on whether its training data was
mirrored. Whether MediaPipe's labels are correct for our mirrored frames will
be checked by experiment, and `--swap-handedness` corrects them if not.

This also affects matching. Meme images are *not* mirrored, but the webcam
feed is. When you copy a pose you see in a picture, you naturally mirror it:
you raise the hand that appears on the *same side of the screen*. In a
mirrored feed, your pose then has the same layout in image coordinates as the
meme's. So comparing in image space works without flipping, but the
handedness *labels* will disagree (the meme's "Left" is your "Right"). That is
one more reason the planned hand features ignore labels (§2.3).

### 1.8a Still images vs. video *(used)*
The library runs the landmarkers in `IMAGE` mode, the webcam in `VIDEO`
mode. Tracking (§1.4) assumes each frame follows the previous one. Applied to
a list of unrelated memes, it would start each search from the *previous*
meme's region of interest and could carry wrong guesses forward. `IMAGE` mode
runs the full detector every time: slower, but every image is processed
independently.

### 1.8b Coordinate frames and crops *(used)*
Landmarks are normalized to the image the model was *given*. For a cropped
meme, that is the crop, not the original file. The crop is therefore part of
the reference's coordinate frame: it is stored with the reference, and the
overlay will need it to map landmarks back onto meme pixels.

### 1.9 Domain gap: photos vs. drawings *(planned; drives the act-it-out design)*
A model only works reliably on inputs that resemble its training
distribution. MediaPipe's detectors were trained on photographs of real
people. Cartoons have exaggerated proportions, no realistic skin texture and
simplified features, so they are **out of distribution**. Detection usually
fails, or produces landmarks that can't be trusted. Rather than fight that gap
(e.g. by fine-tuning on drawings), the act-it-out mode sidesteps it: the
reference for a cartoon meme is captured from the user, which keeps every
reference in the same in-distribution feature space.

### 1.10 Geometric transforms for the overlay *(planned)*
Placing a meme on a moving face is an **image registration** problem: find
the transform that maps points in the meme to points on the user.
- A **similarity transform** (rotation, uniform scale, translation: 4
  degrees of freedom) is enough to follow head position, size and tilt
  without distorting the meme. Two point pairs (e.g. both eye centres)
  determine it exactly. With more pairs it is fitted by least squares
  (`cv2.estimateAffinePartial2D`).
- A full **affine** (6 DoF) or **homography** (8 DoF) could also follow head
  turn and perspective, but it shears or stretches the meme. It is a possible
  later option.
- `cv2.warpAffine` then resamples the meme into frame coordinates
  (interpolation, the inverse mapping per output pixel).
- *Acted* memes have no landmarks of their own, so there are no point pairs.
  They are fitted to the anchor's bounding box and rotated by the anchor's
  roll angle instead.

### 1.11 Alpha compositing *(planned)*
Memes with transparency (PNG, GIF) are blended with the "over" operator:
`out = α·meme + (1 − α)·frame`, applied per pixel, where α is the meme's alpha
channel scaled to [0, 1]. With NumPy this is one vectorized expression over the
region of interest, rather than a per-pixel loop.

---

## 2. Machine learning

### 2.1 Transfer of pretrained perception *(used)*
The project never trains a vision network. It uses pretrained models as
**fixed feature extractors**: pixels go in, a compact, semantically meaningful
vector comes out (63 values per hand, 52 blendshapes per face). Everything
downstream works in that low-dimensional space. This is the same idea as using
a frozen pretrained network's embeddings for a new task.

### 2.2 Quantization *(used)*
The model weights are stored as **float16**. That halves the file size and
memory traffic compared with float32, with negligible accuracy loss for
inference. Choosing the *lite* pose model is a similar trade-off between speed
and accuracy at the architecture level.

### 2.3 Feature engineering and invariance *(planned next, stage 1)*
For a meme to match, a user's pose has to be comparable with a reference
recorded at a different position, distance and image size. Raw landmarks
change with all of those, so each anchor type gets a normalized feature
vector:
- **Face:** the 52 blendshapes, which are already largely invariant (§1.6)
- **Hand and body:** landmark coordinates with
  - *translation invariance:* subtract a reference point (the wrist; the
    midpoint between the hips or shoulders)
  - *scale invariance:* divide by a reference length (e.g. wrist to middle
    knuckle; shoulder width)
  - *rotation invariance (optional):* align to a reference axis. Whether to
    do this depends on whether the tilt itself carries meaning for a meme.
  - *handedness:* mirror left hands onto right ones, so a meme matches with
    either hand

Without this step, nearest-neighbour distances would measure *where you are
standing* rather than *what you are doing*.

### 2.4 Nearest-neighbour matching and one-shot learning *(planned, stage 1)*
Stage 1 classifies by **1-nearest-neighbour** against a library of one
reference per meme. Every meme is its own class, and each class has exactly
one example. That makes it a **one-shot learning** setup, and it is why adding
a meme needs no training step.
- **Distance metric:** Euclidean or cosine distance in the normalized
  feature space. The choice and any per-feature weighting matter, because
  irrelevant dimensions add noise to every distance.
- **Comparing across anchor types:** a face distance (blendshape space) and
  a hand distance (coordinate space) have different scales. They have to be
  calibrated (e.g. by dividing by a typical distance per type) before
  "nearest overall" means anything. This is an open design question.
- **Open-set rejection:** most frames are *no* meme. A **distance
  threshold** returns "no match" rather than forcing the nearest meme every
  time.
- **Cost:** a linear scan is O(N·d) per frame. With tens of memes and
  d ≤ 99, that takes microseconds. KD-trees or approximate nearest-neighbour
  indexes are only worth it at far larger N.

### 2.5 Temporal smoothing *(planned, stage 1)*
Matching each frame separately makes the meme flicker. Options:
- **Majority vote** over a sliding window of the last *k* matches
- **Hysteresis:** require a match to persist for *n* frames before
  switching, and use a looser threshold to keep a meme than to show one
- **Exponential moving average** of the per-meme distances (the same idea as
  the FPS counter, §3.4)

### 2.6 Supervised learning on self-collected data (stage 2) *(planned)*
One reference per meme cannot capture natural variation: you never make
exactly the same face twice. Stage 2 records **several examples per meme**
(repeated act-it-out sessions) and trains a classifier over the §2.3 features.
- **Model choice:** low-dimensional tabular features and small datasets suit
  **k-NN (k > 1), logistic regression, SVMs or random forests**
  (scikit-learn). A small **MLP** (PyTorch) is the step up if those underfit.
- **Data augmentation:** mirroring, small rotations, and small amounts of
  noise added to landmarks multiply the effective number of samples.
- **Open-set recognition:** an explicit `none` class trained on neutral
  poses, and/or a **confidence threshold** on the predicted probability.

### 2.7 Evaluation pitfalls *(planned)*
- **Temporal leakage:** consecutive frames are almost identical. A random
  frame-level train/test split puts near-duplicates on both sides and inflates
  accuracy. Split by **recording session** instead (grouped
  cross-validation).
- **Class imbalance:** report per-class precision, recall and a confusion
  matrix, not only accuracy.
- **Distribution shift:** lighting, background and camera all change. Collect
  data across sessions and conditions.
- **Overfitting:** with few samples per class, prefer simple models and
  regularization, and use validation curves to check.

---

## 3. Software engineering

### 3.1 Separation of concerns and a stable interface *(used)*
Input/output (`camera.py`), perception (`detector.py`), presentation
(`drawing.py`, `app.py`) and the planned decision logic are separate modules.
`Detections` is the contract between perception and decision. It is the
**Strategy pattern**: stage 1 nearest-neighbour matching and the stage 2
classifier are two implementations of `Detections → Match | None`.

### 3.2 Resource management with context managers *(used)*
`Camera` and `Detector` implement `__enter__` and `__exit__`, so hardware
handles and native model resources are released on every exit path,
exceptions included. This is the Python form of RAII.

### 3.3 Fail fast with meaningful errors *(used)*
OpenCV returns `(False, None)` instead of raising. `Camera` turns that into a
`CameraError` right away, so the failure is reported where it happens rather
than as a confusing `NoneType` error later. A missing model gives an error
that tells you how to fix it.

### 3.4 Exponential moving average *(used)*
`FpsCounter` smooths frame time with `avg ← avg + α(dt − avg)`, using α = 0.1.
This is a first-order IIR low-pass filter. Its effective memory is about
1/α = 10 frames. One outlier frame shifts the estimate by only α of its
deviation.

### 3.5 Testability via dependency injection and duck typing *(used)*
- Clocks and timestamps are optional parameters (`tick(now=...)`,
  `detect(..., timestamp_ms=...)`), so tests control time.
- Conversion functions only need objects with the right attributes, so
  `SimpleNamespace` stands in for MediaPipe types.
- Logic is kept in pure functions; I/O stays in thin wrappers that tests skip.

### 3.6 Atomic file writes *(used)*
`download_models.py` writes to `name.part` and then calls `os.replace`, which
is atomic on one filesystem, to give it its final name. An interrupted download
can never leave a truncated file that the "skip if exists" check would
wrongly trust.

### 3.7 Operating-system file descriptors *(used)*
`sys.stderr` is a Python object wrapped around OS file descriptor 2.
Native C++ libraries write to fd 2 directly. Silencing them requires
`os.dup` (save the original), `os.dup2` (point fd 2 at the null device) and
then a restore. Replacing `sys.stderr` would not affect the C++ writes.

### 3.8 Reproducibility *(used)*
Model URLs pin version `1` instead of `latest`, so thresholds tuned in stage 1
are not invalidated by a silent model update. Model binaries are not committed
to git.

### 3.8a Incremental builds and caching negative results *(used)*
`build_library` works like `make`: a meme is re-processed only if its
*inputs* changed since its *output* was written. Here the inputs are the image
(compared by modification time) and the crop setting (stored in the output
and compared). Two details matter:
- **Negative results are cached too.** "Looked, found nothing" is saved as
  an empty reference. Without it, the absence of a file was read as "never
  processed", and every cartoon was re-detected on every build. This bug was
  found by running the build twice.
- **Outputs that can't be regenerated are never treated as a cache.** Acted
  references come from a live recording, so a build never overwrites them.

### 3.8b Separating configuration from data *(used)*
`memes.json` (human-edited settings) and `references/` (machine-generated
arrays) are kept apart. It is the same principle as keeping source and build
output apart: people edit one, the program regenerates the other, and neither
overwrites the other's work.

### 3.9 Real-time budget *(used)*
At 30 FPS, each frame has about 33 ms for capture, three inferences and
rendering. This shapes the decisions: 640×480 input, the lite pose model, no
per-frame copies when drawing (in-place drawing), and possible future
optimizations (e.g. running pose detection every other frame) chosen by
**measuring first**.
