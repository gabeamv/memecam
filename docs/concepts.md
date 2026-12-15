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

### 1.6 Blendshapes *(used now; key to stage 1)*
Blendshapes are 52 named coefficients in [0, 1] (`jawOpen`, `eyeBlinkLeft`,
`mouthSmileRight`, `browInnerUp`, ...). They follow the facial-animation
convention popularized by ARKit, where a face is the neutral mesh plus a
weighted sum of basis deformations. For gesture recognition, they are an
already **disentangled, interpretable feature space**. A rule like
`jawOpen > 0.6` replaces hand-made geometry on raw mesh points.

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

### 2.3 Rule-based classification (stage 1) *(planned next)*
A gesture rule is a hand-written decision function over features, e.g.:

```
shocked    ⇐ jawOpen > 0.6 ∧ browInnerUp > 0.4
thumbs_up  ⇐ thumb tip above thumb base ∧ other fingertips below their knuckles
```

This is essentially a manually built **decision tree**. Its strengths: no
training data, full interpretability and easy debugging. Its weaknesses: the
thresholds are brittle, it scales poorly to many gestures, and combining
features in subtle ways is hard. Stage 2 addresses those weaknesses.

### 2.4 Temporal smoothing *(planned)*
Classifying each frame separately makes the output flicker. Options:
- **Majority vote** over a sliding window of the last *k* predictions
- **Hysteresis:** require a gesture to persist for *n* frames before
  switching, and use a lower threshold to stay in a state than to enter it
- **Exponential moving average** of class scores (the same idea as the FPS
  counter, §3.4)

### 2.5 Supervised learning on self-collected data (stage 2) *(planned)*
- **Data collection:** a recording mode saves `(features, label)` pairs while
  the user holds a gesture and presses a key.
- **Feature engineering / normalization:** raw landmarks change with where you
  stand, how far you are from the camera and how your hand is turned. The
  standard fixes:
  - *Translation invariance:* subtract a reference point (the wrist, or the
    centre of the face)
  - *Scale invariance:* divide by a reference length (e.g. wrist to middle
    knuckle)
  - *Rotation invariance (optional):* align to a reference axis
  - *Handedness:* mirror left-hand samples to right (or the reverse) to share
    data between hands, which is a form of **data augmentation**
- **Model choice:** low-dimensional tabular features and small datasets suit
  **k-NN, logistic regression, SVMs or random forests** (scikit-learn). A
  small **MLP** (PyTorch) is the step up if those underfit.
- **Open-set recognition:** most frames contain *no* gesture. This needs an
  explicit `none` class and/or a **confidence threshold** on the predicted
  probability, so the classifier is not forced to pick a gesture.

### 2.6 Evaluation pitfalls *(planned)*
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
**Strategy pattern**: stage 1 rules and the stage 2 classifier are two
implementations of `Detections → gesture`.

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

### 3.9 Real-time budget *(used)*
At 30 FPS, each frame has about 33 ms for capture, three inferences and
rendering. This shapes the decisions: 640×480 input, the lite pose model, no
per-frame copies when drawing (in-place drawing), and possible future
optimizations (e.g. running pose detection every other frame) chosen by
**measuring first**.
