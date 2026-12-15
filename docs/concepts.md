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

The catch is that x and y are divided by *different* numbers. On a 1200×600
image, a step of 0.1 in x is 120 px and a step of 0.1 in y is 60 px, so
shapes in normalized space are stretched by the aspect ratio. Distances and
angles are only meaningful after multiplying x by W/H, which makes both axes
"fractions of the image height". That is why `Detections` carries
`image_size` (§2.3).

### 1.6 Blendshapes *(used; the face feature space for matching)*
Blendshapes are 52 named coefficients in [0, 1] (`jawOpen`, `eyeBlinkLeft`,
`mouthSmileRight`, `browInnerUp`, ...). They follow the facial-animation
convention popularized by ARKit, where a face is the neutral mesh plus a
weighted sum of basis deformations. For matching, they are an already
**disentangled, interpretable feature space**. They describe the *expression*
and are largely unaffected by head position, size and identity, which is
exactly what comparing a user's face with a meme's face needs. The matcher
uses 51 of them. `_neutral` is left out, because it is a catch-all "no
expression" score rather than a muscle movement.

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
feed is. When you copy a pose from a picture, you might raise the hand on the
same side of the *screen*, or the same anatomical hand as the person in it.
People do both, so neither convention is right for every attempt.

The matcher therefore makes matching **mirror-invariant** by comparing you
with each meme *and* with its mirror image, and keeping the closer of the
two. Mirroring a feature set takes two operations:
- **Negate x.** This is valid because features are centred on an origin, so
  a mirror about any vertical line becomes x → −x.
- **Swap left/right labels** with a fixed permutation:
  `mouthSmileLeft ↔ mouthSmileRight`, left shoulder ↔ right shoulder.
  Mirroring changes *which* body part sits where, not only the coordinates.

Hand points carry no left/right labels (they're numbered from thumb to
little finger), so they only flip. As a side effect, matching never uses
MediaPipe's handedness labels, so the open question above affects only what
the HUD displays.

This is the same idea as **test-time augmentation**: rather than make the
features invariant to a transformation, evaluate both versions and pool the
results (here with `min`).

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
overlay applies it again when loading the meme, so landmarks and pixels line up.

### 1.9 Domain gap: photos vs. drawings *(used; drives the act-it-out design)*
A model only works reliably on inputs that resemble its training
distribution. MediaPipe's detectors were trained on photographs of real
people. Cartoons have exaggerated proportions, no realistic skin texture and
simplified features, so they are **out of distribution**. Detection usually
fails, or produces landmarks that can't be trusted. Rather than fight that gap
(e.g. by fine-tuning on drawings), the act-it-out mode sidesteps it: the
reference for a cartoon meme is captured from the user, which keeps every
reference in the same in-distribution feature space.

**Drawing** a cartoon has the same gap: there are no landmarks in the image
to align to. It is fitted to a box instead, the image analogue of fitting a
bounding box rather than keypoints. The box comes from your face: the
midpoint of forehead and chin gives the centre, their distance the size, and
the chin→forehead line the tilt. These three values, plus uniform scale,
fully determine a similarity transform (§1.10), so the same warp and blend
code draws both kinds of meme.

**Averaging a recording.** The acted reference is the mean of about a
second's frames rather than a single snapshot. For a held pose, frame-to-frame
differences are mostly measurement noise. Averaging N independent samples
divides the noise's standard deviation by √N (the standard error of the
mean), so 25 frames are about 5× steadier than one. Two care points make the
mean valid:
- **Same thing averaged with same thing.** Hands are sorted left to right
  in each frame before averaging, so hand 0 is always the same hand.
- **Outliers dropped.** A part counts only if it was seen in at least half
  the frames.

### 1.10 Geometric transforms for the overlay *(used)*
Placing a meme on a moving face is an **image registration** problem: find
the transform that maps points in the meme to the same points on the user.
The candidate families, by degrees of freedom (DoF):

| Transform | DoF | Follows | Side effect |
|---|---|---|---|
| translation | 2 | position | — |
| **similarity** (used) | 4 | position, size, tilt | none: shapes are preserved |
| affine | 6 | + shear, unequal stretch | squashes the meme when you turn your head |
| homography | 8 | + perspective | can distort wildly when points are noisy |

More DoF fit the points better but can bend the meme into something that no
longer looks like it. The similarity transform is the most general one that
never distorts, so a turned head gives a correctly placed but un-turned meme.

**Fitting it in closed form.** Treat each 2D point as a complex number
z = x + iy. Rotating by θ and scaling by s is then multiplication by one
complex number a = s·e^{iθ}, so a similarity is simply **w = a·z + b**, linear
in the unknowns. Least squares over the point pairs gives, after centring
both sets (z_c = z − z̄, w_c = w − w̄):

  a = Σ w_c · conj(z_c) / Σ |z_c|²,  b = w̄ − a·z̄

This is the 2D case of the Umeyama / orthogonal Procrustes solution, which
in 3D needs an SVD. It returns the 2×3 matrix `[[Re a, −Im a, Re b],
[Im a, Re a, Im b]]` that `cv2.warpAffine` expects. Measured on real memes
warped by a known transform, it recovers the truth to within about 1 px.

Three further details:
- **Which points.** Only near-rigid points are used: eye corners, nose and
  chin, or the palm. A fit over every landmark would let a smile or a
  bending finger drag the meme around.
- **Reflections are impossible.** A similarity has a positive determinant,
  so it can't mirror. To draw a meme mirrored, the cutout is flipped *and*
  its points swap left/right labels, so that the transform left to fit is an
  ordinary similarity (§1.8).
- **Smoothing the transform.** Averaging two similarity matrices gives
  another one: both have the form `[[p, −q], [q, p]]` plus a translation, and
  that form survives addition and scaling. So an EMA on the matrix calms
  landmark jitter without ever producing a shear.

`cv2.warpAffine` then **resamples** the cutout into frame coordinates. For
each output pixel it applies the *inverse* transform to find where to read
in the source, and interpolates bilinearly. Inverse mapping guarantees that
every output pixel gets exactly one value; forward mapping would leave holes
and overlaps.

### 1.11 Alpha compositing *(used)*
The meme is blended with the **"over" operator**, per pixel:

  out = α · meme + (1 − α) · frame

α comes from a **feathered oval**: 1 in the middle, falling linearly to 0
over the outer 25% of the oval's radius, so the meme's face fades into yours
instead of ending at a hard edge. If the meme has its own transparency (a PNG
or GIF alpha channel), the two masks are multiplied. The mask is warped with
the same matrix as the image, so the two stay aligned.

Two implementation points:
- **One vectorized NumPy expression** over the region does the blend, with
  no per-pixel Python loop.
- **Only the covered region is touched.** The cutout's four corners are
  transformed to find the frame region it can reach, and only that region
  is warped and blended. The whole overlay costs about 1.7 ms per frame.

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

### 2.3 Feature engineering and invariance *(used, stage 1)*
For a meme to match, your pose has to be comparable with a reference
recorded at a different position, distance and image size. Raw landmarks
change with all of those. A **feature map** keeps the information that
matters (shape) and removes the **nuisance variables** that don't (position,
size). With one example per meme there is no data to *learn* invariances
from, so they are built in by hand. This is classic feature engineering,
and the job a deep network's early layers do implicitly. `features.py`
builds:
- **Face:** the 51 blendshapes, which MediaPipe already makes largely
  invariant (§1.6).
- **Hand:** 21 (x, y) points.
  - *Aspect correction:* multiply x by W/H (§1.5).
  - *Translation invariance:* subtract the wrist.
  - *Scale invariance:* divide by the wrist-to-middle-knuckle length. This
    is a palm measurement, so it hardly changes as the fingers bend, which
    makes it a stable yardstick.
- **Body:** nose, shoulders, elbows and wrists. The origin is the shoulder
  midpoint and the unit is the shoulder width, plus a per-point visibility
  mask (§2.4).

Two invariances were deliberately **not** built in:
- **Rotation** is kept, because it carries meaning: thumbs-up and
  thumbs-down are the same shape rotated 180°. A Procrustes alignment would
  remove rotation and make them identical.
- **Depth (z)** is dropped. It is estimated from a single image, which is
  noisy on photos, and noise in a feature adds to every distance.

Choosing what to be invariant to *is* the modelling decision: invariance to
something that matters destroys information, while sensitivity to something
that doesn't adds noise. Without this step, nearest-neighbour distances would
measure *where you are standing* rather than *what you are doing*.

### 2.4 Nearest-neighbour matching and one-shot learning *(used, stage 1)*
Stage 1 classifies by **1-nearest-neighbour** against a library of one
reference per meme. Every meme is its own class, and each class has exactly
one example. That makes it a **one-shot learning** setup, and it is why adding
a meme needs no training step. Design points:

- **Metric: root mean square (RMS).** Within a part, the distance is the RMS
  difference: of blendshape scores, or of point positions. RMS is Euclidean
  distance divided by √d, so it doesn't grow with the number of dimensions,
  and it reads as "typical error per value".
- **Calibrating across parts.**
  - The problem: face distances come out around 0.2 and hand distances
    around 1.0, so a raw average would let hands dominate.
  - The fix: each part's distance is divided by its **median distance
    between different memes**, measured on the library itself
    (`python -m memecam.matcher`). After this, 1.0 means "as different as two
    unrelated memes" for every part.
  - This is a form of **feature standardization**. The difference is that
    it standardizes by the spread *between classes*, rather than the spread
    of all samples.
- **Missing data.** Not every comparison has the same parts on both sides,
  and the way each case is handled matters:
  - The meme has a part and you don't: **ruled out**. Roll Safe needs the
    hand.
  - A body point hidden on either side: **ignored**. The distance is taken
    over the points visible in both, which is *marginalizing* over unknowns
    instead of treating them as different.
  - You have a face or hand and the meme doesn't: a **fixed penalty** (1.0).
    This was found by testing. Without it, the average for a face-only meme
    covers fewer terms, and a meme scored on fewer criteria wins too easily.
    It's a known pitfall whenever you compare averages computed over
    *different feature subsets*.
- **Open-set rejection.** Most frames show *no* meme. A **distance
  threshold** (default 0.8) returns "no match" rather than forcing the
  nearest meme every time. It's a starting guess, to be tuned live with the
  `m` scores panel. The detector's own noise sets a floor: a meme compared
  with its own flipped image scores 0.17–0.51.
- **Cost.** A linear scan is O(N·d) per frame. Measured: 0.4 ms for 10 memes,
  both mirror versions included. KD-trees or approximate nearest-neighbour
  indexes are only worth it at far larger N.

### 2.5 Temporal smoothing *(used, stage 1)*
Matching each frame on its own makes the result flicker, because landmark
noise alone moves distances by several hundredths. Two mechanisms:

- **Exponential moving average of each meme's distance** (α = 0.3, the
  same filter as the FPS counter, §3.4). One odd frame moves a meme's
  smoothed distance by only 30% of its deviation. A pose held for a few
  frames takes over in about 1/α ≈ 3 frames.
  - "Ruled out" enters the average as 3.0. That keeps the arithmetic finite,
    and it also caps outliers.
- **Hysteresis.** The current match is kept until another meme is closer by
  at least 0.1. Without this margin, two memes at almost the same distance
  would swap on every frame, which is the classic problem a thermostat's
  deadband also solves.

- **Dwell time (hold-to-show).** Separately from smoothing, the app shows a
  meme only once the *same* match has lasted 1.5 s. Interfaces controlled by
  where you look use the same idea, so that a glance doesn't count as a click.
  Here it means a meme you pass through on the way to another never flashes
  up, and you see your own face while you get into the pose. It is measured
  in seconds, not frames, so it behaves the same at any FPS.

Rejected: a majority vote over the last *k* matches. It needs a buffer, its
output changes in steps, and it throws away *how* close each meme was.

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
(`drawing.py`, `app.py`) and decision logic (`features.py`, `matcher.py`) are
separate modules.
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

### 3.8c Metamorphic testing on real data *(used)*
There is no labelled webcam data yet, so how can the matcher be checked on
real images? **Metamorphic testing** checks a *relation* between inputs and
outputs instead of a known correct output. The relation used: *if a meme
image is flipped horizontally and run through the whole pipeline, the matcher
must choose that same meme, flagged as mirrored.* The check covers the real
detector, the features, the mirror logic, the scaling and the comparison
together. It found the missing-part bias (§2.4), with Leo Cheers losing to a
face-only meme, which no synthetic unit test had caught. The unit tests
check the same kind of relation on made-up data: features of a moved or
shrunk hand are unchanged, and mirroring twice is the identity.

### 3.9 Real-time budget *(used)*
At 30 FPS, each frame has about 33 ms for capture, three inferences and
rendering. This shapes the decisions: 640×480 input, the lite pose model, no
per-frame copies when drawing (in-place drawing), and possible future
optimizations (e.g. running pose detection every other frame) chosen by
**measuring first**.
