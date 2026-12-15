# How It Works, Usage and Features

[← Back to documentation index](README.md)

## How it works

MemeCam is a loop that runs once per webcam frame, typically 15–30 times a
second.

```mermaid
flowchart LR
    A[Webcam] -->|BGR frame| B[Capture & mirror]
    B --> C[Landmark detection<br/>face · hands · pose]
    C -->|Detections| D[Match against<br/>meme library]
    L[(Meme library<br/>reference poses)] -.-> D
    D -->|meme + anchor| E[Warp meme onto<br/>face / hand / body]
    C -->|Detections| F[Render landmarks + HUD]
    D -->|match name, scores| F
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
3. **Match.** Your landmarks are turned into features that don't depend on
   where you are in the frame or how close you are to the camera:
   - **Face:** the blendshape scores.
   - **Hands:** points relative to the wrist, scaled by palm length.
   - **Body:** points relative to the shoulders, scaled by shoulder width.

   Each meme's reference goes through the same steps and is compared on every
   part it has, both as it is and mirrored. The nearest meme within a distance
   threshold wins; otherwise there is no match. Smoothing over recent frames
   stops the result from flickering. In stage 2, a trained classifier
   replaces this comparison.
4. **Overlay.** Once you've **held** the same match for 1.5 seconds, the
   matched meme's anchor region (its face, for every starter meme) is cut out
   and drawn over *your* face, hand or body. Until then you see your own face
   and a progress bar:
   - **Following you.** A few rigid points, such as the eye corners, nose
     and chin, are lined up between the meme and you, so the meme follows
     your position, size and head tilt without being distorted.
   - **Soft edges.** The meme fades out at the edge of an oval.
   - **Mirroring.** If you're doing the meme mirrored, it is drawn mirrored.
   - **GIFs** play animated.
5. **Render and display.** Landmarks and skeleton lines are drawn over the
   frame, along with an FPS counter, a detection summary, the current match
   and a key-help line.
   The result is shown in an OpenCV window, and key presses are handled.

### Building the meme library

Each meme needs a **reference pose**: the landmarks that represent "doing this
meme".

```mermaid
flowchart LR
    M[Meme image / GIF<br/>optionally cropped] --> Q{MediaPipe finds a<br/>face, hand or body?}
    Q -->|yes| A[Reference = meme's own landmarks<br/>source: image]
    Q -->|no: cartoon, drawing,<br/>animal, text| B[User acts it out on camera<br/>Reference = user's landmarks<br/>source: acted]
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
   - **Detection is junk:** act it out instead (below).
4. If nothing was detected (cartoons, drawings, animals), act it out.

### Acting out a meme

```sh
python -m memecam.act                     # every meme that still needs acting
python -m memecam.act surprised_pikachu   # one meme (also to redo one)
```

For each meme, its picture appears in the top-right corner:
1. Copy the expression or pose.
2. Press **SPACE**.
3. Keep holding it through the 3-second countdown and the 1-second
   recording (a red dot shows while recording).

About a second of frames is averaged into the meme's reference, the meme
switches to `"source": "acted"` in `memes.json`, and it's ready in the app.

Keys: `s` skips a meme, `q` stops. If nothing was detected (for example, you
were out of frame), it asks you to try again.

Tips:
- Exaggerate the expression a bit. The matcher compares expression scores,
  and a big, clear version is easier to repeat later.
- Only include a hand if it's part of the meme. A hand that is visible for
  most of the recording becomes *required* for the match.

Acted memes are drawn differently from photo memes. The whole picture is
centred on your face, sized to it, and tilted with your head, because a
cartoon has no landmarks to line up point by point.

`--force` re-detects every image meme, for example after a model update.

### Tuning matching

Press `m` in the app to see the three closest memes and their distances.
Distances are scaled so that **0 means identical and about 1 means "as
different as two unrelated memes"**. A meme farther than the threshold
(default 0.8) never matches.

- **The right meme is closest, but "match: none":** you're doing it, but not
  closely enough for the threshold. Raise it, e.g. `--threshold 1.0`.
- **Something matches when you're doing nothing in particular:** lower it,
  e.g. `--threshold 0.6`.
- **The wrong meme wins:** check the scores panel for which one beats it, and
  look at both memes' previews.

For reference: flipping each meme image and matching it against the library
gives distances of 0.17–0.51 to itself. That is MediaPipe's own noise on the
*same* picture, so a person copying a meme will usually land higher.

After adding many memes, re-measure how far apart memes typically are:

```sh
python -m memecam.matcher
```

It prints the median distance between different memes for each part. If
those medians have moved far from `PART_SCALES` in `memecam/matcher.py`,
update the constants.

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
| Monkey Puppet | – | – | act it out | **Two panels**: cropped to the right one (uncropped, a junk "face" was found), and below the empty caption bar |
| Surprised Pikachu | – | – | act it out | Cartoon; cropped below the empty white caption bar (the top 40% of the template) |

10 of 14 are ready from their images. The four cartoons become ready once
you run `python -m memecam.act`.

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
| `--swap-handedness` | Swap the Left/Right hand labels if they appear reversed. Matching ignores these labels, so this only changes what is displayed. |
| `--hold S` | Seconds a pose must be held before its meme appears (default `1.5`; `0` shows it at once). |
| `--threshold X` | Distance above which nothing matches (default `0.8`; lower is stricter). See [Tuning matching](#tuning-matching). |
| `--help` | List all options. |

### Controls

| Key | Action |
|---|---|
| `q` | Quit (closing the window also quits) |
| `o` | Toggle the meme overlay (on by default) |
| `f` | Toggle face landmarks |
| `h` | Toggle hand landmarks |
| `p` | Toggle pose skeleton |
| `m` | Toggle the match scores panel (off by default) |

### On-screen display

- **Top left:** smoothed frames per second, and a summary such as
  `face: yes  hands: 2  pose: yes`
- **The meme:** the matched meme's face over yours. It's drawn above the
  landmark dots; press `f`, `h` and `p` to hide the dots for a clean view.
- **Match line:** e.g. `match: Roll Safe (0.42)`, or `match: none`. While
  you're still holding the pose it reads `match: Roll Safe (0.42)  hold...`,
  with a yellow bar underneath that fills up over the hold time.
- **Scores panel** (`m`): the three closest memes with their distances. A
  meme over the threshold is marked `(over 0.80)`, and one that can't match
  at all is shown as `--  ... (can't match)`, for example a meme with a hand
  when you aren't showing one.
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
- Meme matching:
  - Position-, size- and aspect-ratio-invariant features for face, hands and
    body.
  - Mirror-invariant comparison.
  - A "no match" threshold.
  - Smoothing and hysteresis against flicker.
  - An on-screen match line and a scores panel.
  - A calibration command (`python -m memecam.matcher`).
- Meme overlay: the matched meme's face is drawn on yours, following
  position, size and tilt, with soft edges, mirroring and animated GIFs
- Hold-to-show: the meme appears only after the pose has been held for 1.5 s
  (`--hold`), with a progress bar
- Act-it-out mode (`python -m memecam.act`): record your own pose for memes
  MediaPipe can't read; acted memes are drawn fitted to your face
- Unit test suite (108 tests) covering every part that does not need a camera

### Planned

| Feature | Stage |
|---|---|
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
- **Matching not yet tested on a live person.** It has only been checked
  against flipped copies of the meme images (10 of 10 correct). The
  threshold (0.8) is a starting guess until real webcam distances are
  measured.
- **Close pair: Leo Cheers and Something of a Scientist.** Both are mainly
  a smile, and their faces are the closest of any two memes. The raised glass
  (a hand) is what tells them apart, so do Leo Cheers with a hand up.
- **Act-it-out not yet run on a live person.** The recording logic is
  tested with fake clocks and fake landmarks, and acted overlays were checked
  on photos, but the full camera flow hasn't been run yet.
- **Acted memes don't turn or deform with you.** They follow position, size
  and tilt only. A cartoon's own features (Pikachu's mouth, say) won't line
  up exactly with yours.
- **Overlay not yet seen on a live person.** It has been checked on meme
  photos: drawn onto other memes' faces, and measured against a known warp
  (within about 1 px). A webcam may show more jitter. If so,
  `TRANSFORM_SMOOTHING` in `memecam/overlay.py` trades steadiness for lag.
- **A brief loss of the match restarts the hold.** If the match drops for
  even one frame, for example when you look away, the hold starts again.
  The matcher's smoothing makes this rare, but it can happen at the edge of
  the threshold.
- **Small meme faces look soft.** Harold's and Oprah's faces are only about
  100 px in their templates, so they are scaled up a lot onto a webcam face.
- **Turning your head doesn't turn the meme.** The transform follows tilt,
  not a turn to the side (see [concepts §1.10](concepts.md)). The meme stays
  facing forward and slides along with your face.
- **Some background shows inside the oval,** for example Harold's pale
  backdrop. The oval approximates a head; it doesn't trace one.
- **Hand position relative to the face isn't compared.** Hand features
  describe the hand's *shape*, not where it is. The body features cover some
  of this, because wrists are measured relative to the shoulders, but "finger
  on the temple" vs "finger in the air" is only weakly distinguished.
