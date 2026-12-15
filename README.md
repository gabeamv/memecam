# MemeCam

Make a face, strike a pose or throw up a hand sign at your webcam, and MemeCam
puts the meme that matches it right over your face, hand or body.

It uses [MediaPipe](https://ai.google.dev/edge/mediapipe) to find face, hand and
body landmarks, both in each webcam frame and in the memes themselves. It then
shows whichever meme is closest to what you're doing. For memes MediaPipe
can't read, such as cartoons and drawings, you act the meme out once on camera
and MemeCam remembers it.

Full documentation (architecture, concepts, usage, prompt log) is in
[docs/](docs/README.md).

## Status

Early development. Built in two stages:

1. **Similarity matching** (in progress): each meme carries a reference pose,
   either detected from the image or acted out by you. The closest one is
   overlaid on you. Stage 1 is complete: photo memes work from their
   images, and cartoons work once you've acted them out.
2. **Learned matching**: a small classifier trained on several recorded
   examples per meme.

## Setup

Requires Python 3.11 or newer.

```sh
git clone https://github.com/gabeamv/memecam.git
cd memecam
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux
pip install mediapipe opencv-python numpy pytest
python scripts/download_models.py   # fetches ~17 MB of MediaPipe models into models/
python scripts/download_memes.py    # fetches 14 starter meme templates into memes/
python -m memecam.library           # finds the reference pose in each meme
```

## Running

```sh
python -m memecam.app
```

Do a meme's face or pose and hold it for 1.5 seconds (a bar fills up): that
meme's face appears over yours and follows you. `--hold 2` makes the wait
longer, and `--hold 0` removes it.

Keys: `q` quit, `o` toggles the meme, `f` / `h` / `p` toggle the face / hand
/ pose landmarks (hide them for a clean view), `m`
shows the three closest memes with their distances. Options: `--camera N`
picks another webcam, `--threshold X` makes matching stricter (lower) or
looser (higher, default 0.8), `--swap-handedness` fixes backwards Left/Right
hand labels.

## Adding memes

Put images or GIFs in `memes/`, then run:

```sh
python -m memecam.library --preview
```

MemeCam looks for a face, hands and a body in each new meme and prints what it
found. `memes/preview/` shows the landmarks drawn on each meme. Fix
multi-panel memes or the wrong body part by editing `memes/memes.json`; see
[docs/usage.md](docs/usage.md#adding-a-meme). For memes with nothing
detected, such as cartoons, act them out on camera:

```sh
python -m memecam.act
```

Copy the meme shown in the corner, press SPACE, and hold the pose through
the countdown.

## Running tests

```sh
pytest
```
