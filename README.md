# MemeCam

Make a face, strike a pose or throw up a hand sign at your webcam, and MemeCam
shows the matching meme.

It uses [MediaPipe](https://ai.google.dev/edge/mediapipe) to find face, hand and
body landmarks in each webcam frame, turns those landmarks into a gesture, and
looks up a meme for that gesture.

Full documentation (architecture, concepts, usage, prompt log) is in
[docs/](docs/README.md).

## Status

Early development. Built in two stages:

1. **Rule-based** (in progress): hand-written rules such as "mouth wide open →
   shocked".
2. **Learned**: a small classifier trained on gestures you record yourself.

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
```

## Running

```sh
python -m memecam.app
```

Keys: `q` quit, `f` / `h` / `p` toggle the face / hand / pose overlays.
Options: `--camera N` picks another webcam, `--swap-handedness` fixes backwards
Left/Right hand labels.

## Adding memes

Memes live in `memes/`, with a JSON file mapping each gesture name to an image.
The format will be documented here once the gesture list is settled.

## Running tests

```sh
pytest
```
