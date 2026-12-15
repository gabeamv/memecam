"""Act-it-out mode: record your own pose as a meme's reference.

MediaPipe can't find landmarks in cartoons, drawings or animals, so those
memes have no reference to match against. Here you perform the meme in
front of the camera instead, and *your* landmarks become its reference. That
puts every meme in the same feature space: photo memes are matched against
the photo's pose, acted memes against yours.

    python -m memecam.act                    # every meme that still needs acting
    python -m memecam.act surprised_pikachu  # specific memes (any meme, also to redo one)
    python -m memecam.act --camera 1

For each meme, its picture is shown in the corner. Get into the pose, press
SPACE, and hold it: after a 3-second countdown, 1 second of frames is
recorded and averaged. Keys: SPACE record | s skip | q quit.

Why average over a second instead of grabbing one frame? A single frame
carries that frame's landmark noise into the reference forever, and every
later match is measured against it. The mean of a second's frames (15-30,
depending on FPS) of the same held pose keeps the pose and shrinks the
noise by about 1/sqrt(N): 4-5x less.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from memecam.app import put_outlined_text
from memecam.camera import Camera
from memecam.detector import Detections, Detector, Face, Hand, Pose
from memecam.drawing import draw_detections
from memecam.library import (
    MEMES_DIR,
    Meme,
    describe_parts,
    format_table,
    is_empty,
    load_library,
    load_meme_image,
    save_acted,
)

WINDOW = "MemeCam: act it out"
COUNTDOWN_SECONDS = 3.0
RECORD_SECONDS = 1.0
MIN_FRACTION = 0.5     # a part must be seen in at least half the frames
THUMBNAIL_HEIGHT = 180
NEEDS_ACTING = ("nothing detected: act it out", "not acted yet")


# --------------------------------------------------------------------------
# Turning many frames into one reference (pure)
# --------------------------------------------------------------------------

def average_detections(samples: list[Detections], min_fraction: float = MIN_FRACTION) -> Detections | None:
    """Average a recording into one Detections; None if nothing was seen.

    Each part is kept only if it was detected in at least min_fraction of
    the frames: a hand that flickered into view for two frames is noise, not
    part of the pose. Averaging landmarks point by point is valid because
    the pose is held still, so frame-to-frame differences are mostly noise.
    """
    if not samples:
        return None
    needed = min_fraction * len(samples)

    faces = [s.face for s in samples if s.face is not None]
    face = None
    if faces and len(faces) >= needed:
        names = faces[0].blendshapes.keys()
        face = Face(
            landmarks=np.mean([f.landmarks for f in faces], axis=0),
            blendshapes={n: float(np.mean([f.blendshapes.get(n, 0.0) for f in faces])) for n in names},
        )

    # Hands: use the hand count seen most often, and only frames with that
    # count. Within each frame, sort hands left to right by wrist, so that
    # "hand 0" is the same physical hand in every frame being averaged.
    hands = []
    count, frames_with_count = Counter(len(s.hands) for s in samples).most_common(1)[0]
    if count > 0 and frames_with_count >= needed:
        frames = [sorted(s.hands, key=lambda h: h.landmarks[0, 0])
                  for s in samples if len(s.hands) == count]
        for slot in range(count):
            in_slot = [frame[slot] for frame in frames]
            hands.append(Hand(
                landmarks=np.mean([h.landmarks for h in in_slot], axis=0),
                handedness=Counter(h.handedness for h in in_slot).most_common(1)[0][0],
                score=float(np.mean([h.score for h in in_slot])),
            ))

    poses = [s.pose for s in samples if s.pose is not None]
    pose = None
    if poses and len(poses) >= needed:
        pose = Pose(
            landmarks=np.mean([p.landmarks for p in poses], axis=0),
            visibility=np.mean([p.visibility for p in poses], axis=0),
        )

    result = Detections(face=face, hands=hands, pose=pose, image_size=samples[0].image_size)
    return None if is_empty(result) else result


# --------------------------------------------------------------------------
# The recording sequence (a small state machine, driven by a clock)
# --------------------------------------------------------------------------

@dataclass
class Recorder:
    """waiting --start()--> countdown --3 s--> recording --1 s--> done

    Time comes in as an argument, so tests can drive it with fake clocks.
    """
    countdown: float = COUNTDOWN_SECONDS
    duration: float = RECORD_SECONDS
    state: str = "waiting"
    samples: list[Detections] = field(default_factory=list)
    _since: float = 0.0

    def start(self, now: float) -> None:
        if self.state == "waiting":
            self.state, self._since, self.samples = "countdown", now, []

    def update(self, now: float, detections: Detections) -> None:
        if self.state == "countdown" and now - self._since >= self.countdown:
            self.state, self._since = "recording", now
        if self.state == "recording":
            self.samples.append(detections)
            if now - self._since >= self.duration:
                self.state = "done"

    def seconds_left(self, now: float) -> float:
        total = {"countdown": self.countdown, "recording": self.duration}.get(self.state, 0.0)
        return max(total - (now - self._since), 0.0)


# --------------------------------------------------------------------------
# Camera screen
# --------------------------------------------------------------------------

def make_thumbnail(meme: Meme, height: int = THUMBNAIL_HEIGHT) -> np.ndarray | None:
    image = load_meme_image(meme.path, meme.crop) if meme.path.exists() else None
    if image is None:
        return None
    width = round(image.shape[1] * height / image.shape[0])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def paste_thumbnail(frame: np.ndarray, thumbnail: np.ndarray, margin: int = 10) -> None:
    """Top-right corner, with a white border; shrunk if the frame is narrow."""
    max_width = frame.shape[1] // 2
    if thumbnail.shape[1] > max_width:
        scale = max_width / thumbnail.shape[1]
        thumbnail = cv2.resize(thumbnail, (max_width, round(thumbnail.shape[0] * scale)))
    h, w = thumbnail.shape[:2]
    x0 = frame.shape[1] - w - margin
    cv2.rectangle(frame, (x0 - 2, margin - 2), (x0 + w + 1, margin + h + 1), (255, 255, 255), 2)
    frame[margin:margin + h, x0:x0 + w] = thumbnail


def render_act(frame: np.ndarray, detections: Detections, meme: Meme,
               thumbnail: np.ndarray | None, recorder: Recorder, now: float,
               message: str = "", position: str = "") -> None:
    draw_detections(frame, detections)
    if thumbnail is not None:
        paste_thumbnail(frame, thumbnail)
    put_outlined_text(frame, f"Act out: {meme.name} {position}", (10, 30), scale=0.8)
    if recorder.state == "waiting":
        put_outlined_text(frame, "Get into the pose, then press SPACE", (10, 60))
    elif recorder.state == "countdown":
        left = recorder.seconds_left(now)
        put_outlined_text(frame, f"Hold it... {int(np.ceil(left))}", (10, 60))
        h, w = frame.shape[:2]
        put_outlined_text(frame, str(int(np.ceil(left))), (w // 2 - 20, h // 2 + 20), scale=3.0)
    elif recorder.state == "recording":
        put_outlined_text(frame, "Recording - hold still", (10, 60))
        cv2.circle(frame, (frame.shape[1] // 2, 40), 10, (0, 0, 255), -1)
    if message:
        put_outlined_text(frame, message, (10, 90))
    put_outlined_text(frame, "SPACE record | s skip | q quit", (10, frame.shape[0] - 12), scale=0.45)


def act_out(cam: Camera, detector: Detector, memes: list[Meme]) -> list[str]:
    """Record each meme in turn. Returns the ids that were saved."""
    saved = []
    message = ""
    for i, meme in enumerate(memes):
        recorder = Recorder()
        thumbnail = make_thumbnail(meme)
        position = f"({i + 1}/{len(memes)})"
        while True:
            frame = cam.read()
            detections = detector.detect(frame)
            now = time.perf_counter()
            recorder.update(now, detections)

            if recorder.state == "done":
                reference = average_detections(recorder.samples)
                if reference is None:
                    message = "Nothing detected. Try again."
                    recorder = Recorder()
                else:
                    save_acted(MEMES_DIR, meme.id, reference)
                    saved.append(meme.id)
                    message = f"Saved {meme.name}: {describe_parts(reference)}"
                    print(f"{meme.id}: recorded {describe_parts(reference)}")
                    break

            render_act(frame, detections, meme, thumbnail, recorder, now, message, position)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return saved
            if key == ord("s"):
                message = f"Skipped {meme.name}"
                break
            if key == ord(" "):
                message = ""
                recorder.start(now)
    return saved


def choose_memes(library: list[Meme], ids: list[str]) -> list[Meme]:
    """The memes named by id (in that order), or else all that need acting."""
    if not ids:
        return [m for m in library if m.status in NEEDS_ACTING]
    by_id = {m.id: m for m in library}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise SystemExit(f"Unknown meme id(s): {', '.join(unknown)}. "
                         f"Known: {', '.join(sorted(by_id))}")
    return [by_id[i] for i in ids]


def main() -> None:
    parser = argparse.ArgumentParser(description="Record your pose as a meme's reference")
    parser.add_argument("memes", nargs="*", help="meme ids (default: every meme that needs acting)")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    args = parser.parse_args()

    memes = choose_memes(load_library(MEMES_DIR), args.memes)
    if not memes:
        print("No memes need acting. Name one to redo it, e.g.: python -m memecam.act roll_safe")
        return
    for m in memes:
        if m.source == "image" and m.reference is not None:
            print(f"Note: {m.id} has a reference from its photo; acting it replaces that.")
    print("Memes to act out: " + ", ".join(m.id for m in memes))

    print("Loading models...")
    with Detector() as detector:
        print(f"Opening camera {args.camera}...")
        with Camera(args.camera) as cam:
            saved = act_out(cam, detector, memes)
    cv2.destroyAllWindows()
    print(f"\nRecorded {len(saved)} of {len(memes)}.\n")
    print(format_table(load_library(MEMES_DIR)))


if __name__ == "__main__":
    main()
