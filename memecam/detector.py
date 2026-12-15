"""Run MediaPipe's face, hand and pose models on webcam frames.

This is the only module that talks to MediaPipe. Everything else in MemeCam
works with the plain `Detections` dataclass defined here, which holds NumPy
arrays. The matcher (stage 1) and the classifier (stage 2) both read
Detections, so they never need to know MediaPipe exists. That also makes them
easy to test: build a Detections by hand, no camera or model required.

Coordinates: landmark x and y are *normalized*: 0.0 is the left/top edge of
the frame and 1.0 the right/bottom edge, whatever the resolution. z is depth
(smaller = closer to the camera), on roughly the same scale as x.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


# --------------------------------------------------------------------------
# Result types: what the rest of the app sees
# --------------------------------------------------------------------------

@dataclass
class Face:
    landmarks: np.ndarray            # (478, 3) x, y, z
    blendshapes: dict[str, float]    # e.g. {"jawOpen": 0.82, "mouthSmileLeft": 0.1, ...}


@dataclass
class Hand:
    landmarks: np.ndarray  # (21, 3) x, y, z. 0 = wrist, 4 = thumb tip, 8 = index tip, ...
    handedness: str        # "Left" or "Right"
    score: float           # model's confidence in the handedness label, 0-1


@dataclass
class Pose:
    landmarks: np.ndarray   # (33, 3) x, y, z. 0 = nose, 11/12 = shoulders, 15/16 = wrists, ...
    visibility: np.ndarray  # (33,) 0-1, how likely each point is actually in view


@dataclass
class Detections:
    """Everything detected in one frame. Missing parts are None / empty."""
    face: Face | None = None
    hands: list[Hand] = field(default_factory=list)
    pose: Pose | None = None
    # (width, height) in pixels of the image the landmarks were found in.
    # Needed to undo normalization: on a 1200x600 image, 0.1 in x is twice
    # as many pixels as 0.1 in y, so shapes are stretched until corrected.
    image_size: tuple[int, int] | None = None


# --------------------------------------------------------------------------
# Converting MediaPipe results to our types (pure functions, easy to test)
# --------------------------------------------------------------------------

def landmarks_to_array(landmarks) -> np.ndarray:
    """MediaPipe landmark list -> (N, 3) float32 array of x, y, z."""
    return np.array([(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float32)


def blendshapes_to_dict(categories) -> dict[str, float]:
    return {c.category_name: float(c.score) for c in categories}


def flip_handedness(label: str) -> str:
    return {"Left": "Right", "Right": "Left"}.get(label, label)


@contextlib.contextmanager
def silence_native_stderr():
    """Hide output that C/C++ code writes to stderr inside this block.

    MediaPipe's C++ core prints dozens of INFO/WARNING lines while loading
    models, and ignores Python's logging settings and the usual GLOG / TF env
    vars. Replacing sys.stderr wouldn't help either: C++ writes straight to
    file descriptor 2, the OS-level stderr. So we point fd 2 at the null
    device for the duration, then put the original back.

    Python exceptions are unaffected: they carry their message with them and
    are printed after the block exits.
    """
    sys.stderr.flush()
    saved_fd = os.dup(2)  # keep a copy of the real stderr
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)  # fd 2 now points at the null device
            yield
    finally:
        os.dup2(saved_fd, 2)  # restore the real stderr
        os.close(saved_fd)


# --------------------------------------------------------------------------
# The detector
# --------------------------------------------------------------------------

class Detector:
    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        max_hands: int = 2,
        swap_handedness: bool = False,
        quiet: bool = True,
        mode: str = "video",
    ) -> None:
        """
        swap_handedness: flip MediaPipe's "Left"/"Right" hand labels. Whether
            this is needed depends on whether frames are mirrored. Check with
            the viewer: raise your right hand and see which label it gets.
        quiet: hide MediaPipe's native log spam while loading models. Set
            False if loading fails and you want to see everything.
        mode: "video" for a stream of consecutive frames (webcam): landmarks
            are tracked from frame to frame. "image" for unrelated still
            images (memes): every image is searched from scratch, because
            tracking across different pictures would carry stale guesses over.
        """
        if mode not in ("video", "image"):
            raise ValueError(f"mode must be 'video' or 'image', not {mode!r}")
        self.mode = mode
        self.swap_handedness = swap_handedness
        self.quiet = quiet
        self._last_timestamp_ms = -1

        with self._maybe_silenced():
            self._load_models(models_dir, max_hands)
            # Warm-up: the first detect() is slow (memory gets allocated,
            # kernels get set up) and logs a harmless one-time warning. Doing
            # it now keeps both out of the live webcam loop.
            self.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    def _maybe_silenced(self):
        return silence_native_stderr() if self.quiet else contextlib.nullcontext()

    def _load_models(self, models_dir: Path, max_hands: int) -> None:
        # VIDEO mode: synchronous, and tracks landmarks between frames
        # (requires strictly increasing timestamps; see detect()).
        # IMAGE mode: each call stands alone, no timestamps.
        running_mode = (
            vision.RunningMode.VIDEO if self.mode == "video" else vision.RunningMode.IMAGE
        )

        def base(filename: str) -> BaseOptions:
            path = models_dir / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing. Run: python scripts/download_models.py"
                )
            return BaseOptions(model_asset_path=str(path))

        self._face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base("face_landmarker.task"),
                running_mode=running_mode,
                num_faces=1,
                output_face_blendshapes=True,
            )
        )
        self._hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=base("hand_landmarker.task"),
                running_mode=running_mode,
                num_hands=max_hands,
            )
        )
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=base("pose_landmarker_lite.task"),
                running_mode=running_mode,
                num_poses=1,
            )
        )

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> Detections:
        """Run all three models on one BGR frame (as returned by Camera.read()
        or cv2.imread()).

        timestamp_ms (video mode only) defaults to the current time. Pass your
        own when processing a recorded video, so tracking follows its timing.
        """
        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)
        # VIDEO mode rejects a timestamp that isn't later than the previous
        # one. Two frames within the same millisecond would crash, so nudge.
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        # OpenCV stores pixels as BGR; MediaPipe expects RGB.
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        return Detections(
            face=self._detect_face(image, timestamp_ms),
            hands=self._detect_hands(image, timestamp_ms),
            pose=self._detect_pose(image, timestamp_ms),
            image_size=(frame_bgr.shape[1], frame_bgr.shape[0]),
        )

    def _run(self, model, image: mp.Image, ts: int):
        """Call the right method for the running mode."""
        if self.mode == "video":
            return model.detect_for_video(image, ts)
        return model.detect(image)

    def _detect_face(self, image: mp.Image, ts: int) -> Face | None:
        result = self._run(self._face, image, ts)
        if not result.face_landmarks:
            return None
        return Face(
            landmarks=landmarks_to_array(result.face_landmarks[0]),
            blendshapes=blendshapes_to_dict(result.face_blendshapes[0]),
        )

    def _detect_hands(self, image: mp.Image, ts: int) -> list[Hand]:
        result = self._run(self._hands, image, ts)
        hands = []
        # hand_landmarks[i] and handedness[i] describe the same hand.
        for landmarks, categories in zip(result.hand_landmarks, result.handedness):
            best = categories[0]  # highest-scoring label for this hand
            label = best.category_name
            if self.swap_handedness:
                label = flip_handedness(label)
            hands.append(Hand(landmarks_to_array(landmarks), label, float(best.score)))
        return hands

    def _detect_pose(self, image: mp.Image, ts: int) -> Pose | None:
        result = self._run(self._pose, image, ts)
        if not result.pose_landmarks:
            return None
        landmarks = result.pose_landmarks[0]
        return Pose(
            landmarks=landmarks_to_array(landmarks),
            visibility=np.array([lm.visibility for lm in landmarks], dtype=np.float32),
        )

    def close(self) -> None:
        with self._maybe_silenced():
            self._face.close()
            self._hands.close()
            self._pose.close()

    def __enter__(self) -> Detector:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
