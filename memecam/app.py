"""MemeCam main loop: webcam -> detect landmarks -> draw -> show.

Run from the repo root:

    python -m memecam.app
    python -m memecam.app --camera 1          # use a different webcam
    python -m memecam.app --swap-handedness   # if Left/Right labels are backwards

Keys: q quit | f face | h hands | p pose  (f/h/p toggle the overlays)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np

from memecam.camera import Camera
from memecam.detector import Detections, Detector
from memecam.drawing import draw_detections

WINDOW = "MemeCam"
HELP_TEXT = "q quit | f face | h hands | p pose"


@dataclass
class Overlays:
    """Which landmark overlays are switched on."""
    face: bool = True
    hands: bool = True
    pose: bool = True

    # Key -> attribute name. Pressing the key flips that attribute.
    KEYS = {"f": "face", "h": "hands", "p": "pose"}

    def handle_key(self, key: str) -> None:
        if key in self.KEYS:
            name = self.KEYS[key]
            setattr(self, name, not getattr(self, name))


class FpsCounter:
    """Frames per second, smoothed so the number doesn't jitter.

    Uses an exponential moving average: each new frame time counts for
    `smoothing` (10%) and the running average for the other 90%. Recent
    frames matter most, but one slow frame can't make the number jump.
    """

    def __init__(self, smoothing: float = 0.1) -> None:
        self.smoothing = smoothing
        self._avg_frame_time: float | None = None
        self._last: float | None = None

    def tick(self, now: float | None = None) -> float:
        """Call once per frame. Returns the current FPS (0.0 at first)."""
        now = time.perf_counter() if now is None else now
        if self._last is not None:
            dt = now - self._last
            if self._avg_frame_time is None:
                self._avg_frame_time = dt
            else:
                self._avg_frame_time += self.smoothing * (dt - self._avg_frame_time)
        self._last = now
        if not self._avg_frame_time:
            return 0.0
        return 1.0 / self._avg_frame_time


def status_text(detections: Detections) -> str:
    """One-line summary, e.g. 'face: yes  hands: 2  pose: no'.

    Plain ASCII on purpose: OpenCV's built-in fonts can't draw symbols like a
    check mark.
    """
    face = "yes" if detections.face else "no"
    pose = "yes" if detections.pose else "no"
    return f"face: {face}  hands: {len(detections.hands)}  pose: {pose}"


def put_outlined_text(frame: np.ndarray, text: str, origin: tuple[int, int], scale: float = 0.6) -> None:
    """White text with a black outline, readable on any background.

    The outline is the same text in black, drawn shifted 1 px in all 8
    directions, then the white text goes on top. (Simply drawing the black
    text thicker doesn't work: OpenCV's fonts get wider as the thickness
    grows, so a thick copy drifts right of the thin one.)
    """
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1
    x, y = origin
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                cv2.putText(frame, text, (x + dx, y + dy), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(frame, text, origin, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render(frame: np.ndarray, detections: Detections, overlays: Overlays, fps: float) -> None:
    """Draw landmarks and the text overlay (HUD) onto the frame, in place."""
    draw_detections(
        frame, detections,
        show_face=overlays.face, show_hands=overlays.hands, show_pose=overlays.pose,
    )
    put_outlined_text(frame, f"{fps:4.1f} FPS", (10, 25))
    put_outlined_text(frame, status_text(detections), (10, 50))
    put_outlined_text(frame, HELP_TEXT, (10, frame.shape[0] - 12), scale=0.45)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MemeCam webcam viewer")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument(
        "--swap-handedness", action="store_true",
        help="swap the Left/Right hand labels if they come out backwards",
    )
    return parser.parse_args()


def run_loop(cam: Camera, detector: Detector) -> None:
    overlays = Overlays()
    fps = FpsCounter()
    while True:
        frame = cam.read()
        detections = detector.detect(frame)
        render(frame, detections, overlays, fps.tick())
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF  # also lets the window redraw
        if key == ord("q"):
            break
        overlays.handle_key(chr(key))
        # The window's X button closes it without a key press.
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break


def main() -> None:
    args = parse_args()

    # Both context managers close their resources (camera, models) on the way
    # out, whether the loop ends normally or with an exception. A separate
    # message before each step shows which one is slow if startup stalls.
    print("Loading models...")
    with Detector(swap_handedness=args.swap_handedness) as detector:
        print(f"Opening camera {args.camera}...")
        with Camera(args.camera) as cam:
            print(f"Camera opened at {cam.width}x{cam.height}. Press q to quit.")
            run_loop(cam, detector)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
