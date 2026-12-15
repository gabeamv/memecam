"""MemeCam main loop: webcam -> detect landmarks -> match a meme -> draw -> show.

Run from the repo root:

    python -m memecam.app
    python -m memecam.app --camera 1          # use a different webcam
    python -m memecam.app --swap-handedness   # if Left/Right labels are backwards
    python -m memecam.app --threshold 0.6     # stricter matching
    python -m memecam.app --hold 2            # hold a pose 2 s before the meme shows

Keys: q quit | o meme | f face | h hands | p pose | m match scores (all toggles)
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
from memecam.library import load_library
from memecam.matcher import DEFAULT_THRESHOLD, RULED_OUT, Candidate, Match, Matcher
from memecam.overlay import MemeOverlay

WINDOW = "MemeCam"
HOLD_SECONDS = 1.5  # how long a meme must stay matched before it is drawn
HELP_TEXT = "q quit | o meme | f face | h hands | p pose | m match scores"


@dataclass
class Overlays:
    """Which overlays are switched on."""
    meme: bool = True     # the matched meme, drawn on you
    face: bool = True
    hands: bool = True
    pose: bool = True
    scores: bool = False  # the 3 closest memes and their distances

    # Key -> attribute name. Pressing the key flips that attribute.
    KEYS = {"o": "meme", "f": "face", "h": "hands", "p": "pose", "m": "scores"}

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


class HoldTimer:
    """Shows a match only after it has been held for `seconds`.

    The matcher decides *which* meme you're doing, every frame. This decides
    *when* to show it: the same meme has to stay matched for the whole hold
    time first, so you see your own face while you get into the pose, and a
    meme you pass through on the way to another never pops up. (Interfaces
    that are controlled by looking at things use the same idea, a "dwell
    time", so that a glance doesn't count as a click.)

    The clock restarts whenever the matched meme changes or the match is
    lost. A switch between a meme and its mirror image doesn't restart it:
    that's the same meme.
    """

    def __init__(self, seconds: float = HOLD_SECONDS) -> None:
        self.seconds = seconds
        self._meme_id: str | None = None
        self._since: float = 0.0

    def update(self, match: Match | None, now: float | None = None) -> float:
        """Call once per frame. Returns hold progress from 0 to 1; the meme
        should be shown when it reaches 1."""
        now = time.perf_counter() if now is None else now
        meme_id = None if match is None else match.meme.id
        if meme_id != self._meme_id:
            self._meme_id, self._since = meme_id, now
        if match is None:
            return 0.0
        if self.seconds <= 0:
            return 1.0
        return min((now - self._since) / self.seconds, 1.0)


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


def match_text(match: Match | None, hold: float = 1.0) -> str:
    if match is None:
        return "match: none"
    text = f"match: {match.meme.name} ({match.distance:.2f})"
    return text if hold >= 1.0 else text + "  hold..."


def draw_hold_bar(frame: np.ndarray, progress: float, origin: tuple[int, int],
                  size: tuple[int, int] = (200, 8)) -> None:
    """A thin bar that fills up while you hold the pose."""
    x, y = origin
    w, h = size
    cv2.rectangle(frame, (x - 1, y - 1), (x + w + 1, y + h + 1), (0, 0, 0), -1)
    cv2.rectangle(frame, (x, y), (x + round(w * progress), y + h), (0, 215, 255), -1)


def ranking_lines(ranking: list[Candidate], threshold: float) -> list[str]:
    """e.g. ['0.42  Roll Safe', '0.91  Disaster Girl (over 0.80)', ...]"""
    lines = []
    for c in ranking:
        if c.distance >= RULED_OUT:
            lines.append(f"  --  {c.meme.name} (can't match)")
        else:
            note = f" (over {threshold:.2f})" if c.distance > threshold else ""
            lines.append(f"{c.distance:.2f}  {c.meme.name}{note}")
    return lines


def render(
    frame: np.ndarray,
    detections: Detections,
    overlays: Overlays,
    fps: float,
    match: Match | None = None,
    ranking: list[Candidate] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    meme_overlay: MemeOverlay | None = None,
    hold: float = 1.0,
) -> None:
    """Draw landmarks, the matched meme and the text (HUD) onto the frame,
    in place. Layer order, bottom to top: landmarks, meme, text. The meme
    goes over the landmarks so their dots don't speckle it.

    hold: progress of the current match's hold timer (HoldTimer). The meme
    is drawn only at 1.0; below that a progress bar shows instead.
    """
    draw_detections(
        frame, detections,
        show_face=overlays.face, show_hands=overlays.hands, show_pose=overlays.pose,
    )
    if meme_overlay is not None:
        # Called even with the meme switched off (match=None) so the
        # overlay's smoothing restarts cleanly when it's switched back on.
        show = overlays.meme and hold >= 1.0
        meme_overlay.draw(frame, detections, match if show else None)
    put_outlined_text(frame, f"{fps:4.1f} FPS", (10, 25))
    put_outlined_text(frame, status_text(detections), (10, 50))
    put_outlined_text(frame, match_text(match, hold), (10, 80), scale=0.8)
    panel_y = 108
    if match is not None and hold < 1.0:
        draw_hold_bar(frame, hold, (10, 92))
        panel_y += 14
    if overlays.scores and ranking:
        for i, line in enumerate(ranking_lines(ranking, threshold)):
            put_outlined_text(frame, line, (10, panel_y + 22 * i), scale=0.5)
    put_outlined_text(frame, HELP_TEXT, (10, frame.shape[0] - 12), scale=0.45)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MemeCam webcam viewer")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument(
        "--swap-handedness", action="store_true",
        help="swap the Left/Right hand labels if they come out backwards",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"match distance above which nothing matches (default {DEFAULT_THRESHOLD}); "
             "lower is stricter",
    )
    parser.add_argument(
        "--hold", type=float, default=HOLD_SECONDS,
        help=f"seconds a pose must be held before its meme appears (default {HOLD_SECONDS}; "
             "0 shows it at once)",
    )
    return parser.parse_args()


def run_loop(cam: Camera, detector: Detector, matcher: Matcher,
             hold_seconds: float = HOLD_SECONDS) -> None:
    overlays = Overlays()
    fps = FpsCounter()
    meme_overlay = MemeOverlay()
    hold = HoldTimer(hold_seconds)
    while True:
        frame = cam.read()
        detections = detector.detect(frame)
        match = matcher.update(detections)
        render(frame, detections, overlays, fps.tick(),
               match=match, ranking=matcher.ranking(), threshold=matcher.threshold,
               meme_overlay=meme_overlay, hold=hold.update(match))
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

    memes = [m for m in load_library() if m.ready]
    print(f"Loaded {len(memes)} ready memes.")
    if not memes:
        print("No memes to match. Run: python -m memecam.library")
    matcher = Matcher(memes, threshold=args.threshold)

    # Both context managers close their resources (camera, models) on the way
    # out, whether the loop ends normally or with an exception. A separate
    # message before each step shows which one is slow if startup stalls.
    print("Loading models...")
    with Detector(swap_handedness=args.swap_handedness) as detector:
        print(f"Opening camera {args.camera}...")
        with Camera(args.camera) as cam:
            print(f"Camera opened at {cam.width}x{cam.height}. Press q to quit.")
            run_loop(cam, detector, matcher, hold_seconds=args.hold)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
