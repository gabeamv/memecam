"""Tests for the pure pieces of app.py (no window, camera or models)."""

import numpy as np
import pytest

from pathlib import Path

from memecam.app import (
    FpsCounter,
    HoldTimer,
    Overlays,
    match_text,
    ranking_lines,
    render,
    status_text,
)
from memecam.detector import Detections, Face, Hand
from memecam.library import Meme
from memecam.matcher import RULED_OUT, Candidate, Match

ROLL_SAFE = Meme("roll_safe", "Roll Safe", Path("roll_safe.jpg"), "image", "auto", None)
HAROLD = Meme("harold", "Harold", Path("harold.jpg"), "image", "auto", None)


def test_overlay_keys_toggle():
    overlays = Overlays()

    overlays.handle_key("h")
    assert overlays.hands is False
    overlays.handle_key("h")
    assert overlays.hands is True


def test_unknown_key_changes_nothing():
    overlays = Overlays()

    overlays.handle_key("z")
    overlays.handle_key(chr(255))  # what waitKey gives when no key was pressed

    assert overlays == Overlays()


def test_fps_from_steady_frames():
    fps = FpsCounter()

    assert fps.tick(now=0.0) == 0.0  # no frame time yet
    for i in range(1, 50):
        result = fps.tick(now=i * 0.04)  # one frame every 40 ms = 25 FPS

    assert result == pytest.approx(25.0)


def test_fps_smooths_a_single_slow_frame():
    fps = FpsCounter(smoothing=0.1)
    for i in range(10):
        fps.tick(now=i * 0.04)  # steady 25 FPS

    after_spike = fps.tick(now=9 * 0.04 + 0.5)  # one frame takes 500 ms

    # Unsmoothed this would read 2 FPS. Smoothed, it only dips.
    assert 10 < after_spike < 25


def test_status_text():
    hand = Hand(np.zeros((21, 3)), "Left", 1.0)
    face = Face(np.zeros((478, 3)), {})

    assert status_text(Detections()) == "face: no  hands: 0  pose: no"
    assert status_text(Detections(face=face, hands=[hand, hand])) == "face: yes  hands: 2  pose: no"


def test_render_draws_hud_on_empty_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    render(frame, Detections(), Overlays(), fps=30.0)

    assert frame.any()  # the FPS and status text were drawn


def test_o_key_toggles_the_meme():
    overlays = Overlays()
    assert overlays.meme is True

    overlays.handle_key("o")

    assert overlays.meme is False


def test_m_key_toggles_the_scores_panel():
    overlays = Overlays()
    assert overlays.scores is False

    overlays.handle_key("m")

    assert overlays.scores is True


def test_match_text():
    assert match_text(None) == "match: none"
    assert match_text(Match(ROLL_SAFE, 0.4219, mirrored=True)) == "match: Roll Safe (0.42)"


def test_ranking_lines_mark_over_threshold_and_ruled_out():
    ranking = [Candidate(ROLL_SAFE, 0.42), Candidate(HAROLD, 0.95),
               Candidate(ROLL_SAFE, RULED_OUT)]

    assert ranking_lines(ranking, threshold=0.8) == [
        "0.42  Roll Safe",
        "0.95  Harold (over 0.80)",
        "  --  Roll Safe (can't match)",
    ]


def test_render_with_scores_panel_draws_more():
    plain = np.zeros((480, 640, 3), dtype=np.uint8)
    with_panel = plain.copy()
    ranking = [Candidate(ROLL_SAFE, 0.42)]

    render(plain, Detections(), Overlays(), 30.0, ranking=ranking)
    render(with_panel, Detections(), Overlays(scores=True), 30.0, ranking=ranking)

    assert with_panel.sum() > plain.sum()


# --- hold timer ---------------------------------------------------------------

def test_meme_shows_only_after_the_hold_time():
    hold = HoldTimer(seconds=1.5)
    match = Match(ROLL_SAFE, 0.4, mirrored=False)

    assert hold.update(match, now=10.0) == 0.0
    assert hold.update(match, now=10.75) == pytest.approx(0.5)
    assert hold.update(match, now=11.5) == 1.0
    assert hold.update(match, now=20.0) == 1.0  # stays shown while held


def test_switching_meme_or_losing_the_match_restarts_the_hold():
    hold = HoldTimer(seconds=1.0)
    hold.update(Match(ROLL_SAFE, 0.4, False), now=0.0)
    assert hold.update(Match(ROLL_SAFE, 0.4, False), now=2.0) == 1.0

    assert hold.update(Match(HAROLD, 0.4, False), now=2.1) == 0.0  # new meme
    assert hold.update(None, now=2.2) == 0.0                       # lost
    assert hold.update(Match(HAROLD, 0.4, False), now=2.3) == 0.0  # starts over


def test_mirror_flip_of_the_same_meme_keeps_the_hold():
    hold = HoldTimer(seconds=1.0)
    hold.update(Match(ROLL_SAFE, 0.4, mirrored=False), now=0.0)

    assert hold.update(Match(ROLL_SAFE, 0.4, mirrored=True), now=1.0) == 1.0


def test_zero_hold_shows_at_once():
    assert HoldTimer(seconds=0).update(Match(ROLL_SAFE, 0.4, False), now=0.0) == 1.0


class RecordingOverlay:
    """Stands in for MemeOverlay: records which match it was asked to draw."""
    def __init__(self):
        self.drawn = []

    def draw(self, frame, detections, match):
        self.drawn.append(match)
        return match is not None


def test_render_draws_the_meme_only_once_held():
    match = Match(ROLL_SAFE, 0.4, mirrored=False)
    overlay = RecordingOverlay()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    render(frame, Detections(), Overlays(), 30.0, match=match, meme_overlay=overlay, hold=0.5)
    render(frame, Detections(), Overlays(), 30.0, match=match, meme_overlay=overlay, hold=1.0)

    assert overlay.drawn == [None, match]


def test_match_text_while_holding():
    match = Match(ROLL_SAFE, 0.4219, mirrored=False)

    assert match_text(match, hold=0.3) == "match: Roll Safe (0.42)  hold..."
    assert match_text(match, hold=1.0) == "match: Roll Safe (0.42)"
