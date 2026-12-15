"""Tests for the pure pieces of app.py (no window, camera or models)."""

import numpy as np
import pytest

from memecam.app import FpsCounter, Overlays, render, status_text
from memecam.detector import Detections, Face, Hand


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
