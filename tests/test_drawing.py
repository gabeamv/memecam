"""Tests for drawing.py, using hand-built Detections (no camera, no models)."""

import numpy as np

from memecam.detector import Detections, Face, Hand, Pose
from memecam.drawing import (
    HAND_CONNECTIONS,
    POSE_CONNECTIONS,
    draw_detections,
    to_pixels,
)


def blank_frame(width=640, height=480):
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_to_pixels_scales_by_frame_size():
    landmarks = np.array([[0.0, 0.0, 0.5], [1.0, 1.0, 0.0], [0.5, 0.25, -0.1]])

    pixels = to_pixels(landmarks, width=640, height=480)

    assert pixels.shape == (3, 2)
    assert pixels.tolist() == [[0, 0], [640, 480], [320, 120]]


def test_connections_only_reference_real_landmarks():
    # Catches typos like (20, 21) in a 21-point hand (indexes 0-20).
    assert all(0 <= i < 21 for pair in HAND_CONNECTIONS for i in pair)
    assert all(0 <= i < 33 for pair in POSE_CONNECTIONS for i in pair)


def test_empty_detections_draws_nothing():
    frame = blank_frame()

    draw_detections(frame, Detections())

    assert not frame.any()


def test_hand_is_drawn_and_can_be_hidden():
    rng = np.random.default_rng(0)
    hand = Hand(landmarks=rng.uniform(0.3, 0.7, (21, 3)), handedness="Right", score=0.9)
    detections = Detections(hands=[hand])

    shown, hidden = blank_frame(), blank_frame()
    draw_detections(shown, detections)
    draw_detections(hidden, detections, show_hands=False)

    assert shown.any()
    assert not hidden.any()


def test_face_points_are_drawn():
    face = Face(landmarks=np.full((478, 3), 0.5), blendshapes={})
    frame = blank_frame()

    draw_detections(frame, Detections(face=face))

    assert frame[240, 320].any()  # the centre pixel, where every point sits


def test_invisible_pose_points_are_skipped():
    landmarks = np.random.default_rng(0).uniform(0.2, 0.8, (33, 3))
    invisible = Pose(landmarks=landmarks, visibility=np.zeros(33))
    frame = blank_frame()

    draw_detections(frame, Detections(pose=invisible))

    assert not frame.any()
