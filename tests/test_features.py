"""Tests for features.py: the invariances the features promise, checked on
made-up landmarks."""

import numpy as np
import pytest

from memecam.detector import Detections, Face, Hand, Pose
from memecam.features import (
    BLENDSHAPES,
    BODY_POINTS,
    FACE_MIRROR,
    Features,
    body_features,
    extract,
    face_features,
    hand_features,
    mirror,
)


# Landmarks are float32, as MediaPipe gives them: ~7 significant digits, so
# comparisons use atol=1e-5 rather than float64-level tolerances.
def make_hand(points_xy: np.ndarray) -> Hand:
    z = np.zeros((len(points_xy), 1))
    return Hand(np.hstack([points_xy, z]).astype(np.float32), "Right", 1.0)


def hand_shape(seed: int = 0) -> np.ndarray:
    """21 random but fixed points around the middle of the frame."""
    return np.random.default_rng(seed).uniform(0.4, 0.6, size=(21, 2))


def make_pose(points: dict[int, tuple[float, float]], hidden=()) -> Pose:
    landmarks = np.zeros((33, 3), np.float32)
    for index, (x, y) in points.items():
        landmarks[index, :2] = (x, y)
    visibility = np.ones(33, np.float32)
    visibility[list(hidden)] = 0.0
    return Pose(landmarks, visibility)


# Nose, shoulders at y=0.5 (left shoulder on image-right, as when facing the
# camera), elbows down, left wrist raised.
UPPER_BODY = {0: (0.5, 0.3), 11: (0.6, 0.5), 12: (0.4, 0.5),
              13: (0.65, 0.65), 14: (0.35, 0.65), 15: (0.7, 0.35), 16: (0.35, 0.8)}


# --- hands ------------------------------------------------------------------

def test_hand_features_ignore_position_and_size():
    shape = hand_shape()
    moved_and_shrunk = (shape - 0.5) * 0.4 + [0.2, 0.8]

    a = hand_features(make_hand(shape))
    b = hand_features(make_hand(moved_and_shrunk))

    np.testing.assert_allclose(a, b, atol=1e-5)
    assert np.linalg.norm(a[9]) == pytest.approx(1.0)  # wrist -> middle knuckle


def test_hand_features_keep_rotation():
    shape = hand_shape()
    upside_down = 1.0 - shape  # rotated 180 degrees about the centre

    a = hand_features(make_hand(shape))
    b = hand_features(make_hand(upside_down))

    assert not np.allclose(a, b, atol=0.1)


def test_aspect_ratio_is_undone():
    # The same hand, seen in a square image and in one twice as wide.
    # In the wide one, normalized x values are squeezed to half.
    shape = hand_shape()
    wide = shape.copy()
    wide[:, 0] /= 2

    square = hand_features(make_hand(shape), aspect=1.0)
    corrected = hand_features(make_hand(wide), aspect=2.0)
    uncorrected = hand_features(make_hand(wide), aspect=1.0)

    np.testing.assert_allclose(square, corrected, atol=1e-5)
    assert not np.allclose(square, uncorrected, atol=0.05)


def test_degenerate_hand_is_dropped():
    all_at_one_point = make_hand(np.full((21, 2), 0.5))

    assert hand_features(all_at_one_point) is None
    assert extract(Detections(hands=[all_at_one_point])).hands == []


# --- body -------------------------------------------------------------------

def test_body_is_centred_on_shoulders_and_scaled_by_their_width():
    points, visible = body_features(make_pose(UPPER_BODY))

    np.testing.assert_allclose(points[1], [0.5, 0.0], atol=1e-5)   # left shoulder
    np.testing.assert_allclose(points[2], [-0.5, 0.0], atol=1e-5)  # right shoulder
    assert visible.all()


def test_body_needs_both_shoulders():
    assert body_features(make_pose(UPPER_BODY, hidden=[11])) is None


def test_hidden_body_points_are_flagged():
    _, visible = body_features(make_pose(UPPER_BODY, hidden=[13, 15]))

    assert list(visible) == [p not in (13, 15) for p in BODY_POINTS]


# --- face -------------------------------------------------------------------

def test_face_vector_has_a_fixed_order_and_missing_scores_are_zero():
    vector = face_features(Face(np.zeros((478, 3)), {"jawOpen": 0.9, "_neutral": 0.5}))

    assert len(vector) == len(BLENDSHAPES) == 51
    assert vector[BLENDSHAPES.index("jawOpen")] == 0.9
    assert vector.sum() == pytest.approx(0.9)  # _neutral is not a feature


# --- mirroring --------------------------------------------------------------

def test_face_mirror_swaps_left_and_right():
    face = Face(np.zeros((478, 3)), {"mouthSmileLeft": 0.8, "jawOpen": 0.5})

    mirrored = mirror(Features(face=face_features(face))).face

    assert mirrored[BLENDSHAPES.index("mouthSmileRight")] == 0.8
    assert mirrored[BLENDSHAPES.index("mouthSmileLeft")] == 0.0
    assert mirrored[BLENDSHAPES.index("jawOpen")] == 0.5


def test_face_mirror_is_a_pairing():
    # Every blendshape maps to a real one, and mirroring twice is identity.
    assert sorted(FACE_MIRROR) == list(range(len(BLENDSHAPES)))
    assert (FACE_MIRROR[FACE_MIRROR] == np.arange(len(BLENDSHAPES))).all()


def test_mirrored_body_equals_body_of_mirrored_image():
    original = make_pose(UPPER_BODY, hidden=[16])
    # Mirror the *image*: x -> 1 - x. Labels don't move in the image, but
    # the person's left side is now where their right side was, which is
    # exactly what MediaPipe would report for a real mirrored photo.
    flipped_image = {i: (1 - x, y) for i, (x, y) in UPPER_BODY.items()}
    swap = {11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}
    as_detected = make_pose({swap.get(i, i): p for i, p in flipped_image.items()}, hidden=[15])

    expected = extract(Detections(pose=as_detected))
    actual = mirror(extract(Detections(pose=original)))

    np.testing.assert_allclose(actual.body, expected.body, atol=1e-5)
    assert (actual.body_visible == expected.body_visible).all()


def test_mirroring_twice_gives_the_original():
    features = extract(Detections(hands=[make_hand(hand_shape())], pose=make_pose(UPPER_BODY)))

    twice = mirror(mirror(features))

    np.testing.assert_allclose(twice.hands[0], features.hands[0])
    np.testing.assert_allclose(twice.body, features.body)


def test_extract_uses_image_size():
    shape = hand_shape()
    wide = shape.copy()
    wide[:, 0] /= 2

    square = extract(Detections(hands=[make_hand(shape)], image_size=(100, 100)))
    wide_image = extract(Detections(hands=[make_hand(wide)], image_size=(200, 100)))

    np.testing.assert_allclose(square.hands[0], wide_image.hands[0], atol=1e-5)
