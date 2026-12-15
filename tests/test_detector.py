"""Tests for the MediaPipe -> Detections conversion helpers.

MediaPipe's landmark and category objects are just things with attributes
(.x/.y/.z, .category_name/.score), so SimpleNamespace stands in for them.
No camera or model file is needed.
"""

from types import SimpleNamespace

import numpy as np

from memecam.detector import (
    Detections,
    blendshapes_to_dict,
    flip_handedness,
    landmarks_to_array,
)


def fake_landmark(x, y, z):
    return SimpleNamespace(x=x, y=y, z=z)


def test_landmarks_to_array_shape_and_values():
    arr = landmarks_to_array([fake_landmark(0.1, 0.2, 0.3), fake_landmark(0.4, 0.5, 0.6)])

    assert arr.shape == (2, 3)
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr[1], [0.4, 0.5, 0.6])


def test_blendshapes_to_dict():
    categories = [
        SimpleNamespace(category_name="jawOpen", score=0.8),
        SimpleNamespace(category_name="mouthSmileLeft", score=0.1),
    ]

    assert blendshapes_to_dict(categories) == {"jawOpen": 0.8, "mouthSmileLeft": 0.1}


def test_flip_handedness():
    assert flip_handedness("Left") == "Right"
    assert flip_handedness("Right") == "Left"
    assert flip_handedness("Unknown") == "Unknown"


def test_empty_detections_default():
    d = Detections()

    assert d.face is None and d.pose is None
    assert d.hands == []
    # Each Detections gets its own list (the default_factory pitfall).
    d.hands.append("x")
    assert Detections().hands == []
