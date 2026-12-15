"""Turn landmarks into numbers that can be compared across images.

Raw landmarks can't be compared directly. The same hand sign made on the
left of the frame or the right, close to the camera or far away, gives
completely different coordinates. A *feature* is a version of the data that
keeps what we care about (the shape) and removes what we don't (where it is,
how big it is). In ML terms: we build in the invariances by hand, instead of
hoping a model learns them from data. With one example per meme there is no
data to learn them from.

    Part   Features                                   Invariant to
    -----  -----------------------------------------  -------------------------
    face   51 blendshape scores (MediaPipe's own      position, size, mostly
           expression measurements, each 0-1)         head angle (the model
                                                      handles it)
    hand   21 points (x, y), wrist at the origin,     position, size
           scaled so wrist -> middle knuckle = 1
    body   nose, shoulders, elbows, wrists (x, y),    position, size
           shoulder midpoint at the origin, scaled
           so shoulder width = 1

Rotation is deliberately *kept*: a thumbs-up and a thumbs-down are the same
shape rotated by 180 degrees, and they mean different things.

Depth (z) is dropped. MediaPipe estimates it from a single 2D image, and on
photos of other people's hands it is noisy enough to hurt more than help.

Mirroring: `mirror()` returns the features of the left-right mirror image.
The matcher compares you with each meme and with its mirror image (see
matcher.py), so a meme matches whichever way round you do it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memecam.detector import Detections, Face, Hand, Pose

# MediaPipe's blendshape names, in a fixed order so that position i of every
# face vector means the same thing. "_neutral" is left out: it is a catch-all
# score for "no expression", not a separate muscle movement.
BLENDSHAPES = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
)

# Hand landmark indices (MediaPipe numbering).
WRIST = 0
MIDDLE_KNUCKLE = 9  # base of the middle finger; wrist -> here hardly changes
                    # as fingers bend, so it makes a stable size reference

# Body points used, as MediaPipe pose indices. Hips and legs are left out:
# no meme in the starter library shows them, and a webcam rarely does.
BODY_POINTS = (
    0,       # nose
    11, 12,  # left, right shoulder
    13, 14,  # left, right elbow
    15, 16,  # left, right wrist
)
L_SHOULDER, R_SHOULDER = 1, 2  # positions within BODY_POINTS
MIN_VISIBILITY = 0.5           # below this a body point counts as hidden

# A near-zero size (a hand seen exactly edge-on, a broken detection) would
# blow every coordinate up when divided by. Such parts are skipped.
MIN_SCALE = 1e-6


def _swap_left_right(name: str) -> str:
    for a, b in (("Left", "Right"), ("Right", "Left")):
        if name.endswith(a):
            return name[: -len(a)] + b
    return name


# FACE_MIRROR[i] is the index of the blendshape that becomes blendshape i in
# the mirror image: mouthSmileLeft <-> mouthSmileRight, jawLeft <-> jawRight,
# and symmetric ones like jawOpen map to themselves.
FACE_MIRROR = np.array([BLENDSHAPES.index(_swap_left_right(n)) for n in BLENDSHAPES])
# Same for body points: the left shoulder becomes the right shoulder, etc.
BODY_MIRROR = np.array([0, 2, 1, 4, 3, 6, 5])


@dataclass
class Features:
    """Comparable features of one Detections. Missing parts are None/empty."""
    face: np.ndarray | None = None           # (51,) blendshape scores
    hands: list[np.ndarray] | None = None    # each (21, 2)
    body: np.ndarray | None = None           # (7, 2)
    body_visible: np.ndarray | None = None   # (7,) bool, which points to trust

    def __post_init__(self) -> None:
        if self.hands is None:
            self.hands = []


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

def aspect_ratio(image_size: tuple[int, int] | None) -> float:
    """width / height, or 1.0 when unknown."""
    if image_size is None:
        return 1.0
    width, height = image_size
    return width / height


def to_square_units(landmarks: np.ndarray, aspect: float) -> np.ndarray:
    """Normalized (x, y) -> units where 1 in x is as long as 1 in y.

    MediaPipe divides x by the width and y by the height. Multiplying x by
    width/height makes both "fractions of the image height", so distances and
    angles come out as they look on screen.
    """
    points = landmarks[:, :2].astype(np.float64)
    points[:, 0] *= aspect
    return points


def face_features(face: Face) -> np.ndarray:
    # A name missing from the dict counts as 0 (expression not present).
    return np.array([face.blendshapes.get(name, 0.0) for name in BLENDSHAPES])


def hand_features(hand: Hand, aspect: float = 1.0) -> np.ndarray | None:
    points = to_square_units(hand.landmarks, aspect)
    points -= points[WRIST]                                   # remove position
    scale = np.linalg.norm(points[MIDDLE_KNUCKLE])
    if scale < MIN_SCALE:
        return None
    return points / scale                                     # remove size


def body_features(pose: Pose, aspect: float = 1.0) -> tuple[np.ndarray, np.ndarray] | None:
    """(points, visible), or None if the shoulders aren't both visible:
    without them there is no origin or size to normalize by."""
    points = to_square_units(pose.landmarks[list(BODY_POINTS)], aspect)
    visible = pose.visibility[list(BODY_POINTS)] >= MIN_VISIBILITY
    if not (visible[L_SHOULDER] and visible[R_SHOULDER]):
        return None
    center = (points[L_SHOULDER] + points[R_SHOULDER]) / 2
    scale = np.linalg.norm(points[L_SHOULDER] - points[R_SHOULDER])
    if scale < MIN_SCALE:
        return None
    return (points - center) / scale, visible


def extract(detections: Detections) -> Features:
    aspect = aspect_ratio(detections.image_size)
    body = None if detections.pose is None else body_features(detections.pose, aspect)
    hands = [hand_features(h, aspect) for h in detections.hands]
    return Features(
        face=None if detections.face is None else face_features(detections.face),
        hands=[h for h in hands if h is not None],
        body=None if body is None else body[0],
        body_visible=None if body is None else body[1],
    )


# --------------------------------------------------------------------------
# Mirroring
# --------------------------------------------------------------------------

def _flip_x(points: np.ndarray) -> np.ndarray:
    # Valid because the features are already centred on the origin: mirroring
    # the image around any vertical line is then just x -> -x.
    return points * np.array([-1.0, 1.0])


def mirror(features: Features) -> Features:
    """The features of the left-right mirror image.

    Two things change in a mirror: x flips sign, and left/right *labels*
    swap. A raised left wrist becomes a raised right wrist, and a smile on
    the left side of the mouth becomes one on the right. Hand points have no
    left/right labels (they're numbered thumb to little finger), so they
    only flip.
    """
    return Features(
        face=None if features.face is None else features.face[FACE_MIRROR],
        hands=[_flip_x(h) for h in features.hands],
        body=None if features.body is None else _flip_x(features.body)[BODY_MIRROR],
        body_visible=None if features.body_visible is None else features.body_visible[BODY_MIRROR],
    )
