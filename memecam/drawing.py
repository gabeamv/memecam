"""Draw Detections onto a frame with plain OpenCV.

MediaPipe has its own drawing helpers, but doing it by hand shows what the
data really is: an array of points, plus a list of which point pairs to join
with a line (the "connections").

All draw functions modify the frame in place (no copy, which keeps the loop
fast) and return nothing.
"""

from __future__ import annotations

import cv2
import numpy as np

from memecam.detector import Detections, Face, Hand, Pose

# Colours are (Blue, Green, Red) because that is OpenCV's pixel order.
FACE_COLOR = (200, 200, 200)        # light grey
POSE_COLOR = (80, 220, 80)          # green
HAND_LINE_COLOR = (255, 255, 255)   # white
HAND_POINT_COLORS = {
    "Left": (255, 140, 0),          # blue-ish
    "Right": (0, 140, 255),         # orange
}

# --------------------------------------------------------------------------
# Connections: pairs of landmark indexes to join with a line
# --------------------------------------------------------------------------

# Hand: 0 is the wrist; each finger is 4 points running from knuckle to tip.
#   thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),             # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),             # index
    (9, 10), (10, 11), (11, 12),                # middle
    (13, 14), (14, 15), (15, 16),               # ring
    (0, 17), (17, 18), (18, 19), (19, 20),      # pinky
    (5, 9), (9, 13), (13, 17),                  # across the palm
]

# Pose: points 0-10 are a rough face (nose, eyes, ears, mouth). We skip them,
# because the face landmarker already draws a far more detailed face.
# Even indexes are the person's right side, odd indexes their left side.
POSE_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),                     # torso
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),  # left arm + hand
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),  # right arm + hand
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),           # left leg
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),           # right leg
]
POSE_FIRST_BODY_POINT = 11

# Pose points less likely than this to be in view are not drawn. Without it,
# the model's guesses for off-screen legs get drawn as limbs wandering around
# the bottom of the frame.
MIN_VISIBILITY = 0.5


def to_pixels(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalized (N, 3) landmarks -> (N, 2) integer pixel coordinates.

    x and y are fractions of the frame (0-1), so multiplying by the frame size
    gives pixels. z is dropped: the screen is 2D. Points can be slightly
    outside 0-1 (part of you is off-screen); OpenCV simply clips those.
    """
    return np.round(landmarks[:, :2] * [width, height]).astype(np.int32)


def draw_face(frame: np.ndarray, face: Face) -> None:
    h, w = frame.shape[:2]
    # 478 points is enough to show the face shape without any lines.
    for x, y in to_pixels(face.landmarks, w, h):
        cv2.circle(frame, (int(x), int(y)), 1, FACE_COLOR, -1)  # -1 = filled


def draw_hand(frame: np.ndarray, hand: Hand) -> None:
    h, w = frame.shape[:2]
    points = to_pixels(hand.landmarks, w, h)

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(points[a]), tuple(points[b]), HAND_LINE_COLOR, 2, cv2.LINE_AA)

    point_color = HAND_POINT_COLORS.get(hand.handedness, HAND_LINE_COLOR)
    for x, y in points:
        cv2.circle(frame, (int(x), int(y)), 4, point_color, -1, cv2.LINE_AA)

    # Label just below the wrist, e.g. "Right 0.97".
    wrist_x, wrist_y = points[0]
    cv2.putText(
        frame, f"{hand.handedness} {hand.score:.2f}", (int(wrist_x) - 30, int(wrist_y) + 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, point_color, 1, cv2.LINE_AA,
    )


def draw_pose(frame: np.ndarray, pose: Pose) -> None:
    h, w = frame.shape[:2]
    points = to_pixels(pose.landmarks, w, h)
    visible = pose.visibility >= MIN_VISIBILITY

    for a, b in POSE_CONNECTIONS:
        if visible[a] and visible[b]:
            cv2.line(frame, tuple(points[a]), tuple(points[b]), POSE_COLOR, 3, cv2.LINE_AA)

    for i in range(POSE_FIRST_BODY_POINT, len(points)):
        if visible[i]:
            x, y = points[i]
            cv2.circle(frame, (int(x), int(y)), 5, POSE_COLOR, -1, cv2.LINE_AA)


def draw_detections(
    frame: np.ndarray,
    detections: Detections,
    show_face: bool = True,
    show_hands: bool = True,
    show_pose: bool = True,
) -> None:
    """Draw everything detected in one frame.

    Order matters: later drawings cover earlier ones. Pose is drawn first
    because its arm lines run under the hands, which have more detail.
    """
    if show_pose and detections.pose is not None:
        draw_pose(frame, detections.pose)
    if show_face and detections.face is not None:
        draw_face(frame, detections.face)
    if show_hands:
        for hand in detections.hands:
            draw_hand(frame, hand)
