"""Tests for overlay.py. Geometry is checked against transforms with known
answers; the end-to-end test draws a synthetic meme into a blank frame."""

import cv2
import numpy as np
import pytest

from memecam.detector import Detections, Face
from memecam.library import Meme
from memecam.matcher import Match
from memecam.overlay import (
    CHIN,
    FOREHEAD,
    MemeOverlay,
    box_transform,
    composite,
    expand_box,
    feathered_oval,
    fit_similarity,
    live_anchor_box,
    load_frames,
    make_cutout,
    transform_scale,
)


def similarity(scale: float, degrees: float, tx: float, ty: float) -> np.ndarray:
    t = np.radians(degrees)
    return np.array([[scale * np.cos(t), -scale * np.sin(t), tx],
                     [scale * np.sin(t), scale * np.cos(t), ty]])


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.c_[points, np.ones(len(points))] @ matrix.T


POINTS = np.array([[10, 20], [50, 25], [30, 60], [5, 40], [45, 55]], float)


# --- fitting the transform ------------------------------------------------------

def test_fit_recovers_a_known_similarity_exactly():
    truth = similarity(scale=1.7, degrees=25, tx=100, ty=-30)

    fit = fit_similarity(POINTS, apply(truth, POINTS))

    np.testing.assert_allclose(fit, truth, atol=1e-9)
    assert transform_scale(fit) == pytest.approx(1.7)


def test_fit_with_noise_is_close():
    truth = similarity(scale=0.5, degrees=-10, tx=20, ty=40)
    noisy = apply(truth, POINTS) + np.random.default_rng(0).normal(0, 0.5, POINTS.shape)

    fit = fit_similarity(POINTS, noisy)

    np.testing.assert_allclose(fit, truth, atol=0.5)


def test_fit_needs_two_distinct_points():
    assert fit_similarity(POINTS[:1], POINTS[:1]) is None
    same = np.array([[5.0, 5.0], [5.0, 5.0]])
    assert fit_similarity(same, same) is None


def test_fit_cannot_mirror():
    # A reflection is not a similarity transform. This is why mirrored
    # memes need their points' left/right labels swapped, not just flipped.
    mirrored = POINTS * [-1, 1]

    fit = fit_similarity(POINTS, mirrored)

    assert not np.allclose(apply(fit, POINTS), mirrored, atol=1.0)


# --- masks, boxes, compositing --------------------------------------------------

def test_feathered_oval_is_solid_inside_and_clear_outside():
    mask = feathered_oval(41, 61)

    assert mask[20, 30] == pytest.approx(1.0)   # centre
    assert mask[0, 0] == 0.0 and mask[40, 60] == 0.0  # corners
    assert 0 < mask[20, 2] < 1                  # the fading edge
    np.testing.assert_allclose(mask, mask[:, ::-1], atol=1e-6)  # symmetric


def test_expand_box_grows_about_the_centre_and_clips():
    points = np.array([[40, 40], [60, 60]], float)

    assert expand_box(points, 2.0, 100, 100) == (30, 30, 70, 70)
    assert expand_box(points, 10.0, 100, 100) == (0, 0, 100, 100)


def test_composite_pastes_at_the_transformed_position():
    frame = np.zeros((100, 100, 3), np.uint8)
    white = np.full((10, 10, 3), 255, np.uint8)
    solid = np.ones((10, 10), np.float32)

    drawn = composite(frame, white, solid, similarity(2, 0, 30, 40))  # 20x20 at (30, 40)

    assert drawn
    assert frame[50, 40].tolist() == [255, 255, 255]
    assert frame[10, 10].tolist() == [0, 0, 0]
    assert frame[65, 55].tolist() == [0, 0, 0]


def test_composite_respects_alpha():
    frame = np.zeros((20, 20, 3), np.uint8)
    white = np.full((20, 20, 3), 255, np.uint8)
    half = np.full((20, 20), 0.5, np.float32)

    composite(frame, white, half, similarity(1, 0, 0, 0))

    assert abs(int(frame[10, 10, 0]) - 127) <= 1


def test_composite_partly_and_fully_off_frame():
    frame = np.zeros((50, 50, 3), np.uint8)
    white = np.full((20, 20, 3), 255, np.uint8)
    solid = np.ones((20, 20), np.float32)

    assert composite(frame, white, solid, similarity(1, 0, -10, -10))  # top-left corner shows
    assert frame[5, 5].tolist() == [255, 255, 255]

    untouched = np.zeros((50, 50, 3), np.uint8)
    assert not composite(untouched, white, solid, similarity(1, 0, 500, 500))
    assert not untouched.any()


# --- meme images ------------------------------------------------------------------

def test_animated_gif_frames_and_timing(tmp_path):
    path = tmp_path / "blink.gif"
    animation = cv2.Animation()
    animation.frames = [np.full((20, 40, 3), v, np.uint8) for v in (0, 120, 240)]
    animation.durations = [100, 200, 300]
    assert cv2.imwriteanimation(str(path), animation)

    frames, durations = load_frames(path, crop=(0.5, 0, 1, 1))

    assert len(frames) == 3 and durations == [100, 200, 300]
    assert frames[0].shape[:2] == (20, 20)  # crop applied to every frame


def synthetic_face_meme(tmp_path, source="image") -> Meme:
    """A 200x200 meme: grey, with a red square in the middle of its 'face'.
    Face landmarks are spread over the middle of the image."""
    image = np.full((200, 200, 3), 90, np.uint8)
    image[90:110, 90:110] = (0, 0, 255)
    path = tmp_path / "face.png"
    cv2.imwrite(str(path), image)
    landmarks = np.zeros((478, 3), np.float32)
    landmarks[:, :2] = np.random.default_rng(1).uniform(0.3, 0.7, size=(478, 2))
    reference = Detections(face=Face(landmarks, {}), image_size=(200, 200))
    return Meme("face", "Face", path, source, "face", reference)


def test_frame_index_loops_through_durations(tmp_path):
    cutout = make_cutout(synthetic_face_meme(tmp_path))
    cutout.frames, cutout.alphas = cutout.frames * 3, cutout.alphas * 3
    cutout.durations_ms = [100, 200, 300]

    assert [cutout.frame_index(t) for t in (0, 99, 100, 299, 300, 599, 600)] == [0, 0, 1, 1, 2, 2, 0]


def test_mirrored_cutout_flips_pixels_and_swaps_point_labels(tmp_path):
    cutout = make_cutout(synthetic_face_meme(tmp_path))
    width = cutout.frames[0].shape[1]

    mirrored = cutout.mirrored()

    # Point 0 (one outer eye corner) of the mirror image is point 1 (the
    # other outer eye corner) of the original, reflected.
    assert mirrored.points[0, 0] == pytest.approx(width - cutout.points[1, 0])
    assert mirrored.points[0, 1] == pytest.approx(cutout.points[1, 1])
    np.testing.assert_array_equal(mirrored.frames[0], cutout.frames[0][:, ::-1])
    np.testing.assert_allclose(mirrored.mirrored().points, cutout.points)


# --- end to end -------------------------------------------------------------------

def live_face_at(meme: Meme, matrix: np.ndarray, width=640, height=480) -> Detections:
    """Your face = the meme's face moved by `matrix`, on a 640x480 frame."""
    meme_px = meme.reference.face.landmarks[:, :2] * 200
    live = np.zeros((478, 3), np.float32)
    live[:, :2] = apply(matrix, meme_px) / [width, height]
    return Detections(face=Face(live, {}), image_size=(width, height))


def test_meme_is_drawn_where_your_face_is(tmp_path):
    meme = synthetic_face_meme(tmp_path)
    move = similarity(scale=1.5, degrees=20, tx=250, ty=80)  # meme pixels -> frame pixels
    frame = np.zeros((480, 640, 3), np.uint8)

    drawn = MemeOverlay().draw(frame, live_face_at(meme, move), Match(meme, 0.1, False), now_ms=0)

    assert drawn
    cx, cy = apply(move, np.array([[100.0, 100.0]]))[0].round().astype(int)
    assert frame[cy, cx].tolist() == [0, 0, 255]  # the red square landed on the face
    assert not frame[5, 5].any() and not frame[470, 630].any()  # nothing elsewhere


def test_no_match_draws_nothing(tmp_path):
    overlay = MemeOverlay()
    frame = np.zeros((480, 640, 3), np.uint8)
    you = live_face_at(synthetic_face_meme(tmp_path), similarity(1, 0, 200, 100))

    assert not overlay.draw(frame, you, None)
    assert not frame.any()


# --- acted memes: fitted to a box on you -----------------------------------------

def upright_face(centre_x, centre_y, face_height, tilt_degrees=0.0) -> Detections:
    """A face whose forehead and chin are face_height apart, centred at
    (centre_x, centre_y) on a 640x480 frame, tilted clockwise on screen."""
    t = np.radians(tilt_degrees)
    up = np.array([np.sin(t), -np.cos(t)]) * face_height / 2  # centre -> forehead
    landmarks = np.zeros((478, 3), np.float32)
    landmarks[:, :2] = [centre_x, centre_y]
    landmarks[FOREHEAD, :2] = np.array([centre_x, centre_y]) + up
    landmarks[CHIN, :2] = np.array([centre_x, centre_y]) - up
    landmarks[:, :2] /= [640, 480]
    return Detections(face=Face(landmarks, {}), image_size=(640, 480))


def test_live_anchor_box_for_a_tilted_face():
    centre, size, angle = live_anchor_box(upright_face(300, 200, 100, tilt_degrees=20), "face", 640, 480)

    np.testing.assert_allclose(centre, [300, 200], atol=1e-3)
    assert size == pytest.approx(100, abs=1e-3)
    assert np.degrees(angle) == pytest.approx(20, abs=1e-3)


def test_box_transform_centres_scales_and_rotates():
    matrix = box_transform(200, 100, centre=np.array([300.0, 200.0]), size=50, angle=np.radians(90))

    np.testing.assert_allclose(apply(matrix, np.array([[100.0, 50.0]]))[0], [300, 200])  # centre
    assert transform_scale(matrix) == pytest.approx(0.25)  # longer side 200 -> 50
    # The image's "up" (towards y = 0) turns 90 degrees clockwise: to +x.
    top_middle = apply(matrix, np.array([[100.0, 0.0]]))[0]
    np.testing.assert_allclose(top_middle, [300 + 50 * 0.25, 200], atol=1e-9)


def test_acted_meme_is_drawn_centred_on_your_face(tmp_path):
    meme = synthetic_face_meme(tmp_path, source="acted")  # red square at its centre
    frame = np.zeros((480, 640, 3), np.uint8)

    drawn = MemeOverlay().draw(frame, upright_face(400, 260, 90), Match(meme, 0.1, False), now_ms=0)

    assert drawn
    assert frame[260, 400].tolist() == [0, 0, 255]
    assert not frame[5, 5].any()


def test_acted_meme_mirrors_without_points(tmp_path):
    cutout = make_cutout(synthetic_face_meme(tmp_path, source="acted"))

    mirrored = cutout.mirrored()

    assert cutout.points is None and mirrored.points is None
    np.testing.assert_array_equal(mirrored.frames[0], cutout.frames[0][:, ::-1])


def test_no_face_in_view_draws_nothing(tmp_path):
    meme = synthetic_face_meme(tmp_path)
    frame = np.zeros((480, 640, 3), np.uint8)

    assert not MemeOverlay().draw(frame, Detections(), Match(meme, 0.1, False))


def test_smoothing_eases_toward_a_jump(tmp_path):
    meme = synthetic_face_meme(tmp_path)
    overlay = MemeOverlay(smoothing=0.5)
    frame = np.zeros((480, 640, 3), np.uint8)
    match = Match(meme, 0.1, False)
    overlay.draw(frame, live_face_at(meme, similarity(1, 0, 100, 100)), match, now_ms=0)
    start_x = overlay._matrix[0, 2]  # includes the cutout's offset in the meme

    overlay.draw(frame, live_face_at(meme, similarity(1, 0, 300, 100)), match, now_ms=0)

    # You jumped 200 px right; with smoothing 0.5 the meme moves halfway.
    assert overlay._matrix[0, 2] - start_x == pytest.approx(100, abs=1e-4)
