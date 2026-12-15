"""Tests for matcher.py, on made-up memes and made-up webcam frames."""

from pathlib import Path

import numpy as np
import pytest

from memecam.detector import Detections, Face, Hand
from memecam.features import BLENDSHAPES, extract
from memecam.library import Meme
from memecam.matcher import (
    RULED_OUT,
    Matcher,
    body_distance,
    compare,
    hands_distance,
)

SCALES = {"face": 1.0, "hand": 1.0, "body": 1.0}  # keep the arithmetic readable


def face(**scores) -> Face:
    return Face(np.zeros((478, 3), np.float32), scores)


def hand(seed: int) -> Hand:
    points = np.random.default_rng(seed).uniform(0.4, 0.6, size=(21, 2))
    return Hand(np.hstack([points, np.zeros((21, 1))]).astype(np.float32), "Right", 1.0)


def meme(meme_id: str, reference: Detections) -> Meme:
    return Meme(meme_id, meme_id.title(), Path(f"{meme_id}.jpg"), "image", "auto", reference)


SMILE = Detections(face=face(mouthSmileLeft=0.9, mouthSmileRight=0.9))
SHOCK = Detections(face=face(jawOpen=0.9, eyeWideLeft=0.8, eyeWideRight=0.8))
SMIRK = Detections(face=face(mouthSmileLeft=0.9))  # one-sided


# --- part distances ---------------------------------------------------------

def test_hands_pairing_ignores_order():
    a, b = extract(Detections(hands=[hand(1), hand(2)])).hands
    assert hands_distance([a, b], [b, a]) == pytest.approx(0.0)


def test_meme_hand_you_dont_show_rules_it_out():
    one_hand = extract(Detections(hands=[hand(1)])).hands
    assert hands_distance(one_hand, []) is None


def test_body_compares_only_points_visible_in_both():
    a = np.array([[0, -1], [0.5, 0], [-0.5, 0], [1, 1], [-1, 1], [2, 2], [-2, 2]], float)
    b = a.copy()
    b[5] = [9, 9]  # wildly different left wrist...
    a_visible = np.ones(7, bool)
    b_visible = np.ones(7, bool)
    b_visible[5] = False  # ...but hidden, so it doesn't count

    assert body_distance(a, a_visible, b, b_visible) == pytest.approx(0.0)


def test_body_with_too_few_shared_points_is_skipped():
    a = np.zeros((7, 2))
    only_shoulders_and_nose = np.array([True, True, True, False, False, False, False])

    assert body_distance(a, only_shoulders_and_nose, a, np.ones(7, bool)) is None


def test_extra_hand_counts_against_a_meme_without_hands():
    reference = extract(SMILE)
    you = extract(Detections(face=SMILE.face, hands=[hand(1)]))

    # Face identical (0), hand only on your side (EXTRA_PART = 1): mean 0.5.
    assert compare(reference, you, SCALES) == pytest.approx(0.5)


def test_missing_face_rules_out_a_face_meme():
    assert compare(extract(SMILE), extract(Detections(hands=[hand(1)])), SCALES) is None


# --- the matcher --------------------------------------------------------------

def test_picks_the_closest_meme():
    matcher = Matcher([meme("smile", SMILE), meme("shock", SHOCK)])

    match = matcher.update(SHOCK)

    assert match.meme.id == "shock"
    assert match.distance == pytest.approx(0.0)


def test_mirrored_pose_still_matches():
    # The meme smirks with the left side of the mouth; you smirk with the
    # right. That's the same meme, done the other way round.
    matcher = Matcher([meme("smirk", SMIRK), meme("smile", SMILE)])

    match = matcher.update(Detections(face=face(mouthSmileRight=0.9)))

    assert match.meme.id == "smirk"
    assert match.mirrored
    assert match.distance == pytest.approx(0.0)


def test_nothing_close_enough_is_no_match():
    matcher = Matcher([meme("smile", SMILE)], threshold=0.1)

    assert matcher.update(SHOCK) is None


def test_nobody_in_view_is_no_match():
    matcher = Matcher([meme("smile", SMILE)])

    assert matcher.update(Detections()) is None
    assert matcher.ranking()[0].distance == RULED_OUT


def test_one_odd_frame_does_not_change_the_match():
    matcher = Matcher([meme("smile", SMILE), meme("shock", SHOCK)], smoothing=0.3)
    for _ in range(10):
        matcher.update(SMILE)

    match = matcher.update(SHOCK)  # a single frame of something else

    assert match.meme.id == "smile"


def test_a_held_new_pose_takes_over():
    matcher = Matcher([meme("smile", SMILE), meme("shock", SHOCK)], smoothing=0.3)
    for _ in range(10):
        matcher.update(SMILE)

    for _ in range(10):
        match = matcher.update(SHOCK)

    assert match.meme.id == "shock"


def test_near_tie_does_not_flicker():
    # Two memes almost equally far from what you're doing: hysteresis keeps
    # whichever matched first instead of switching on every tiny change.
    a = Detections(face=face(jawOpen=0.50))
    b = Detections(face=face(jawOpen=0.54))
    matcher = Matcher([meme("a", a), meme("b", b)], smoothing=1.0, switch_margin=0.1)

    first = matcher.update(Detections(face=face(jawOpen=0.51))).meme.id
    seen = {matcher.update(Detections(face=face(jawOpen=x))).meme.id
            for x in (0.53, 0.51, 0.53, 0.52)}

    assert first == "a"
    assert seen == {"a"}


def test_memes_without_reference_are_skipped():
    matcher = Matcher([meme("smile", SMILE), meme("cartoon", None)])

    assert [m.id for m in matcher.memes] == ["smile"]


def test_ranking_is_closest_first():
    matcher = Matcher([meme("smile", SMILE), meme("shock", SHOCK), meme("smirk", SMIRK)])
    matcher.update(SMILE)

    ranking = matcher.ranking(n=2)

    assert [c.meme.id for c in ranking] == ["smile", "smirk"]
    assert ranking[0].distance <= ranking[1].distance


def test_blendshape_names_cover_both_sides():
    # Guards the mirror table: each Left has a Right partner.
    lefts = {n[:-4] for n in BLENDSHAPES if n.endswith("Left")}
    rights = {n[:-5] for n in BLENDSHAPES if n.endswith("Right")}
    assert lefts == rights
