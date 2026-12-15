"""Tests for act.py: averaging a recording, the recording state machine,
and choosing which memes to act. No camera needed."""

from pathlib import Path

import numpy as np
import pytest

from memecam.act import Recorder, average_detections, choose_memes
from memecam.detector import Detections, Face, Hand, Pose
from memecam.library import Meme


def face(value: float, smile: float) -> Face:
    return Face(np.full((478, 3), value, np.float32), {"mouthSmileLeft": smile})


def hand(wrist_x: float, label: str = "Right") -> Hand:
    landmarks = np.full((21, 3), 0.5, np.float32)
    landmarks[0, 0] = wrist_x
    return Hand(landmarks, label, 0.9)


POSE = Pose(np.full((33, 3), 0.4, np.float32), np.ones(33, np.float32))


# --- averaging ------------------------------------------------------------------

def test_average_of_a_held_pose():
    samples = [Detections(face=face(0.4, 0.2), pose=POSE, image_size=(640, 480)),
               Detections(face=face(0.6, 0.6), pose=POSE, image_size=(640, 480))]

    result = average_detections(samples)

    np.testing.assert_allclose(result.face.landmarks, 0.5)
    assert result.face.blendshapes["mouthSmileLeft"] == pytest.approx(0.4)
    assert result.pose is not None and result.image_size == (640, 480)


def test_part_seen_in_too_few_frames_is_dropped():
    samples = [Detections(face=face(0.5, 0.5))] * 3 + [Detections(face=face(0.5, 0.5), pose=POSE)]

    result = average_detections(samples)  # pose in 1 of 4 frames: noise

    assert result.face is not None and result.pose is None


def test_hands_use_the_usual_count_and_are_matched_left_to_right():
    # Two hands in most frames, listed in either order; one frame has one.
    samples = [Detections(hands=[hand(0.2, "Left"), hand(0.8, "Right")]),
               Detections(hands=[hand(0.8, "Right"), hand(0.2, "Left")]),
               Detections(hands=[hand(0.3, "Left"), hand(0.7, "Right")]),
               Detections(hands=[hand(0.25, "Left")])]

    result = average_detections(samples)

    assert len(result.hands) == 2
    assert result.hands[0].landmarks[0, 0] == pytest.approx(0.7 / 3)  # (0.2+0.2+0.3)/3
    assert result.hands[1].landmarks[0, 0] == pytest.approx(2.3 / 3)
    assert [h.handedness for h in result.hands] == ["Left", "Right"]


def test_nothing_seen_gives_none():
    assert average_detections([Detections(), Detections()]) is None
    assert average_detections([]) is None


# --- the recording sequence -------------------------------------------------------

def test_recorder_counts_down_then_records_for_a_second():
    recorder = Recorder(countdown=3.0, duration=1.0)
    pose = Detections(pose=POSE)

    recorder.update(0.0, pose)
    assert recorder.state == "waiting" and recorder.samples == []

    recorder.start(now=10.0)
    recorder.update(11.0, pose)
    assert recorder.state == "countdown" and recorder.samples == []
    assert recorder.seconds_left(11.0) == pytest.approx(2.0)

    for t in (13.0, 13.5, 13.9):
        recorder.update(t, pose)
    assert recorder.state == "recording" and len(recorder.samples) == 3

    recorder.update(14.0, pose)
    assert recorder.state == "done" and len(recorder.samples) == 4


def test_start_during_a_recording_is_ignored():
    recorder = Recorder(countdown=0.0, duration=1.0)
    recorder.start(now=0.0)
    recorder.update(0.5, Detections())

    recorder.start(now=0.6)  # SPACE pressed again

    assert recorder.state == "recording" and len(recorder.samples) == 1


# --- choosing memes -----------------------------------------------------------------

def meme(meme_id, source="image", reference=None) -> Meme:
    return Meme(meme_id, meme_id, Path(__file__), source, "auto", reference)


def test_default_is_every_meme_that_needs_acting():
    library = [meme("photo", reference=Detections(face=face(0.5, 0.5))),
               meme("cartoon"), meme("acted_later", source="acted")]

    assert [m.id for m in choose_memes(library, [])] == ["cartoon", "acted_later"]


def test_named_memes_in_order_and_unknown_ids_fail():
    library = [meme("a"), meme("b")]

    assert [m.id for m in choose_memes(library, ["b", "a"])] == ["b", "a"]
    with pytest.raises(SystemExit, match="Unknown"):
        choose_memes(library, ["nope"])
