"""Tests for library.py. A FakeDetector stands in for MediaPipe, and memes
are tiny images written into pytest's tmp_path, so no models are needed."""

import json
import os

import cv2
import numpy as np
import pytest

from memecam.detector import Detections, Face, Hand, Pose
from memecam.library import (
    Meme,
    build_library,
    detections_from_dict,
    detections_to_dict,
    load_config,
    load_library,
    reference_path,
    resolve_anchor,
    save_acted,
    save_config,
    save_reference,
    sync_config,
)

FACE = Face(np.full((478, 3), 0.5, np.float32), {"jawOpen": 0.8, "mouthSmileLeft": 0.1})
HAND = Hand(np.full((21, 3), 0.25, np.float32), "Right", 0.9)
POSE = Pose(np.full((33, 3), 0.4, np.float32), np.ones(33, np.float32))


class FakeDetector:
    """Returns canned Detections per image, chosen by the image's width."""

    def __init__(self, by_width: dict[int, Detections]):
        self.by_width = by_width
        self.calls = 0

    def detect(self, frame_bgr):
        self.calls += 1
        return self.by_width.get(frame_bgr.shape[1], Detections())


def write_image(path, width=32):
    cv2.imwrite(str(path), np.zeros((16, width, 3), np.uint8))


def quiet(*_):
    pass


# --- serialization ----------------------------------------------------------

def test_detections_round_trip_through_json():
    original = Detections(face=FACE, hands=[HAND], pose=POSE, image_size=(640, 480))

    text = json.dumps(detections_to_dict(original))
    restored = detections_from_dict(json.loads(text))

    np.testing.assert_allclose(restored.face.landmarks, FACE.landmarks)
    assert restored.face.blendshapes == pytest.approx(FACE.blendshapes)
    assert restored.hands[0].handedness == "Right"
    np.testing.assert_allclose(restored.pose.visibility, POSE.visibility)
    assert restored.image_size == (640, 480)


def test_empty_detections_round_trip():
    restored = detections_from_dict(detections_to_dict(Detections()))

    assert restored.face is None and restored.hands == [] and restored.pose is None
    assert restored.image_size is None


# --- anchors and status -----------------------------------------------------

@pytest.mark.parametrize("reference, expected", [
    (Detections(face=FACE, hands=[HAND], pose=POSE), "face"),
    (Detections(hands=[HAND], pose=POSE), "hand"),
    (Detections(pose=POSE), "body"),
    (Detections(), None),
    (None, None),
])
def test_auto_anchor_prefers_face_then_hand_then_body(reference, expected):
    assert resolve_anchor("auto", reference) == expected


def test_explicit_anchor_wins():
    assert resolve_anchor("hand", Detections(face=FACE, hands=[HAND])) == "hand"


def test_status(tmp_path):
    image = tmp_path / "m.jpg"
    write_image(image)

    def meme(**kw):
        defaults = dict(id="m", name="M", path=image, source="image",
                        anchor_setting="auto", reference=Detections(face=FACE))
        return Meme(**{**defaults, **kw})

    assert meme().status == "ready"
    assert meme(path=tmp_path / "gone.jpg").status == "missing file"
    assert meme(reference=None).status == "nothing detected: act it out"
    assert meme(source="acted", reference=None).status == "not acted yet"
    # Forced to "hand", but only a face was found.
    assert meme(anchor_setting="hand").status == "no hand in reference"


# --- memes.json -------------------------------------------------------------

def test_sync_adds_new_images_and_keeps_user_edits():
    config = {"cat": {"name": "My Cat", "file": "cat.jpg", "source": "acted", "anchor": "face"}}

    added = sync_config(config, ["cat.jpg", "roll_safe.png"])

    assert added == ["roll_safe"]
    assert config["cat"]["name"] == "My Cat"  # untouched
    assert config["roll_safe"] == {
        "name": "Roll Safe", "file": "roll_safe.png", "source": "image", "anchor": "auto",
    }


def test_sync_handles_same_stem_different_extension():
    config = {}

    sync_config(config, ["cat.jpg", "cat.png"])

    assert {e["file"] for e in config.values()} == {"cat.jpg", "cat.png"}


def test_config_typo_is_rejected(tmp_path):
    save_config(tmp_path, {"m": {"name": "M", "file": "m.jpg", "source": "image", "anchor": "hnad"}})

    with pytest.raises(ValueError, match="anchor"):
        load_config(tmp_path)


# --- building ---------------------------------------------------------------

def test_build_detects_new_images_and_reports_undetected(tmp_path):
    write_image(tmp_path / "photo.jpg", width=32)
    write_image(tmp_path / "cartoon.png", width=48)
    detector = FakeDetector({32: Detections(face=FACE)})  # nothing for width 48

    memes = {m.id: m for m in build_library(detector, tmp_path, log=quiet)}

    assert memes["photo"].ready and memes["photo"].anchor == "face"
    assert memes["cartoon"].status == "nothing detected: act it out"
    assert json.loads((tmp_path / "memes.json").read_text())["photo"]["source"] == "image"


def test_build_remembers_when_nothing_was_found(tmp_path):
    write_image(tmp_path / "cartoon.png")
    detector = FakeDetector({})  # finds nothing in anything

    build_library(detector, tmp_path, log=quiet)
    memes = build_library(detector, tmp_path, log=quiet)

    assert detector.calls == 1  # not re-run on the second build
    assert memes[0].reference is None
    assert memes[0].status == "nothing detected: act it out"


def test_build_skips_unchanged_and_redoes_changed_images(tmp_path):
    image = tmp_path / "photo.jpg"
    write_image(image)
    detector = FakeDetector({32: Detections(face=FACE)})
    build_library(detector, tmp_path, log=quiet)
    assert detector.calls == 1

    build_library(detector, tmp_path, log=quiet)
    assert detector.calls == 1  # unchanged: skipped

    ref_mtime = reference_path(tmp_path, "photo").stat().st_mtime
    os.utime(image, (ref_mtime + 10, ref_mtime + 10))  # image edited later
    build_library(detector, tmp_path, log=quiet)
    assert detector.calls == 2

    build_library(detector, tmp_path, force=True, log=quiet)
    assert detector.calls == 3


def test_reference_from_before_image_sizes_is_redone(tmp_path):
    write_image(tmp_path / "photo.jpg")
    detector = FakeDetector({32: Detections(face=FACE)})
    build_library(detector, tmp_path, log=quiet)
    # Rewrite the reference the way the old format stored it: no image_size.
    path = reference_path(tmp_path, "photo")
    data = json.loads(path.read_text())
    del data["image_size"]
    path.write_text(json.dumps(data))

    build_library(detector, tmp_path, log=quiet)
    build_library(detector, tmp_path, log=quiet)

    assert detector.calls == 2  # redone once, then up to date again


def test_crop_cuts_the_image_and_changing_it_triggers_redetection(tmp_path):
    write_image(tmp_path / "two_panel.jpg", width=40)  # 40 wide, 16 high
    # The right half of the image is 20 wide: only that crop finds a face.
    detector = FakeDetector({20: Detections(face=FACE)})
    build_library(detector, tmp_path, log=quiet)
    assert load_library(tmp_path)[0].reference is None

    config = load_config(tmp_path)
    config["two_panel"]["crop"] = [0.5, 0, 1, 1]
    save_config(tmp_path, config)
    memes = build_library(detector, tmp_path, log=quiet)  # no force needed

    assert detector.calls == 2
    assert memes[0].ready and memes[0].crop == (0.5, 0.0, 1.0, 1.0)


@pytest.mark.parametrize("bad_crop", [[0, 0, 1], [0.5, 0, 0.2, 1], [0, 0, 1.5, 1], "top"])
def test_invalid_crop_is_rejected(tmp_path, bad_crop):
    save_config(tmp_path, {"m": {"name": "M", "file": "m.jpg", "source": "image",
                                 "anchor": "auto", "crop": bad_crop}})

    with pytest.raises(ValueError, match="crop"):
        load_config(tmp_path)


def test_acted_reference_is_kept_and_image_reference_ignored(tmp_path):
    write_image(tmp_path / "pikachu.jpg")
    detector = FakeDetector({32: Detections(pose=POSE)})
    build_library(detector, tmp_path, log=quiet)

    # Switch the meme to acted: the old image reference must not count.
    config = load_config(tmp_path)
    config["pikachu"]["source"] = "acted"
    save_config(tmp_path, config)
    assert load_library(tmp_path)[0].status == "not acted yet"

    # Once acted, building again leaves it alone.
    save_reference(tmp_path, "pikachu", Detections(face=FACE), "acted")
    memes = build_library(detector, tmp_path, force=True, log=quiet)
    assert memes[0].ready and memes[0].reference.face is not None


def test_save_acted_switches_the_meme_to_acted(tmp_path):
    write_image(tmp_path / "pikachu.jpg")
    build_library(FakeDetector({}), tmp_path, log=quiet)  # cartoon: nothing found

    save_acted(tmp_path, "pikachu", Detections(face=FACE, image_size=(640, 480)))
    memes = build_library(FakeDetector({}), tmp_path, force=True, log=quiet)

    assert load_config(tmp_path)["pikachu"]["source"] == "acted"
    assert memes[0].ready and memes[0].reference.image_size == (640, 480)


def test_save_acted_needs_a_known_meme(tmp_path):
    save_config(tmp_path, {})

    with pytest.raises(KeyError, match="memecam.library"):
        save_acted(tmp_path, "ghost", Detections(face=FACE))
