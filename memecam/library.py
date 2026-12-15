"""The meme library: which memes exist, and each one's reference pose.

A meme's *reference* is the landmarks that mean "doing this meme". It is a
regular `Detections`, so the matcher can treat your webcam pose and a meme's
reference pose the same way.

Files under memes/:

    memes/
      disaster_girl.jpg        meme images (any of IMAGE_EXTENSIONS)
      memes.json               settings, one entry per meme (edit freely)
      references/<id>.json     generated landmark data, one file per meme
      preview/<id>.jpg         annotated images from --preview (not in git)

memes.json entry:

    "disaster_girl": {
      "name":   "Disaster Girl",
      "file":   "disaster_girl.jpg",
      "source": "image",     # where the reference comes from:
                             #   "image": detected in the meme by MediaPipe
                             #   "acted": recorded from you on camera
      "anchor": "auto",      # where to draw it on you: "face" | "hand" |
                             #   "body", or "auto" to pick from the reference
      "crop": [0, 0.5, 1, 1] # optional: use only this part of the image,
                             #   as [left, top, right, bottom] fractions.
                             #   For multi-panel memes: pick one panel.
    }

Command line (from the repo root):

    python -m memecam.library             # detect new/changed memes, print table
    python -m memecam.library --force     # re-detect every "image" meme
    python -m memecam.library --preview   # also draw what was found, into preview/
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from memecam.detector import Detections, Detector, Face, Hand, Pose

MEMES_DIR = Path(__file__).resolve().parent.parent / "memes"
CONFIG_NAME = "memes.json"
REFERENCES_DIR_NAME = "references"
PREVIEW_DIR_NAME = "preview"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
SOURCES = ("image", "acted")
ANCHORS = ("face", "hand", "body")

# 5 decimal places of a normalized coordinate is 1/100,000 of the image:
# far below a pixel, and it keeps the JSON files compact.
DECIMALS = 5


# --------------------------------------------------------------------------
# Detections <-> JSON
# --------------------------------------------------------------------------

def _round_list(array: np.ndarray) -> list:
    return np.round(array.astype(float), DECIMALS).tolist()


def detections_to_dict(d: Detections) -> dict:
    """Convert to plain lists/dicts/floats, which json can write."""
    return {
        "face": None if d.face is None else {
            "landmarks": _round_list(d.face.landmarks),
            "blendshapes": {k: round(v, DECIMALS) for k, v in d.face.blendshapes.items()},
        },
        "hands": [
            {
                "landmarks": _round_list(h.landmarks),
                "handedness": h.handedness,
                "score": round(h.score, DECIMALS),
            }
            for h in d.hands
        ],
        "pose": None if d.pose is None else {
            "landmarks": _round_list(d.pose.landmarks),
            "visibility": _round_list(d.pose.visibility),
        },
        "image_size": None if d.image_size is None else list(d.image_size),
    }


def detections_from_dict(data: dict) -> Detections:
    """Inverse of detections_to_dict."""
    def arr(values) -> np.ndarray:
        return np.asarray(values, dtype=np.float32)

    face = data.get("face")
    pose = data.get("pose")
    size = data.get("image_size")
    return Detections(
        face=None if face is None else Face(arr(face["landmarks"]), dict(face["blendshapes"])),
        hands=[Hand(arr(h["landmarks"]), h["handedness"], float(h["score"]))
               for h in data.get("hands", [])],
        pose=None if pose is None else Pose(arr(pose["landmarks"]), arr(pose["visibility"])),
        image_size=None if size is None else (int(size[0]), int(size[1])),
    )


def has_part(d: Detections, anchor: str) -> bool:
    """Does the reference contain the body part this anchor needs?"""
    return {"face": d.face is not None, "hand": bool(d.hands), "body": d.pose is not None}[anchor]


def is_empty(d: Detections) -> bool:
    return d.face is None and not d.hands and d.pose is None


# --------------------------------------------------------------------------
# The Meme type
# --------------------------------------------------------------------------

def resolve_anchor(setting: str, reference: Detections | None) -> str | None:
    """Turn the anchor setting into an actual anchor.

    "auto" picks the most specific part the reference has: face, then hand,
    then body. A face is the most common meme subject, and a hand or body
    reference usually also contains a face, so face-first matches what most
    memes are "about". Override per meme in memes.json when it's wrong.
    """
    if setting != "auto":
        return setting
    if reference is None:
        return None
    for anchor in ANCHORS:
        if has_part(reference, anchor):
            return anchor
    return None


Crop = tuple[float, float, float, float]  # left, top, right, bottom, in [0, 1]


def crop_image(image: np.ndarray, crop: Crop | None) -> np.ndarray:
    """Cut out the crop region. Landmarks detected in the result are
    normalized to the *crop*, which is also what the overlay will draw."""
    if crop is None:
        return image
    h, w = image.shape[:2]
    left, top, right, bottom = crop
    return image[round(top * h):round(bottom * h), round(left * w):round(right * w)]


def load_meme_image(path: Path, crop: Crop | None = None) -> np.ndarray | None:
    """BGR image (first frame for GIFs), cropped; None if unreadable."""
    image = cv2.imread(str(path))
    return None if image is None else crop_image(image, crop)


@dataclass
class Meme:
    id: str
    name: str
    path: Path
    source: str                      # "image" | "acted"
    anchor_setting: str              # "auto" | "face" | "hand" | "body"
    reference: Detections | None     # None until detected or acted
    crop: Crop | None = None

    @property
    def anchor(self) -> str | None:
        return resolve_anchor(self.anchor_setting, self.reference)

    @property
    def status(self) -> str:
        if not self.path.exists():
            return "missing file"
        if self.reference is None:
            if self.source == "image":
                return "nothing detected: act it out"
            return "not acted yet"
        if self.anchor is None or not has_part(self.reference, self.anchor):
            return f"no {self.anchor or 'anchor'} in reference"
        return "ready"

    @property
    def ready(self) -> bool:
        return self.status == "ready"


# --------------------------------------------------------------------------
# memes.json (settings)
# --------------------------------------------------------------------------

def default_entry(filename: str) -> dict:
    stem = Path(filename).stem
    return {
        "name": stem.replace("_", " ").title(),
        "file": filename,
        "source": "image",
        "anchor": "auto",
    }


def sync_config(config: dict, image_files: list[str]) -> list[str]:
    """Add an entry for every image that has none. Returns the new ids.

    Entries are never removed, even when their image is gone: they may hold
    settings or an acted reference you'd want back. They show up in the
    table as "missing file" instead.
    """
    known_files = {entry["file"] for entry in config.values()}
    added = []
    for filename in sorted(image_files):
        if filename in known_files:
            continue
        meme_id = Path(filename).stem
        if meme_id in config:  # e.g. both cat.jpg and cat.png exist
            meme_id = f"{meme_id}_{Path(filename).suffix.lstrip('.')}"
        config[meme_id] = default_entry(filename)
        added.append(meme_id)
    return added


def validate_entry(meme_id: str, entry: dict) -> None:
    """Fail loudly on a typo in memes.json instead of misbehaving later."""
    if entry.get("source") not in SOURCES:
        raise ValueError(f"{meme_id}: source must be one of {SOURCES}, not {entry.get('source')!r}")
    if entry.get("anchor") not in ("auto", *ANCHORS):
        raise ValueError(f"{meme_id}: anchor must be 'auto' or one of {ANCHORS}, not {entry.get('anchor')!r}")
    crop = entry.get("crop")
    if crop is not None:
        valid = (
            isinstance(crop, list) and len(crop) == 4
            and all(isinstance(v, (int, float)) for v in crop)
            and 0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1
        )
        if not valid:
            raise ValueError(
                f"{meme_id}: crop must be [left, top, right, bottom] with "
                f"0 <= left < right <= 1 and 0 <= top < bottom <= 1, not {crop!r}"
            )


def entry_crop(entry: dict) -> Crop | None:
    crop = entry.get("crop")
    return None if crop is None else tuple(float(v) for v in crop)


def load_config(memes_dir: Path) -> dict:
    path = memes_dir / CONFIG_NAME
    if not path.exists():
        return {}
    config = json.loads(path.read_text(encoding="utf-8"))
    for meme_id, entry in config.items():
        validate_entry(meme_id, entry)
    return config


def save_config(memes_dir: Path, config: dict) -> None:
    text = json.dumps(dict(sorted(config.items())), indent=2, ensure_ascii=False)
    (memes_dir / CONFIG_NAME).write_text(text + "\n", encoding="utf-8")


def list_images(memes_dir: Path) -> list[str]:
    return [p.name for p in memes_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]


# --------------------------------------------------------------------------
# references/<id>.json (generated landmark data)
# --------------------------------------------------------------------------

def reference_path(memes_dir: Path, meme_id: str) -> Path:
    return memes_dir / REFERENCES_DIR_NAME / f"{meme_id}.json"


def save_reference(
    memes_dir: Path, meme_id: str, detections: Detections, source: str,
    crop: Crop | None = None,
) -> None:
    path = reference_path(memes_dir, meme_id)
    path.parent.mkdir(exist_ok=True)
    # The crop is recorded so that editing it in memes.json triggers
    # re-detection (see needs_detection).
    data = {"source": source, "crop": None if crop is None else list(crop),
            **detections_to_dict(detections)}
    # No indentation: thousands of numbers, one per line, would be unreadable
    # anyway. memes.json is the file meant for humans.
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def _read_reference_file(memes_dir: Path, meme_id: str, source: str) -> dict | None:
    """The raw reference file contents, if it exists and matches the source.

    The source check matters when you switch a meme from "image" to "acted":
    the old image reference must not be used as if you had acted it.
    """
    path = reference_path(memes_dir, meme_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if data.get("source") == source else None


def load_reference(memes_dir: Path, meme_id: str, source: str) -> Detections | None:
    """The stored reference, or None if there is none (or it is empty)."""
    data = _read_reference_file(memes_dir, meme_id, source)
    if data is None:
        return None
    detections = detections_from_dict(data)
    return None if is_empty(detections) else detections


def save_acted(memes_dir: Path, meme_id: str, detections: Detections) -> None:
    """Store your recorded pose as the meme's reference, and switch the meme
    to source "acted" in memes.json so that the library uses it (and a
    build never overwrites it)."""
    config = load_config(memes_dir)
    if meme_id not in config:
        raise KeyError(f"{meme_id} is not in {CONFIG_NAME}. Run: python -m memecam.library")
    save_reference(memes_dir, meme_id, detections, "acted")
    config[meme_id]["source"] = "acted"
    save_config(memes_dir, config)


# --------------------------------------------------------------------------
# Loading and building
# --------------------------------------------------------------------------

def load_library(memes_dir: Path = MEMES_DIR) -> list[Meme]:
    """Read the library from disk. Fast: runs no models."""
    config = load_config(memes_dir)
    return [
        Meme(
            id=meme_id,
            name=entry["name"],
            path=memes_dir / entry["file"],
            source=entry["source"],
            anchor_setting=entry["anchor"],
            reference=load_reference(memes_dir, meme_id, entry["source"]),
            crop=entry_crop(entry),
        )
        for meme_id, entry in sorted(config.items())
    ]


class DetectsImages(Protocol):
    """Anything with a detect(image) method. In practice an image-mode
    Detector; in tests, a fake that returns canned Detections."""
    def detect(self, frame_bgr: np.ndarray) -> Detections: ...


def needs_detection(memes_dir: Path, meme_id: str, image_path: Path, crop: Crop | None) -> bool:
    """True if the image was never processed, or it or its crop changed since,
    or the reference was saved in an older format.

    "Processed" includes "looked, found nothing": that is saved as an empty
    reference, so undetectable memes aren't re-run on every build.
    """
    data = _read_reference_file(memes_dir, meme_id, "image")
    if data is None:
        return True
    # Written before image sizes were recorded: the matcher needs the size,
    # so redo it. Checking for the key (rather than a None value) means a
    # file from the current format is never redone for this reason.
    if "image_size" not in data:
        return True
    stored_crop = data.get("crop")
    if (None if stored_crop is None else tuple(stored_crop)) != crop:
        return True
    ref = reference_path(memes_dir, meme_id)
    return image_path.stat().st_mtime > ref.stat().st_mtime


def build_library(
    detector: DetectsImages,
    memes_dir: Path = MEMES_DIR,
    force: bool = False,
    log=print,
) -> list[Meme]:
    """Add new images to memes.json and detect references where needed.

    Only "image"-source memes are detected. Acted references are never
    touched here: they can't be regenerated from the image.
    """
    config = load_config(memes_dir)
    for meme_id in sync_config(config, list_images(memes_dir)):
        log(f"new meme: {meme_id}")
    save_config(memes_dir, config)

    for meme_id, entry in sorted(config.items()):
        image_path = memes_dir / entry["file"]
        if entry["source"] != "image" or not image_path.exists():
            continue
        crop = entry_crop(entry)
        if not force and not needs_detection(memes_dir, meme_id, image_path, crop):
            continue

        image = load_meme_image(image_path, crop)
        if image is None:
            log(f"{meme_id}: could not read {image_path.name}")
            continue
        detections = detector.detect(image)
        # Saved even when empty, to remember that this image was processed.
        save_reference(memes_dir, meme_id, detections, "image", crop)
        found = describe_parts(detections) if not is_empty(detections) else "nothing"
        log(f"{meme_id}: found {found}")

    return load_library(memes_dir)


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def describe_parts(reference: Detections | None) -> str:
    if reference is None:
        return "-"
    parts = []
    if reference.face is not None:
        parts.append("face")
    if reference.hands:
        parts.append(f"{len(reference.hands)} hand" + ("s" if len(reference.hands) > 1 else ""))
    if reference.pose is not None:
        parts.append("body")
    return ", ".join(parts) or "-"


def format_table(memes: list[Meme]) -> str:
    rows = [("meme", "source", "anchor", "found", "status")]
    for m in memes:
        anchor = m.anchor or "-"
        if m.anchor_setting == "auto" and m.anchor:
            anchor += " (auto)"
        rows.append((m.id, m.source, anchor, describe_parts(m.reference), m.status))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    ready = sum(m.ready for m in memes)
    lines.append(f"\n{ready} of {len(memes)} memes ready")
    return "\n".join(lines)


def write_previews(memes: list[Meme], memes_dir: Path = MEMES_DIR) -> Path:
    """Save each meme with its reference landmarks drawn on it."""
    from memecam.drawing import draw_detections  # only needed here

    out_dir = memes_dir / PREVIEW_DIR_NAME
    out_dir.mkdir(exist_ok=True)
    for m in memes:
        image = load_meme_image(m.path, m.crop) if m.path.exists() else None
        if image is None:
            continue
        # Only image references line up with the meme's pixels. An acted
        # reference is *your* pose, so drawing it on the meme would be wrong.
        if m.reference is not None and m.source == "image":
            draw_detections(image, m.reference)
        label = f"{m.id}: {m.status}"
        cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{m.id}.jpg"), image)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the MemeCam meme library")
    parser.add_argument("--force", action="store_true", help="re-detect every image meme")
    parser.add_argument("--preview", action="store_true",
                        help=f"save annotated images into memes/{PREVIEW_DIR_NAME}/")
    args = parser.parse_args()

    MEMES_DIR.mkdir(exist_ok=True)
    with Detector(mode="image") as detector:
        memes = build_library(detector, MEMES_DIR, force=args.force)
    print()
    print(format_table(memes))
    if args.preview:
        print(f"Previews written to {write_previews(memes)}")


if __name__ == "__main__":
    main()
