"""Download the MediaPipe model files MemeCam needs into models/.

Run once after setting up the environment:

    python scripts/download_models.py

Files that already exist are skipped, so it is safe to run again.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

# The repo root is one level up from this script, so models/ always lands in the
# same place no matter which directory you run the script from.
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

BASE_URL = "https://storage.googleapis.com/mediapipe-models"

# File name -> download URL. The "/1/" in each URL pins model version 1, so the
# app keeps behaving the same even if Google publishes a new "latest" model.
MODELS = {
    "face_landmarker.task": f"{BASE_URL}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": f"{BASE_URL}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": f"{BASE_URL}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}


def download(url: str, dest: Path) -> None:
    """Download url to dest, writing to a temporary file first.

    If the download fails halfway, only the .part file is left behind. dest
    never exists in a half-written state, so the "already exists, skip" check
    in main() can trust it.
    """
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
            while chunk := response.read(64 * 1024):
                out.write(chunk)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    failures = 0

    for name, url in MODELS.items():
        dest = MODELS_DIR / name
        if dest.exists():
            print(f"skip      {name} (already downloaded)")
            continue

        print(f"download  {name} ...", end=" ", flush=True)
        try:
            download(url, dest)
        except OSError as exc:  # network errors (URLError) are OSErrors too
            print(f"FAILED: {exc}")
            failures += 1
        else:
            print(f"ok ({dest.stat().st_size / 1_000_000:.1f} MB)")

    if failures:
        print(f"\n{failures} model(s) failed to download.", file=sys.stderr)
        return 1
    print(f"\nModels are in {MODELS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
