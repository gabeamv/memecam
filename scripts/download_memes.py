"""Download a starter set of meme templates into memes/.

    python scripts/download_memes.py

The images are blank templates (no caption text) from Imgflip's public list of
popular memes (https://api.imgflip.com/get_memes). They are hand-picked to
have one clear face, hand or body pose, so they are useful for testing the
meme library. Files that already exist are skipped.

The memes are split by how we expect MemeCam to get each one's reference pose:
- PHOTO memes: real people, so MediaPipe should detect landmarks in the image.
- CARTOON memes: drawings, puppets and animals. MediaPipe probably won't read
  these, so they test the act-it-out path.
These are expectations, not facts: the library step will report what
MediaPipe actually finds in each image.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MEMES_DIR = Path(__file__).resolve().parent.parent / "memes"

# file stem -> (display name, template URL, what makes it a good test case)
PHOTO_MEMES = {
    "disaster_girl": ("Disaster Girl", "https://i.imgflip.com/23ls.jpg",
                      "face: knowing smirk"),
    "hide_the_pain_harold": ("Hide the Pain Harold", "https://i.imgflip.com/gk5el.jpg",
                             "face: forced smile"),
    "bad_luck_brian": ("Bad Luck Brian", "https://i.imgflip.com/1bip.jpg",
                       "face: awkward grin"),
    "laughing_leo": ("Laughing Leo", "https://i.imgflip.com/4acd7j.png",
                     "face: big laugh"),
    "something_of_a_scientist": ("You know, I'm something of a scientist myself",
                                 "https://i.imgflip.com/27qxmb.jpg",
                                 "face: smug, eyebrows"),
    "roll_safe": ("Roll Safe Think About It", "https://i.imgflip.com/1h7in3.jpg",
                  "hand + face: finger to temple"),
    "leo_cheers": ("Leonardo Dicaprio Cheers", "https://i.imgflip.com/39t1o.jpg",
                   "hand + face: raised glass, smile"),
    "ancient_aliens": ("Ancient Aliens", "https://i.imgflip.com/26am.jpg",
                       "hands + face: explaining gesture"),
    "absolute_cinema": ("Absolute Cinema", "https://i.imgflip.com/8d317n.png",
                        "hands / body: both hands raised"),
    "oprah_you_get_a": ("Oprah You Get A", "https://i.imgflip.com/gtj5t.jpg",
                        "body: arms flung out wide"),
}

CARTOON_MEMES = {
    "surprised_pikachu": ("Surprised Pikachu", "https://i.imgflip.com/2kbn1e.jpg",
                          "cartoon: mouth wide open"),
    "mocking_spongebob": ("Mocking Spongebob", "https://i.imgflip.com/1otk96.jpg",
                          "cartoon: mocking face, body bent"),
    "futurama_fry": ("Futurama Fry", "https://i.imgflip.com/1bgw.jpg",
                     "cartoon: suspicious squint"),
    "monkey_puppet": ("Monkey Puppet", "https://i.imgflip.com/2gnnjh.jpg",
                      "puppet: awkward side-eye"),
}

MEMES = {**PHOTO_MEMES, **CARTOON_MEMES}

# i.imgflip.com answers 403 Forbidden to urllib's default "Python-urllib/3.x"
# User-Agent (a common anti-scraper rule). Naming our client is enough.
USER_AGENT = "memecam-downloader/0.1"


def download(url: str, dest: Path) -> None:
    """Download url to dest via a temporary .part file (see download_models.py
    for why). Duplicated rather than shared: both scripts run standalone, and
    importing from one script into another would need sys.path workarounds."""
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            while chunk := response.read(64 * 1024):
                out.write(chunk)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    MEMES_DIR.mkdir(exist_ok=True)
    failures = 0

    for stem, (name, url, _why) in MEMES.items():
        # Keep the template's own extension (.jpg / .png).
        dest = MEMES_DIR / (stem + Path(url).suffix)
        if dest.exists():
            print(f"skip      {dest.name}")
            continue

        print(f"download  {dest.name:<32} {name} ...", end=" ", flush=True)
        try:
            download(url, dest)
        except OSError as exc:
            print(f"FAILED: {exc}")
            failures += 1
        else:
            print(f"ok ({dest.stat().st_size / 1000:.0f} KB)")

    if failures:
        print(f"\n{failures} meme(s) failed to download.", file=sys.stderr)
        return 1
    print(f"\n{len(MEMES)} memes in {MEMES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
