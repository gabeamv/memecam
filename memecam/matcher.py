"""Find the meme whose reference pose is closest to what the webcam sees.

This is one-shot nearest-neighbour classification: each meme has exactly one
example (its reference), and the answer is the meme whose example is nearest
in feature space, or "no match" if even the nearest is too far away.

How one meme is compared with you:

1. Every part the meme's reference has is compared: face, hands, body.
   - Face or hands the meme has but you aren't showing: the meme is ruled
     out. Roll Safe without a raised hand is not Roll Safe.
   - Face or hands you show but the meme doesn't have: that part counts as
     EXTRA_PART (1.0, "unrelated"). Without this, a meme with fewer parts
     is never tested on the hand you're holding up, and wins unfairly
     against one that has the hand. It is a penalty rather than a veto
     because a hand can drift into view by accident.
   - Body: compared only when both sides have it, over the points visible in
     both. Memes are often cropped at the chest, and a webcam at a desk
     often cuts off an elbow, so a missing body point means "unknown", not
     "different".
2. Each part's distance is divided by that part's typical scale (PART_SCALES)
   so a face difference and a hand difference are in the same units, and the
   results are averaged.
3. Steps 1-2 are done twice: against the meme and against its mirror image.
   The smaller distance counts. Your webcam view is mirrored and memes
   aren't, so which way round is "right" is ambiguous; this sidesteps it.

Over time (Matcher.update):

- Each meme's distance is smoothed with an exponential moving average, so one
  noisy frame can't change the answer.
- Hysteresis: the current match is kept until another meme is closer by at
  least SWITCH_MARGIN. Without it, two memes at almost the same distance
  would make the answer flicker between them on every frame.

Stage 2 will replace this with a trained classifier behind the same
interface: update(Detections) -> Match | None.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from memecam.detector import Detections
from memecam.features import L_SHOULDER, R_SHOULDER, Features, extract, mirror
from memecam.library import Meme, load_library

# Typical distance between two *different* memes, per part: the median over
# all pairs of starter memes (45 face pairs, 10 hand pairs, 26 body pairs).
# Dividing by these puts all parts on one scale, where ~1.0 means "as
# different as two unrelated memes". Re-measure with
# `python -m memecam.matcher` after changing the library a lot.
PART_SCALES = {"face": 0.21, "hand": 1.0, "body": 0.36}

# Scaled distance above which nothing matches. A starting guess: below the
# ~1.0 of unrelated memes, with room for how imperfectly a person copies a
# meme. Tune it live with the `m` key in the app (docs/usage.md).
DEFAULT_THRESHOLD = 0.8
SMOOTHING = 0.3          # EMA weight of the newest frame (1.0 = no smoothing)
SWITCH_MARGIN = 0.1      # how much closer a rival must be to take over
RULED_OUT = 3.0          # stands in for "can't match" inside the average, and
                         # caps outliers so one bad frame can't dominate it
MIN_SHARED_BODY_POINTS = 2  # beyond the shoulders, to compare bodies at all
EXTRA_PART = 1.0         # distance charged for a face or hand you show that
                         # the meme doesn't have ("as different as unrelated")


# --------------------------------------------------------------------------
# Distances between features (pure functions)
# --------------------------------------------------------------------------

def face_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Root mean square difference of the blendshape scores.

    RMS rather than the plain Euclidean norm, so the value doesn't depend on
    how many blendshapes there are: it reads as "typical difference per
    expression score".
    """
    return float(np.sqrt(np.mean((a - b) ** 2)))


def point_distance(a: np.ndarray, b: np.ndarray) -> float:
    """RMS distance between corresponding points of two (N, 2) arrays."""
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def hands_distance(reference: list[np.ndarray], live: list[np.ndarray]) -> float | None:
    """Best pairing of the reference's hands with yours; None if you show
    fewer hands than the meme has.

    Pairing ignores the Left/Right labels: they are unreliable on mirrored
    frames and in photos, and the mirror comparison already covers which
    hand is which. Instead every way of assigning your hands to the meme's
    is tried (at most 2 x 1 = 2 ways) and the best is kept.
    """
    if len(live) < len(reference):
        return None
    if not reference:
        return 0.0
    return min(
        float(np.mean([point_distance(r, l) for r, l in zip(reference, chosen)]))
        for chosen in permutations(live, len(reference))
    )


def body_distance(
    a: np.ndarray, a_visible: np.ndarray, b: np.ndarray, b_visible: np.ndarray,
) -> float | None:
    """RMS distance over the points visible in both; None if too few are."""
    shared = a_visible & b_visible
    beyond_shoulders = shared.copy()
    beyond_shoulders[[L_SHOULDER, R_SHOULDER]] = False
    if beyond_shoulders.sum() < MIN_SHARED_BODY_POINTS:
        return None
    return point_distance(a[shared], b[shared])


def compare(
    reference: Features, live: Features, scales: dict[str, float] = PART_SCALES,
) -> float | None:
    """Scaled distance from a meme's reference to you; None if ruled out."""
    parts = []
    if reference.face is not None:
        if live.face is None:
            return None
        parts.append(face_distance(reference.face, live.face) / scales["face"])
    elif live.face is not None:
        parts.append(EXTRA_PART)
    if reference.hands:
        d = hands_distance(reference.hands, live.hands)
        if d is None:
            return None
        parts.append(d / scales["hand"])
    elif live.hands:
        parts.append(EXTRA_PART)
    if reference.body is not None and live.body is not None:
        d = body_distance(reference.body, reference.body_visible, live.body, live.body_visible)
        if d is not None:
            parts.append(d / scales["body"])
    if not parts:
        return None
    return float(np.mean(parts))


# --------------------------------------------------------------------------
# The matcher
# --------------------------------------------------------------------------

@dataclass
class Match:
    meme: Meme
    distance: float   # smoothed, scaled: 0 = identical, ~1 = unrelated
    mirrored: bool    # True if you match the meme's mirror image better


@dataclass
class Candidate:
    """One meme's standing this frame, for the on-screen ranking."""
    meme: Meme
    distance: float   # smoothed; RULED_OUT if it can't match


class Matcher:
    def __init__(
        self,
        memes: list[Meme],
        threshold: float = DEFAULT_THRESHOLD,
        smoothing: float = SMOOTHING,
        switch_margin: float = SWITCH_MARGIN,
        scales: dict[str, float] = PART_SCALES,
    ) -> None:
        """memes: those to match against. Memes without a reference are
        skipped (pass load_library()'s output as is, or only the ready ones).
        """
        self.memes = [m for m in memes if m.reference is not None]
        self.threshold = threshold
        self.smoothing = smoothing
        self.switch_margin = switch_margin
        self.scales = scales
        # Reference features never change, so compute them (and their mirror
        # images) once here rather than on every frame.
        self._references = {}
        for m in self.memes:
            features = extract(m.reference)
            self._references[m.id] = (features, mirror(features))
        self._smoothed: dict[str, float] = {}
        self._mirrored: dict[str, bool] = {}
        self._current: str | None = None

    def distances(self, detections: Detections) -> dict[str, tuple[float | None, bool]]:
        """Raw (unsmoothed) distance to every meme, with whether the mirror
        image was the closer one. No state: the same input, the same answer.
        """
        live = extract(detections)
        result = {}
        for meme_id, (plain, mirrored) in self._references.items():
            d_plain = compare(plain, live, self.scales)
            d_mirror = compare(mirrored, live, self.scales)
            options = [(d, is_mirror) for d, is_mirror in ((d_plain, False), (d_mirror, True))
                       if d is not None]
            result[meme_id] = min(options) if options else (None, False)
        return result

    def update(self, detections: Detections) -> Match | None:
        """Feed one frame; get the current match (smoothed), or None."""
        for meme_id, (d, is_mirror) in self.distances(detections).items():
            value = RULED_OUT if d is None else min(d, RULED_OUT)
            previous = self._smoothed.get(meme_id)
            if previous is None:
                self._smoothed[meme_id] = value
            else:
                self._smoothed[meme_id] = previous + self.smoothing * (value - previous)
            self._mirrored[meme_id] = is_mirror

        if not self._smoothed:
            return None
        best = min(self._smoothed, key=self._smoothed.get)
        current = self._current
        if self._smoothed[best] > self.threshold:
            self._current = None
        elif (current is None
              or self._smoothed[current] > self.threshold
              or self._smoothed[best] < self._smoothed[current] - self.switch_margin):
            self._current = best

        if self._current is None:
            return None
        meme = next(m for m in self.memes if m.id == self._current)
        return Match(meme, self._smoothed[self._current], self._mirrored[self._current])

    def ranking(self, n: int = 3) -> list[Candidate]:
        """The n closest memes by smoothed distance, closest first."""
        by_id = {m.id: m for m in self.memes}
        ordered = sorted(self._smoothed.items(), key=lambda item: item[1])[:n]
        return [Candidate(by_id[meme_id], d) for meme_id, d in ordered]

    def reset(self) -> None:
        """Forget the smoothing history (e.g. after the library changes)."""
        self._smoothed.clear()
        self._mirrored.clear()
        self._current = None


# --------------------------------------------------------------------------
# Calibration: measuring PART_SCALES
# --------------------------------------------------------------------------

def part_distances_between_memes(memes: list[Meme]) -> dict[str, list[float]]:
    """For every pair of memes and every part both have: their unscaled
    distance (the closer of plain and mirrored, as the matcher would see it).
    """
    features = [extract(m.reference) for m in memes if m.reference is not None]
    result: dict[str, list[float]] = {"face": [], "hand": [], "body": []}
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            for part in result:
                values = []
                for other in (b, mirror(b)):
                    d = None
                    if part == "face" and a.face is not None and other.face is not None:
                        d = face_distance(a.face, other.face)
                    elif part == "hand" and a.hands and other.hands:
                        d = hands_distance(a.hands, other.hands)
                    elif part == "body" and a.body is not None and other.body is not None:
                        d = body_distance(a.body, a.body_visible, other.body, other.body_visible)
                    if d is not None:
                        values.append(d)
                if values:
                    result[part].append(min(values))
    return result


def main() -> None:
    """Print the measured part scales for the current library."""
    memes = [m for m in load_library() if m.ready]
    print(f"{len(memes)} ready memes\n")
    print(f"{'part':5}  {'pairs':>5}  {'median':>6}  {'min':>6}  {'max':>6}  current")
    for part, values in part_distances_between_memes(memes).items():
        if not values:
            print(f"{part:5}  {0:5}  (no pairs: keep the current scale)")
            continue
        v = np.array(values)
        print(f"{part:5}  {len(v):5}  {np.median(v):6.3f}  {v.min():6.3f}  {v.max():6.3f}"
              f"  {PART_SCALES[part]}")
    print("\nPART_SCALES in memecam/matcher.py should be about the medians.")


if __name__ == "__main__":
    main()
