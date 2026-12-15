"""Draw the matched meme onto the user's face, hand or body.

For a meme whose reference was detected in its own image, we know where
its eyes, mouth, knuckles or shoulders are *in the meme's pixels*, and
MediaPipe tells us where the same points are on the user. The overlay:

1. Cuts out the meme's anchor region (its face, hand or upper body, plus a
   margin) once, and builds a soft-edged oval mask for it.
2. Every frame, finds the *similarity transform* (move + rotate + uniform
   resize) that best maps the meme's anchor points onto the user's, by least
   squares (`fit_similarity`).
3. Warps the cutout and its mask into the frame with that transform, and
   blends: out = alpha * meme + (1 - alpha) * frame.

A similarity transform has 4 degrees of freedom, so it follows position,
size and head tilt but can never shear or squash the meme. A full affine
transform (6 DoF) would also follow a head turned sideways, by squashing the
meme, which looks broken rather than turned.

Mirrored matches: if you match the meme's mirror image better, the cutout is
flipped too, so the meme faces the way you do. Its points then swap
left/right labels as well as flipping x (see features.py, mirror()).

Acted memes (cartoons etc.) have no landmarks in their image, so they can't
be aligned point to point. The whole (cropped) meme is fitted to a box on
you instead: centred on your anchor, sized to it, and tilted with your head
(`live_anchor_box`, `box_transform`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from memecam.detector import Detections
from memecam.features import BODY_MIRROR, BODY_POINTS, MIN_VISIBILITY, hand_features
from memecam.library import Crop, Meme, crop_image
from memecam.matcher import Match, point_distance

# --------------------------------------------------------------------------
# Which points to align on, per anchor
# --------------------------------------------------------------------------

# Face mesh indices that are easy to locate precisely and don't move much
# with expression: eye corners, cheek edges, nose tip, chin, forehead. Pairs
# are listed left/right next to each other so the mirror permutation is easy
# to read. (Mouth corners are left out: a smile moves them a lot, and the
# meme's mouth shouldn't pull the overlay around.)
FACE_ALIGN = (
    33, 263,    # outer eye corners
    133, 362,   # inner eye corners
    234, 454,   # cheek edges (face outline at eye level)
    1,          # nose tip
    152,        # chin
    10,         # top of forehead
)
FACE_ALIGN_MIRROR = np.array([1, 0, 3, 2, 5, 4, 6, 7, 8])

# The palm is close to rigid, unlike the fingers, so fingers bending don't
# make the overlay jump around. Hand points have no left/right labels.
HAND_ALIGN = (0, 1, 5, 9, 13, 17)  # wrist, thumb base, four knuckles
HAND_ALIGN_MIRROR = np.arange(len(HAND_ALIGN))

# How much bigger than the anchor's landmarks the cutout is: a face mesh
# stops at the hairline, and a meme face without its hair looks wrong.
MARGIN = {"face": 1.35, "hand": 1.4, "body": 1.25}

# Acted memes are fitted to a box on you instead of point to point. Their
# longer side is this many times your anchor's size (forehead-to-chin for a
# face): a cartoon face drawn exactly face-sized looks too small, because it
# has no hair or neck around it to fill out the head.
ACTED_SIZE = {"face": 1.9, "hand": 1.5, "body": 2.2}
FOREHEAD, CHIN = 10, 152  # face mesh indices

FEATHER = 0.25          # fraction of the oval's radius that fades out
TRANSFORM_SMOOTHING = 0.5  # EMA weight of the newest transform
MIN_SCALE, MAX_SCALE = 0.02, 50.0  # sanity limits on the fitted resize


# --------------------------------------------------------------------------
# Geometry (pure functions)
# --------------------------------------------------------------------------

def fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares similarity transform mapping src points onto dst.

    Returns the 2x3 matrix OpenCV's warpAffine expects, or None if src has
    fewer than two distinct points.

    The trick: write each 2D point as a complex number z = x + iy. Rotating
    by theta and scaling by s is then multiplication by one complex number
    a = s * e^(i*theta), so a similarity transform is just w = a*z + b.
    Fitting it is ordinary linear least squares in one complex unknown:
    centre both point sets, then a = sum(w_c * conj(z_c)) / sum(|z_c|^2),
    and b puts the centroids on top of each other. (This is the 2D case of
    the Umeyama / Procrustes solution, without needing an SVD.)
    """
    if len(src) < 2:
        return None
    z = src[:, 0] + 1j * src[:, 1]
    w = dst[:, 0] + 1j * dst[:, 1]
    zc, wc = z - z.mean(), w - w.mean()
    spread = np.sum(np.abs(zc) ** 2)
    if spread < 1e-9:
        return None
    a = np.sum(wc * np.conj(zc)) / spread
    b = w.mean() - a * z.mean()
    return np.array([[a.real, -a.imag, b.real],
                     [a.imag, a.real, b.imag]])


def transform_scale(matrix: np.ndarray) -> float:
    """The uniform scale factor of a similarity matrix (|a| above)."""
    return float(np.hypot(matrix[0, 0], matrix[1, 0]))


def feathered_oval(height: int, width: int, feather: float = FEATHER) -> np.ndarray:
    """Alpha mask: 1 inside an oval filling the box, fading to 0 at its edge.

    r is each pixel's "oval radius" (1.0 exactly on the oval's edge). Alpha
    is 1 for r < 1 - feather, then falls linearly to 0 at r = 1. A hard
    edge would look like a sticker cut out with scissors.
    """
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    cy, cx = (height - 1) / 2, (width - 1) / 2
    r = np.sqrt(((x - cx) / (width / 2)) ** 2 + ((y - cy) / (height / 2)) ** 2)
    return np.clip((1.0 - r) / feather, 0.0, 1.0)


def expand_box(points: np.ndarray, margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Bounding box of points, scaled by margin about its centre, clipped
    to the image. Returns (x0, y0, x1, y1) in whole pixels."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre, half = (lo + hi) / 2, (hi - lo) / 2 * margin
    x0, y0 = np.floor(centre - half).astype(int)
    x1, y1 = np.ceil(centre + half).astype(int)
    return max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)


def composite(frame: np.ndarray, image: np.ndarray, alpha: np.ndarray, matrix: np.ndarray) -> bool:
    """Warp image (BGR) and alpha (float 0-1) by matrix and blend them into
    frame, in place. Returns False if the result lands entirely off-frame.

    Only the frame region the warped image can cover is touched: warping
    and blending a 640x480 float frame for a meme that covers a tenth of it
    would waste most of the work.
    """
    h, w = image.shape[:2]
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64)
    mapped = corners @ matrix.T
    x0, y0 = np.floor(mapped.min(axis=0)).astype(int)
    x1, y1 = np.ceil(mapped.max(axis=0)).astype(int)
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x0 >= x1 or y0 >= y1:
        return False

    # Same transform, but with the region's top-left corner as the origin.
    local = matrix.copy()
    local[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    warped = cv2.warpAffine(image, local, size, flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(alpha, local, size, flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
    region = frame[y0:y1, x0:x1]
    region[:] = (a * warped + (1.0 - a) * region).astype(np.uint8)
    return True


# --------------------------------------------------------------------------
# Meme images, cut out and ready to draw
# --------------------------------------------------------------------------

def load_frames(path: Path, crop: Crop | None) -> tuple[list[np.ndarray], list[int]]:
    """All frames (BGR or BGRA, cropped) and their durations in ms.

    A still image is one frame. cv2.imreadanimation reads GIF, APNG, WebP
    and AVIF animations; for anything it can't, fall back to cv2.imread.
    """
    frames, durations = [], []
    if path.suffix.lower() in {".gif", ".webp", ".png", ".avif"}:
        ok, animation = cv2.imreadanimation(str(path))
        if ok and len(animation.frames) > 0:
            frames = list(animation.frames)
            durations = [max(int(d), 20) for d in animation.durations]  # 0 ms means "as fast as possible"
    if not frames:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            return [], []
        frames, durations = [image], [0]
    return [crop_image(f, crop) for f in frames], durations


@dataclass
class Cutout:
    """One meme's anchor region, ready to warp onto the user."""
    frames: list[np.ndarray]   # BGR, all the same size
    alphas: list[np.ndarray]   # float32 0-1, per frame (oval x image alpha)
    durations_ms: list[int]
    points: np.ndarray | None  # (K, 2) align points, in cutout pixels;
                               #   None for acted memes (fitted to a box)
    visible: np.ndarray | None # (K,) bool: usable points (body visibility)
    anchor: str
    hand_features: np.ndarray | None = None  # to pick which of your hands

    def frame_index(self, now_ms: float) -> int:
        """Which frame of an animation to show at time now_ms (looping)."""
        total = sum(self.durations_ms)
        if len(self.frames) == 1 or total <= 0:
            return 0
        t = now_ms % total
        for i, duration in enumerate(self.durations_ms):
            if t < duration:
                return i
            t -= duration
        return len(self.frames) - 1

    def mirrored(self) -> Cutout:
        """The left-right mirror image: pixels, mask and points."""
        width = self.frames[0].shape[1]
        points, visible = self.points, self.visible
        if points is not None:
            perm = {"face": FACE_ALIGN_MIRROR, "hand": HAND_ALIGN_MIRROR, "body": BODY_MIRROR}[self.anchor]
            points = points.copy()
            points[:, 0] = width - points[:, 0]
            points, visible = points[perm], visible[perm]
        return Cutout(
            frames=[np.ascontiguousarray(f[:, ::-1]) for f in self.frames],
            alphas=[np.ascontiguousarray(a[:, ::-1]) for a in self.alphas],
            durations_ms=self.durations_ms,
            points=points,
            visible=visible,
            anchor=self.anchor,
            hand_features=None if self.hand_features is None
            else self.hand_features * np.array([-1.0, 1.0]),
        )


def reference_points(meme: Meme, width: int, height: int):
    """(align points, visible, outline points, hand features) in the meme's
    (cropped) pixel coordinates, or None if the reference lacks the anchor."""
    ref, anchor, scale = meme.reference, meme.anchor, np.array([width, height])
    if anchor == "face" and ref.face is not None:
        lm = ref.face.landmarks[:, :2] * scale
        return lm[list(FACE_ALIGN)], np.ones(len(FACE_ALIGN), bool), lm, None
    if anchor == "hand" and ref.hands:
        hand = ref.hands[0]
        lm = hand.landmarks[:, :2] * scale
        aspect = width / height
        return lm[list(HAND_ALIGN)], np.ones(len(HAND_ALIGN), bool), lm, hand_features(hand, aspect)
    if anchor == "body" and ref.pose is not None:
        lm = ref.pose.landmarks[list(BODY_POINTS), :2] * scale
        visible = ref.pose.visibility[list(BODY_POINTS)] >= MIN_VISIBILITY
        if visible.sum() < 2:
            return None
        return lm, visible, lm[visible], None
    return None


def _cut_frames(frames, durations, box):
    """Cut box out of every frame; alpha = feathered oval x image alpha.
    Frames of a different size than the first (rare in animations) are
    dropped together with their durations."""
    x0, y0, x1, y1 = box
    oval = feathered_oval(y1 - y0, x1 - x0)
    size = frames[0].shape[:2]
    cut_frames, cut_alphas, cut_durations = [], [], []
    for frame, duration in zip(frames, durations):
        if frame.shape[:2] != size:
            continue
        piece = frame[y0:y1, x0:x1]
        alpha = oval
        if piece.ndim == 3 and piece.shape[2] == 4:  # the image's own transparency
            alpha = oval * (piece[..., 3].astype(np.float32) / 255.0)
            piece = piece[..., :3]
        elif piece.ndim == 2:
            piece = cv2.cvtColor(piece, cv2.COLOR_GRAY2BGR)
        cut_frames.append(np.ascontiguousarray(piece))
        cut_alphas.append(alpha.astype(np.float32))
        cut_durations.append(duration)
    return cut_frames, cut_alphas, cut_durations


def make_cutout(meme: Meme) -> Cutout | None:
    """Load the meme and cut out what will be drawn; None if it can't be
    drawn (no image, no reference, anchor missing from the reference).

    image memes: the anchor region around the meme's own landmarks, with
        alignment points.
    acted memes: the whole (cropped) image, with no points: the image has
        no landmarks, so it is fitted to your anchor's box instead.
    """
    if meme.reference is None or meme.anchor is None or not meme.path.exists():
        return None
    frames, durations = load_frames(meme.path, meme.crop)
    if not frames:
        return None
    height, width = frames[0].shape[:2]

    if meme.source == "acted":
        cut = _cut_frames(frames, durations, (0, 0, width, height))
        return Cutout(*cut, points=None, visible=None, anchor=meme.anchor)

    found = reference_points(meme, width, height)
    if found is None:
        return None
    points, visible, outline, hand_feats = found
    x0, y0, x1, y1 = expand_box(outline, MARGIN[meme.anchor], width, height)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    cut = _cut_frames(frames, durations, (x0, y0, x1, y1))
    return Cutout(*cut, points=points - (x0, y0), visible=visible,
                  anchor=meme.anchor, hand_features=hand_feats)


# --------------------------------------------------------------------------
# Your side: the same points, on the webcam frame
# --------------------------------------------------------------------------

def live_points(
    detections: Detections, cutout: Cutout, width: int, height: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """(your align points in frame pixels, which of them are usable)."""
    scale = np.array([width, height])
    if cutout.anchor == "face" and detections.face is not None:
        return detections.face.landmarks[list(FACE_ALIGN), :2] * scale, np.ones(len(FACE_ALIGN), bool)
    if cutout.anchor == "hand" and detections.hands:
        # With two hands up, use the one shaped most like the meme's.
        aspect = width / height
        def unlikeness(hand) -> float:
            feats = hand_features(hand, aspect)
            if feats is None or cutout.hand_features is None:
                return 0.0
            return point_distance(feats, cutout.hand_features)
        hand = min(detections.hands, key=unlikeness)
        return hand.landmarks[list(HAND_ALIGN), :2] * scale, np.ones(len(HAND_ALIGN), bool)
    if cutout.anchor == "body" and detections.pose is not None:
        pose = detections.pose
        return (pose.landmarks[list(BODY_POINTS), :2] * scale,
                pose.visibility[list(BODY_POINTS)] >= MIN_VISIBILITY)
    return None


def live_anchor_box(detections: Detections, anchor: str, width: int, height: int):
    """(centre, size, angle in radians) of your anchor, in frame pixels, for
    fitting an acted meme; None if the anchor isn't in view.

    face: centre between forehead and chin, size = forehead-to-chin, angle
        = head tilt (the chin->forehead line against vertical).
    hand: centre and size of the hand's bounding box, upright. (A cartoon
        spun around with your wrist looks more broken than one kept level.)
    body: centre between the shoulders, size = shoulder width, angle =
        shoulder line against horizontal.
    """
    scale = np.array([width, height])
    if anchor == "face" and detections.face is not None:
        lm = detections.face.landmarks[:, :2] * scale
        forehead, chin = lm[FOREHEAD], lm[CHIN]
        up = forehead - chin
        return (forehead + chin) / 2, float(np.hypot(*up)), float(np.arctan2(up[0], -up[1]))
    if anchor == "hand" and detections.hands:
        lm = detections.hands[0].landmarks[:, :2] * scale
        lo, hi = lm.min(axis=0), lm.max(axis=0)
        return (lo + hi) / 2, float(max(hi - lo)), 0.0
    if anchor == "body" and detections.pose is not None:
        pose = detections.pose
        if pose.visibility[11] < MIN_VISIBILITY or pose.visibility[12] < MIN_VISIBILITY:
            return None
        left, right = pose.landmarks[11, :2] * scale, pose.landmarks[12, :2] * scale
        across = left - right
        angle = float(np.arctan2(across[1], across[0]))
        # Which shoulder is on which side flips with mirroring; only the
        # line's slope matters, so fold the angle into (-90, 90] degrees.
        if angle > np.pi / 2:
            angle -= np.pi
        elif angle <= -np.pi / 2:
            angle += np.pi
        return (left + right) / 2, float(np.hypot(*across)), angle
    return None


def box_transform(width: int, height: int, centre: np.ndarray, size: float, angle: float) -> np.ndarray:
    """Similarity matrix that puts an image's centre on `centre`, scales its
    longer side to `size`, and rotates it by `angle` (clockwise on screen,
    since image y points down)."""
    s = size / max(width, height)
    c, n = s * np.cos(angle), s * np.sin(angle)
    linear = np.array([[c, -n], [n, c]])
    t = centre - linear @ np.array([width / 2, height / 2])
    return np.hstack([linear, t[:, None]])


# --------------------------------------------------------------------------
# The overlay (stateful: caches cutouts, smooths the transform)
# --------------------------------------------------------------------------

class MemeOverlay:
    def __init__(self, smoothing: float = TRANSFORM_SMOOTHING) -> None:
        self.smoothing = smoothing
        self._cutouts: dict[tuple[str, bool], Cutout | None] = {}
        self._key: tuple[str, bool] | None = None
        self._matrix: np.ndarray | None = None

    def cutout(self, meme: Meme, mirrored: bool) -> Cutout | None:
        """Cached: images are loaded and cut out on first use only."""
        plain_key, key = (meme.id, False), (meme.id, mirrored)
        if plain_key not in self._cutouts:
            # None is cached too: a meme that can't be drawn isn't retried
            # (and its image re-read) on every frame.
            self._cutouts[plain_key] = make_cutout(meme)
        if key not in self._cutouts:
            plain = self._cutouts[plain_key]
            self._cutouts[key] = None if plain is None else plain.mirrored()
        return self._cutouts[key]

    def draw(self, frame: np.ndarray, detections: Detections, match: Match | None,
             now_ms: float | None = None) -> bool:
        """Draw the matched meme onto frame, in place. True if drawn."""
        if match is None:
            self._key, self._matrix = None, None
            return False
        cutout = self.cutout(match.meme, match.mirrored)
        if cutout is None:
            return False
        height, width = frame.shape[:2]
        if cutout.points is None:  # acted meme: fit it to your anchor's box
            box = live_anchor_box(detections, cutout.anchor, width, height)
            if box is None:
                return False
            centre, size, angle = box
            h, w = cutout.frames[0].shape[:2]
            matrix = box_transform(w, h, centre, size * ACTED_SIZE[cutout.anchor], angle)
        else:
            found = live_points(detections, cutout, width, height)
            if found is None:
                return False
            dst, live_visible = found
            usable = cutout.visible & live_visible
            matrix = fit_similarity(cutout.points[usable], dst[usable])
        if matrix is None or not MIN_SCALE < transform_scale(matrix) < MAX_SCALE:
            return False

        # Smooth the transform over frames, to calm landmark jitter. An
        # average of similarity matrices is still a similarity matrix: they
        # all have the form [[p, -q, tx], [q, p, ty]], and averaging keeps it.
        # Start fresh whenever the meme (or its mirroring) changes.
        key = (match.meme.id, match.mirrored)
        if key != self._key or self._matrix is None:
            self._key, self._matrix = key, matrix
        else:
            self._matrix = self._matrix + self.smoothing * (matrix - self._matrix)

        if now_ms is None:
            now_ms = time.monotonic() * 1000
        i = cutout.frame_index(now_ms)
        return composite(frame, cutout.frames[i], cutout.alphas[i], self._matrix)
