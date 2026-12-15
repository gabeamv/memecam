"""Webcam access.

Wraps cv2.VideoCapture so the rest of the app never deals with OpenCV's camera
quirks directly. Use it as a context manager so the camera is always released:

    with Camera() as cam:
        frame = cam.read()

Run this file to preview the raw feed (press q to quit):

    python -m memecam.camera
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

# OpenCV can talk to cameras through several OS "backends". On Windows the
# default is Media Foundation (MSMF), which can take many seconds to open a
# camera, or hang outright, especially with virtual cameras installed.
# DirectShow (DSHOW) is older but opens in well under a second.
# Elsewhere, CAP_ANY lets OpenCV pick.
DEFAULT_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


class CameraError(RuntimeError):
    """The webcam could not be opened or stopped delivering frames."""


class Camera:
    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        mirror: bool = True,
        backend: int = DEFAULT_BACKEND,
    ) -> None:
        """
        index:  which camera to use. 0 is the system default; try 1, 2, ...
                if you have several.
        width, height: the resolution to *ask* for. Cameras only support
                certain sizes, so the real size may differ; check
                self.width / self.height after opening.
        mirror: flip frames left-right so the feed behaves like a mirror.
        backend: which OpenCV camera backend to use (see DEFAULT_BACKEND).
        """
        self.index = index
        self.backend = backend
        self.requested_size = (width, height)
        self.mirror = mirror
        self._cap: cv2.VideoCapture | None = None
        self.width = 0
        self.height = 0

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index, self.backend)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Could not open camera {self.index}. Is another app using it, "
                "or does the OS block camera access for Python?"
            )

        width, height = self.requested_size
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Read back what the camera actually agreed to.
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._cap = cap

    def read(self) -> np.ndarray:
        """Return the next frame as a BGR image of shape (height, width, 3)."""
        if self._cap is None:
            raise CameraError("Camera is not open. Use `with Camera() as cam:`.")

        ok, frame = self._cap.read()
        if not ok:
            raise CameraError("Camera stopped delivering frames (unplugged?).")

        if self.mirror:
            frame = cv2.flip(frame, 1)  # 1 = flip around the vertical axis
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # Context manager protocol: `with Camera() as cam:` calls __enter__ at the
    # start and __exit__ at the end, even if the block raises an exception.
    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _preview() -> None:
    """Show the raw camera feed. Useful for checking the camera works."""
    window = "MemeCam camera preview (q to quit)"
    with Camera() as cam:
        print(f"Camera opened at {cam.width}x{cam.height}")
        while True:
            cv2.imshow(window, cam.read())
            # waitKey both waits ~1 ms for a key AND lets the window redraw.
            # Without it, imshow never actually shows anything.
            key = cv2.waitKey(1) & 0xFF
            # Quit on q, or when the user closes the window with the X button.
            if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _preview()
