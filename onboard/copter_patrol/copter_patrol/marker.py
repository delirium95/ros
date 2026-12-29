"""Find one ArUco marker in a camera image and say where it is relative to the camera."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Vec3 = tuple[float, float, float]

IN_DOUBT = 30  # pictures, about two seconds


@dataclass(frozen=True)
class Camera:
    """What the camera does to the world, from its calibration (sensor_msgs/CameraInfo)."""

    matrix: np.ndarray      # 3x3: focal lengths and image centre, in pixels
    distortion: np.ndarray  # lens distortion coefficients


@dataclass(frozen=True)
class Sighting:
    position: Vec3        # marker centre: x right, y down, z away from the camera, metres
    corners: np.ndarray   # 4x2 pixels, for drawing


class MarkerFinder:
    def __init__(self, dictionary: str, marker_id: int, size_m: float) -> None:
        self._id = marker_id
        self._in_doubt = 0  # pictures to go until a single marker is trusted again
        self._detect = _detector(getattr(cv2.aruco, dictionary))
        # The marker's corners in its own frame, in the order the detector reports them:
        # clockwise from the top left. IPPE_SQUARE requires exactly this order.
        half = size_m / 2
        self._corners_m = np.array(
            [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], np.float32)

    def find(self, gray: np.ndarray, camera: Camera) -> Sighting | None:
        self._in_doubt = max(0, self._in_doubt - 1)
        corners, ids = self._detect(gray)
        if ids is None:
            return None
        ours = [c for c, i in zip(corners, ids.flatten(), strict=True) if i == self._id]
        if len(ours) > 1:
            # Two pads with the same marker. Landing on a guess is worse than landing without
            # one, and it stays a guess in the next picture, where one of them may be missed.
            self._in_doubt = IN_DOUBT
        if len(ours) != 1 or self._in_doubt:
            return None
        pixels = ours[0].reshape(4, 2)
        ok, _, position = cv2.solvePnP(self._corners_m, pixels, camera.matrix, camera.distortion,
                                       flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        x, y, z = (float(v) for v in position.flatten())
        return Sighting((x, y, z), pixels)


def _detector(dictionary_id: int):
    """A function image -> (corners, ids). OpenCV 4.7 replaced the older ArUco interface.

    Ubuntu 24.04, and so ROS Jazzy, still ships OpenCV 4.6 with the older one.
    """
    new = hasattr(cv2.aruco, 'ArucoDetector')
    parameters = cv2.aruco.DetectorParameters() if new else cv2.aruco.DetectorParameters_create()
    # Corners to a fraction of a pixel, looked for within 3 pixels. The default of 5 is wider
    # than a cell of the marker seen from 6 m: OpenCV 4.6 then snaps to the wrong edges and is
    # off by 17 cm sideways and 11% in height. With 3 it is 1 cm and 1%.
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 3
    if new:
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary_id), parameters)
        return lambda gray: detector.detectMarkers(gray)[:2]
    dictionary = cv2.aruco.Dictionary_get(dictionary_id)
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)[:2]
