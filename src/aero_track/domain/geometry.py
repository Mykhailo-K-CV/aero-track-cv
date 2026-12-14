"""Exact camera geometry: pixels -> undistorted rays -> (yaw, pitch) angular offsets.

Convention (OpenCV camera frame: x right, y down, z forward). A pixel back-projects to the
undistorted ray ``(x, y, 1)`` using the full camera matrix ``K`` and distortion ``D``:

* ``yaw_deg``   = atan2(x, 1)                 -> positive to the right of the optical axis
* ``pitch_deg`` = atan2(-y, sqrt(x^2 + 1))    -> positive above the optical axis

These are the azimuth/elevation of the ray relative to the boresight (the angles a gimbal
would need to slew by), NOT the linear approximation ``dx / (W/2) * HFOV/2``.
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from aero_track.domain.config import CameraConfig

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-10)


class CameraModel:
    def __init__(self, cfg: CameraConfig) -> None:
        self.width = cfg.width
        self.height = cfg.height
        self.fisheye = cfg.model == "fisheye"
        self.K: npt.NDArray[np.float64] = np.array(
            [[cfg.fx, 0.0, cfg.cx], [0.0, cfg.fy, cfg.cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        self.D: npt.NDArray[np.float64] = np.asarray(cfg.dist_coeffs, dtype=np.float64).reshape(-1)
        self._has_distortion = bool(np.any(self.D != 0.0))

    # ------------------------------------------------------------------ pixel -> ray
    def undistort_normalized(self, pixels: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Pixels (N,2) -> undistorted normalised image-plane coordinates (x, y) = (X/Z, Y/Z)."""
        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts.copy()
        if not self._has_distortion:
            fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
            return np.stack([(pts[:, 0] - cx) / fx, (pts[:, 1] - cy) / fy], axis=1)
        src = pts.reshape(-1, 1, 2)
        if self.fisheye:
            out = cv2.fisheye.undistortPoints(
                src, self.K, self.D.reshape(4, 1), criteria=_UNDISTORT_CRITERIA
            )
        else:
            out = cv2.undistortPoints(src, self.K, self.D, criteria=_UNDISTORT_CRITERIA)
        return np.asarray(out, dtype=np.float64).reshape(-1, 2)

    def pixels_to_angles(self, pixels: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Pixels (N,2) -> (N,2) array of ``[yaw_deg, pitch_deg]``."""
        n = self.undistort_normalized(pixels)
        yaw = np.degrees(np.arctan2(n[:, 0], 1.0))
        pitch = np.degrees(np.arctan2(-n[:, 1], np.hypot(n[:, 0], 1.0)))
        return np.stack([yaw, pitch], axis=1)

    def pixel_to_angles(self, u: float, v: float) -> tuple[float, float]:
        a = self.pixels_to_angles([[u, v]])[0]
        return float(a[0]), float(a[1])

    # ------------------------------------------------------------------ ray -> pixel
    def angles_to_pixels(self, angles_deg: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Inverse of :meth:`pixels_to_angles`: (N,2) ``[yaw, pitch]`` -> distorted pixels."""
        a = np.radians(np.asarray(angles_deg, dtype=np.float64).reshape(-1, 2))
        if len(a) == 0:
            return a.copy()
        x = np.tan(a[:, 0])
        y = -np.tan(a[:, 1]) * np.hypot(x, 1.0)
        rays = np.stack([x, y, np.ones_like(x)], axis=1).reshape(-1, 1, 3)
        zero = np.zeros((3, 1), dtype=np.float64)
        if self.fisheye:
            px, _ = cv2.fisheye.projectPoints(rays, zero, zero, self.K, self.D.reshape(4, 1))
        else:
            dist = self.D if self._has_distortion else None
            px, _ = cv2.projectPoints(rays, zero, zero, self.K, dist)
        return np.asarray(px, dtype=np.float64).reshape(-1, 2)
