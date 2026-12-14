"""Global motion compensation: sparse Lucas-Kanade + RANSAC partial-affine (similarity) fit.

``estimate(frame, exclude_boxes)`` returns the 2x3 transform mapping the **previous** frame's
pixel coordinates to the **current** frame's. Features are sampled on the previous frame only
inside a validity mask that removes (a) static overlay regions (OSD, watermarks, gimbal
frame) and (b) the boxes of currently tracked targets, so independently moving objects do not
pollute the ego-motion fit.
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from aero_track.domain.config import GMCConfig
from aero_track.domain.types import U8, MotionEstimate

_LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
_FB_MAX_ERR_PX = 1.0
_SCALE_RANGE = (0.8, 1.25)  # sanity bounds for frame-to-frame zoom


class GlobalMotionCompensator:
    def __init__(self, cfg: GMCConfig | None = None) -> None:
        self.cfg = cfg or GMCConfig()
        self._prev: U8 | None = None

    def reset(self) -> None:
        self._prev = None

    # ------------------------------------------------------------------ helpers
    def _to_gray(self, frame: U8) -> U8:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.cfg.scale < 1.0:
            gray = cv2.resize(
                gray, None, fx=self.cfg.scale, fy=self.cfg.scale, interpolation=cv2.INTER_AREA
            )
        return np.ascontiguousarray(gray)

    def build_mask(self, shape_hw: tuple[int, int], exclude_boxes: npt.ArrayLike | None) -> U8:
        """Feature validity mask at working resolution (255 = usable)."""
        h, w = shape_hw
        mask = np.full((h, w), 255, dtype=np.uint8)
        for x0, y0, x1, y1 in self.cfg.osd_regions:
            mask[int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = 0
        if exclude_boxes is not None:
            boxes = np.asarray(exclude_boxes, dtype=np.float64).reshape(-1, 4) * self.cfg.scale
            for x1, y1, x2, y2 in boxes:
                if not np.all(np.isfinite([x1, y1, x2, y2])):
                    continue
                mx, my = (x2 - x1) * self.cfg.box_mask_margin, (y2 - y1) * self.cfg.box_mask_margin
                xa, ya = max(int(np.floor(x1 - mx)), 0), max(int(np.floor(y1 - my)), 0)
                xb, yb = min(int(np.ceil(x2 + mx)), w), min(int(np.ceil(y2 + my)), h)
                if xb > xa and yb > ya:
                    mask[ya:yb, xa:xb] = 0
        return mask

    # ------------------------------------------------------------------ main API
    def estimate(self, frame: U8, exclude_boxes: npt.ArrayLike | None = None) -> MotionEstimate:
        if not self.cfg.enabled:
            return MotionEstimate.identity()
        curr = self._to_gray(frame)
        prev, self._prev = self._prev, curr
        if prev is None or prev.shape != curr.shape:
            return MotionEstimate.identity()

        c = self.cfg
        mask = self.build_mask(prev.shape, exclude_boxes)
        p0 = cv2.goodFeaturesToTrack(
            prev, c.max_corners, c.quality_level, c.min_distance, mask=mask, blockSize=c.block_size
        )
        if p0 is None or len(p0) < c.min_inliers:
            return MotionEstimate.identity()

        win = (c.lk_win_size, c.lk_win_size)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            prev, curr, p0, None, winSize=win, maxLevel=c.lk_levels, criteria=_LK_CRITERIA
        )
        good = st.reshape(-1) == 1
        if c.fb_check and good.any():
            p0r, st_b, _ = cv2.calcOpticalFlowPyrLK(
                curr, prev, p1, None, winSize=win, maxLevel=c.lk_levels, criteria=_LK_CRITERIA
            )
            fb_err = np.linalg.norm((p0r - p0).reshape(-1, 2), axis=1)
            good &= (st_b.reshape(-1) == 1) & (fb_err < _FB_MAX_ERR_PX)
        n_tracked = int(good.sum())
        if n_tracked < c.min_inliers:
            return MotionEstimate(valid=False, n_tracked=n_tracked)

        src = p0.reshape(-1, 2)[good]
        dst = p1.reshape(-1, 2)[good]
        m, inliers = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=c.ransac_thresh,
            maxIters=2000,
            confidence=0.995,
        )
        if m is None or inliers is None:
            return MotionEstimate(valid=False, n_tracked=n_tracked)
        n_in = int(inliers.sum())
        scale = float(np.hypot(m[0, 0], m[1, 0]))
        if (
            n_in < c.min_inliers
            or n_in / n_tracked < c.min_inlier_ratio
            or not (_SCALE_RANGE[0] <= scale <= _SCALE_RANGE[1])
        ):
            return MotionEstimate(valid=False, n_tracked=n_tracked, n_inliers=n_in)

        affine = np.asarray(m, dtype=np.float64).copy()
        affine[:, 2] /= c.scale  # translation back to full-resolution pixels
        return MotionEstimate(affine=affine, valid=True, n_tracked=n_tracked, n_inliers=n_in)


def warp_boxes(boxes: npt.ArrayLike, affine: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Map xyxy boxes through an affine (corner transform -> enclosing axis-aligned box)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return b.copy()
    m = np.asarray(affine, dtype=np.float64).reshape(2, 3)
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)  # (N,4,2)
    warped = corners @ m[:, :2].T + m[:, 2]
    return np.concatenate([warped.min(axis=1), warped.max(axis=1)], axis=1)
