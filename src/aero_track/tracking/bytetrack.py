"""ByteTrack (2-stage high/low-confidence association) on a CV Kalman filter with GMC prior.

Per frame:
 1. Every track state is warped into the current frame's coordinates by the GMC affine
    (positions: full affine, velocities: linear part) **then** propagated by ``dt``.
    Warping first keeps the filter's velocity equal to *world-relative* motion, so the camera's
    ego-motion is not double-counted when extrapolating.
 2. Stage 1: tracked+lost tracks  <-> high-confidence detections (IoU, Hungarian).
 3. Stage 2: still-unmatched *tracked* tracks <-> low-confidence detections (blur / partial
    occlusion typically depresses the score but not the geometry).
 4. Tentative tracks <-> remaining high detections; unmatched tentatives are dropped.
 5. Remaining high detections above ``new_track_thresh`` spawn tentative tracks.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

from aero_track.domain.boxes import cxcywh_to_xyxy, expand_boxes, iou_matrix, xyxy_to_cxcywh
from aero_track.domain.config import ForecastConfig, TrackerConfig
from aero_track.domain.types import Detections, MotionEstimate, TrackState, TrackStatus
from aero_track.tracking.kalman import CVKalmanFilter

_BIG = 1e5


class _Track:
    __slots__ = (
        "age",
        "class_id",
        "cov",
        "hits",
        "mean",
        "score",
        "status",
        "tail",
        "time_since_update",
        "track_id",
    )

    def __init__(
        self,
        track_id: int,
        mean: npt.NDArray[np.float64],
        cov: npt.NDArray[np.float64],
        score: float,
        class_id: int,
        tail_len: int,
    ) -> None:
        self.track_id = track_id
        self.mean = mean
        self.cov = cov
        self.score = score
        self.class_id = class_id
        self.status = TrackStatus.TENTATIVE
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.tail: deque[tuple[float, float]] = deque(maxlen=tail_len)
        self.tail.append((float(mean[0]), float(mean[1])))

    @property
    def box(self) -> npt.NDArray[np.float64]:
        return np.asarray(cxcywh_to_xyxy(self.mean[None, :4])[0], dtype=np.float64)


def associate(
    iou: npt.NDArray[np.float64], min_iou: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian assignment with an IoU gate. Returns (matches, unmatched_rows, unmatched_cols)."""
    n_rows, n_cols = iou.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))
    cost = np.where(iou >= min_iou, 1.0 - iou, _BIG)
    rows, cols = linear_sum_assignment(cost)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if cost[r, c] < _BIG]
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    return (
        matches,
        [r for r in range(n_rows) if r not in matched_r],
        [c for c in range(n_cols) if c not in matched_c],
    )


class ByteTracker:
    def __init__(
        self, cfg: TrackerConfig | None = None, forecast: ForecastConfig | None = None
    ) -> None:
        self.cfg = cfg or TrackerConfig()
        self.horizon = (forecast or ForecastConfig()).horizon_frames
        self.kf = CVKalmanFilter(self.cfg.kalman)
        self.nominal_dt = 1.0 / self.cfg.nominal_fps
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._last_ts: int | None = None
        self.frame_count = 0

    # ------------------------------------------------------------------ time
    def _dt(self, ts_ns: int) -> float:
        if self._last_ts is None:
            return self.nominal_dt
        dt = (ts_ns - self._last_ts) * 1e-9
        return dt if dt > 1e-4 else self.nominal_dt

    # ------------------------------------------------------------------ association helpers
    def _iou(
        self, tracks: list[_Track], det_boxes: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float64]:
        if not tracks or len(det_boxes) == 0:
            return np.zeros((len(tracks), len(det_boxes)))
        tb = np.stack([t.box for t in tracks])
        db = det_boxes.astype(np.float64)
        r = self.cfg.iou_expand_ratio
        if r > 0:
            tb, db = expand_boxes(tb, r), expand_boxes(db, r)
        return iou_matrix(tb, db)

    def _masked_iou(
        self, tracks: list[_Track], dets: Detections, det_idx: list[int]
    ) -> npt.NDArray[np.float64]:
        iou = self._iou(tracks, dets.boxes[det_idx])
        if self.cfg.class_aware and iou.size:
            t_cls = np.array([t.class_id for t in tracks])
            d_cls = dets.class_ids[det_idx]
            iou = np.where(t_cls[:, None] == d_cls[None, :], iou, 0.0)
        return iou

    def _apply_match(self, track: _Track, dets: Detections, det_i: int) -> None:
        z = xyxy_to_cxcywh(dets.boxes[det_i : det_i + 1])[0]
        track.mean, track.cov = self.kf.update(track.mean, track.cov, z)
        track.score = float(dets.scores[det_i])
        track.class_id = int(dets.class_ids[det_i])
        track.hits += 1
        track.time_since_update = 0
        track.tail.append((float(track.mean[0]), float(track.mean[1])))
        if track.status == TrackStatus.LOST or (
            track.status == TrackStatus.TENTATIVE and track.hits >= self.cfg.min_hits
        ):
            track.status = TrackStatus.CONFIRMED

    # ------------------------------------------------------------------ main step
    def update(
        self, dets: Detections, ts_ns: int, motion: MotionEstimate | None = None
    ) -> list[TrackState]:
        cfg = self.cfg
        dt = self._dt(ts_ns)
        if self._last_ts is not None:
            self.nominal_dt = 0.9 * self.nominal_dt + 0.1 * float(
                np.clip(dt, 0.2 * self.nominal_dt, 5 * self.nominal_dt)
            )
        self._last_ts = ts_ns
        self.frame_count += 1

        use_motion = motion is not None and motion.valid
        for t in self._tracks:
            if use_motion:
                assert motion is not None
                t.mean, t.cov = self.kf.warp(t.mean, t.cov, motion.affine)
            t.mean, t.cov = self.kf.predict(t.mean, t.cov, dt)
            t.age += 1
            t.time_since_update += 1

        high_idx = [i for i in range(len(dets)) if dets.scores[i] >= cfg.track_high_thresh]
        low_idx = [
            i
            for i in range(len(dets))
            if cfg.track_low_thresh <= dets.scores[i] < cfg.track_high_thresh
        ]

        pool = [t for t in self._tracks if t.status != TrackStatus.TENTATIVE]
        tentative = [t for t in self._tracks if t.status == TrackStatus.TENTATIVE]

        # Stage 1: high-confidence detections vs tracked + lost
        m1, u_pool, u_high = associate(self._masked_iou(pool, dets, high_idx), cfg.first_match_iou)
        for ti, di in m1:
            self._apply_match(pool[ti], dets, high_idx[di])
        remaining_high = [high_idx[i] for i in u_high]

        # Stage 2: low-confidence detections vs still-unmatched *tracked* (confirmed) tracks
        stage2 = [pool[i] for i in u_pool if pool[i].status == TrackStatus.CONFIRMED]
        m2, u_stage2, _ = associate(self._masked_iou(stage2, dets, low_idx), cfg.second_match_iou)
        for ti, di in m2:
            self._apply_match(stage2[ti], dets, low_idx[di])
        for i in u_stage2:
            stage2[i].status = TrackStatus.LOST

        # Stage 3: tentative tracks vs leftover high-confidence detections
        m3, _, u_rem = associate(
            self._masked_iou(tentative, dets, remaining_high), cfg.unconfirmed_match_iou
        )
        for ti, di in m3:
            self._apply_match(tentative[ti], dets, remaining_high[di])
        spawn_idx = [remaining_high[i] for i in u_rem]

        # New tracks
        for di in spawn_idx:
            if dets.scores[di] < cfg.new_track_thresh:
                continue
            z = xyxy_to_cxcywh(dets.boxes[di : di + 1])[0]
            mean, cov = self.kf.initiate(z)
            track = _Track(
                self._next_id,
                mean,
                cov,
                float(dets.scores[di]),
                int(dets.class_ids[di]),
                cfg.tail_length,
            )
            self._next_id += 1
            if cfg.min_hits <= 1:
                track.status = TrackStatus.CONFIRMED
            self._tracks.append(track)

        # Lifecycle
        survivors: list[_Track] = []
        for t in self._tracks:
            if t.status == TrackStatus.TENTATIVE:
                if t.time_since_update > cfg.tentative_max_age:
                    continue
            elif t.time_since_update > cfg.max_age_frames:
                continue
            survivors.append(t)
        self._tracks = survivors
        return self._emit()

    # ------------------------------------------------------------------ outputs
    def _emit(self) -> list[TrackState]:
        out: list[TrackState] = []
        for t in self._tracks:
            if t.status == TrackStatus.TENTATIVE:
                continue
            if t.time_since_update > self.cfg.emit_max_coast:
                continue
            fc = self.kf.rollout(t.mean, self.horizon, self.nominal_dt)
            out.append(
                TrackState(
                    track_id=t.track_id,
                    box=t.box.astype(np.float32),
                    score=t.score,
                    class_id=t.class_id,
                    status=t.status,
                    age=t.age,
                    hits=t.hits,
                    time_since_update=t.time_since_update,
                    velocity=t.mean[4:6].astype(np.float32),
                    tail=np.asarray(t.tail, dtype=np.float32).reshape(-1, 2),
                    forecast_centers=fc[:, :2].astype(np.float32),
                )
            )
        return out

    def active_boxes(self) -> npt.NDArray[np.float32]:
        """Current boxes (prev-frame coords) of every live track, e.g. for GMC masking."""
        if not self._tracks:
            return np.zeros((0, 4), dtype=np.float32)
        return np.stack([t.box for t in self._tracks]).astype(np.float32)

    def predicted_boxes(self, motion: MotionEstimate | None = None) -> npt.NDArray[np.float32]:
        """Boxes of all live tracks propagated to the *next* frame (non-mutating) - used to plan
        ROI crops before the next detections exist."""
        if not self._tracks:
            return np.zeros((0, 4), dtype=np.float32)
        boxes = []
        for t in self._tracks:
            mean, cov = t.mean, t.cov
            if motion is not None and motion.valid:
                mean, cov = self.kf.warp(mean, cov, motion.affine)
            mean, _ = self.kf.predict(mean, cov, self.nominal_dt)
            boxes.append(cxcywh_to_xyxy(mean[None, :4])[0])
        return np.stack(boxes).astype(np.float32)
