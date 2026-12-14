import numpy as np
import pytest

from aero_track.domain.config import ForecastConfig, KalmanConfig, TrackerConfig
from aero_track.domain.types import Detections, MotionEstimate, TrackStatus
from aero_track.tracking.bytetrack import ByteTracker, associate
from aero_track.tracking.kalman import CVKalmanFilter

DT = 1 / 30
NS = int(DT * 1e9)


def det(boxes: list[list[float]], scores: list[float] | float = 0.9, cls: int = 0) -> Detections:
    n = len(boxes)
    s = [scores] * n if isinstance(scores, float) else scores
    return Detections(
        np.array(boxes, np.float32).reshape(-1, 4),
        np.array(s, np.float32),
        np.full(n, cls, np.int32),
    )


def box_at(cx: float, cy: float, w: float = 20, h: float = 20) -> list[float]:
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


# ----------------------------------------------------------------------------- Kalman filter
def test_kf_converges_to_true_velocity() -> None:
    kf = CVKalmanFilter()
    rng = np.random.default_rng(0)
    v = np.array([120.0, -60.0])  # px/s
    mean, cov = kf.initiate([100, 100, 20, 20])
    for k in range(1, 60):
        mean, cov = kf.predict(mean, cov, DT)
        z = np.array([100 + v[0] * k * DT, 100 + v[1] * k * DT, 20, 20]) + rng.normal(0, 0.5, 4)
        mean, cov = kf.update(mean, cov, z)
    np.testing.assert_allclose(mean[4:6], v, atol=6.0)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_kf_dynamic_dt_mean_is_consistent_and_uncertainty_grows() -> None:
    kf = CVKalmanFilter()
    mean, cov = kf.initiate([0, 0, 20, 20])
    mean[4:6] = [50, 10]
    m1, c1 = kf.predict(mean, cov, 0.1)
    m2, _c2 = kf.predict(*kf.predict(mean, cov, 0.05), 0.05)
    np.testing.assert_allclose(m1[:2], m2[:2], atol=1e-9)
    np.testing.assert_allclose(m1[:2], [5.0, 1.0], atol=1e-9)
    _, c_long = kf.predict(mean, cov, 0.5)
    assert c_long[0, 0] > c1[0, 0] > cov[0, 0]  # longer gap (dropped frames) -> larger uncertainty


def test_kf_rollout_is_linear_extrapolation() -> None:
    kf = CVKalmanFilter()
    mean = np.array([10.0, 20.0, 30.0, 40.0, 3.0, -2.0, 0.0, 0.0])
    out = kf.rollout(mean, 5, 0.1)
    assert out.shape == (5, 4)
    np.testing.assert_allclose(out[:, 0], 10 + 3 * 0.1 * np.arange(1, 6))
    np.testing.assert_allclose(out[:, 1], 20 - 2 * 0.1 * np.arange(1, 6))
    np.testing.assert_allclose(out[:, 2], 30)
    covs = kf.rollout_covariance(mean, np.eye(8), 3, 0.1)
    assert len(covs) == 3
    assert covs[2][0, 0] > covs[0][0, 0]


def test_kf_gating_distance_prefers_close_measurement() -> None:
    kf = CVKalmanFilter()
    mean, cov = kf.initiate([100, 100, 20, 20])
    d = kf.gating_distance(mean, cov, [[100, 100, 20, 20], [140, 100, 20, 20]])
    assert d[0] < d[1]


def test_kf_warp_translation_rotation_scale() -> None:
    kf = CVKalmanFilter()
    mean = np.array([100.0, 50.0, 20.0, 10.0, 30.0, 0.0, 2.0, 1.0])
    cov = np.eye(8) * 4.0
    # pure translation: position moves, velocity & size untouched
    m, _ = kf.warp(mean, cov, [[1, 0, 25], [0, 1, -10]])
    np.testing.assert_allclose(m[:2], [125, 40])
    np.testing.assert_allclose(m[4:], mean[4:])
    np.testing.assert_allclose(m[2:4], [20, 10])
    # 90 deg rotation about origin: velocity rotates too
    m, _ = kf.warp(mean, cov, [[0, -1, 0], [1, 0, 0]])
    np.testing.assert_allclose(m[:2], [-50, 100], atol=1e-9)
    np.testing.assert_allclose(m[4:6], [0, 30], atol=1e-9)
    # 2x zoom: sizes and velocities double
    m, c = kf.warp(mean, cov, [[2, 0, 0], [0, 2, 0]])
    np.testing.assert_allclose(m[2:4], [40, 20])
    np.testing.assert_allclose(m[4:6], [60, 0])
    assert c[0, 0] == pytest.approx(16.0)
    assert np.allclose(c, c.T)


# ----------------------------------------------------------------------------- association
def test_associate_hungarian_with_gate() -> None:
    iou = np.array([[0.9, 0.1], [0.8, 0.0]])
    matches, ur, uc = associate(iou, 0.2)
    assert matches == [(0, 0)] and ur == [1] and uc == [1]
    assert associate(np.zeros((0, 3)), 0.2) == ([], [], [0, 1, 2])


# ----------------------------------------------------------------------------- tracker
def run(
    tracker: ByteTracker,
    frames: list[Detections],
    motions: list[MotionEstimate | None] | None = None,
):
    out = []
    for i, d in enumerate(frames):
        m = motions[i] if motions else None
        out.append(tracker.update(d, i * NS, m))
    return out


def moving_frames(
    n: int, v: tuple[float, float] = (6.0, 0.0), start: tuple[float, float] = (100, 100)
):
    return [det([box_at(start[0] + v[0] * i, start[1] + v[1] * i)]) for i in range(n)]


def test_tentative_to_confirmed_and_false_positive_suppressed() -> None:
    tr = ByteTracker(TrackerConfig(min_hits=3))
    out = run(tr, moving_frames(5))
    assert [len(o) for o in out] == [0, 0, 1, 1, 1]
    assert out[-1][0].status == TrackStatus.CONFIRMED
    # a lone one-frame detection never produces output
    tr2 = ByteTracker(TrackerConfig(min_hits=3))
    out2 = run(tr2, [det([box_at(50, 50)])] + [Detections.empty()] * 5)
    assert all(len(o) == 0 for o in out2)


def test_id_survives_occlusion_gap() -> None:
    cfg = TrackerConfig(min_hits=2, max_age_frames=30, emit_max_coast=3)
    tr = ByteTracker(cfg)
    frames = (
        moving_frames(6)
        + [Detections.empty()] * 5
        + [det([box_at(100 + 6 * i, 100)]) for i in range(11, 16)]
    )
    out = run(tr, frames)
    ids = {t.track_id for o in out for t in o}
    assert ids == {1}
    assert any(o and o[0].time_since_update > 0 for o in out)  # coasted through the gap
    assert out[-1][0].time_since_update == 0
    # position after reappearance is continuous with the motion (no reinit jump)
    assert out[-1][0].center[0] == pytest.approx(100 + 6 * 15, abs=3)


def test_track_dies_after_max_age() -> None:
    tr = ByteTracker(TrackerConfig(min_hits=2, max_age_frames=4))
    run(tr, moving_frames(4))
    run_empty = [tr.update(Detections.empty(), (10 + i) * NS) for i in range(8)]
    assert all(len(o) == 0 for o in run_empty)
    assert tr.active_boxes().shape == (0, 4)
    out = tr.update(det([box_at(400, 400)]), 30 * NS)
    assert out == []  # re-detections start a *new* tentative track
    ids = {t.track_id for o in run(tr, [det([box_at(400, 400)])] * 3) for t in o}
    assert ids == {2}


def test_low_confidence_second_stage_keeps_track_updated() -> None:
    cfg = TrackerConfig(min_hits=2, track_high_thresh=0.5, track_low_thresh=0.1)
    tr = ByteTracker(cfg)
    frames = moving_frames(5)
    blurred = [det([box_at(100 + 6 * i, 100)], 0.25) for i in range(5, 9)]  # motion blur: low score
    out = run(tr, frames + blurred)
    tail = [o[0] for o in out[5:]]
    assert all(t.track_id == 1 for t in tail)
    assert all(t.time_since_update == 0 for t in tail)  # updated via stage 2, not coasting
    assert all(t.status == TrackStatus.CONFIRMED for t in tail)


def test_low_confidence_alone_never_spawns_tracks() -> None:
    tr = ByteTracker(TrackerConfig(min_hits=1))
    out = run(tr, [det([box_at(10, 10)], 0.2)] * 5)
    assert all(len(o) == 0 for o in out)


def test_crossing_objects_keep_identities() -> None:
    tr = ByteTracker(TrackerConfig(min_hits=2))
    frames = []
    for i in range(30):
        a = box_at(100 + 8 * i, 100 + 3 * i, 24, 24)  # moves right/down
        b = box_at(
            340 - 8 * i, 100 + 3 * i + 30, 24, 24
        )  # moves left, 30 px lower: they pass each other
        frames.append(det([a, b]))
    out = run(tr, frames)
    first = {t.track_id: t.center[0] for t in out[1]}
    last = {t.track_id: t.center[0] for t in out[-1]}
    assert set(first) == set(last) and len(last) == 2  # no ID churn
    left_start = min(first, key=lambda k: first[k])
    assert last[left_start] == pytest.approx(
        100 + 8 * 29, abs=3
    )  # still follows the rightward mover
    right_start = max(first, key=lambda k: first[k])
    assert last[right_start] == pytest.approx(340 - 8 * 29, abs=3)


def test_class_aware_matching() -> None:
    aware = ByteTracker(TrackerConfig(min_hits=1, class_aware=True))
    aware.update(det([box_at(50, 50)], cls=0), 0)
    out = aware.update(det([box_at(52, 50)], cls=1), NS)
    assert [t.track_id for t in out] == [2]  # class change -> different object

    agnostic = ByteTracker(TrackerConfig(min_hits=1, class_aware=False))
    agnostic.update(det([box_at(50, 50)], cls=0), 0)
    out = agnostic.update(det([box_at(52, 50)], cls=1), NS)
    assert [t.track_id for t in out] == [1]


def test_gmc_prior_preserves_identity_under_camera_pan() -> None:
    """Static ground target, camera pans 40 px/frame: in image space the 20 px box jumps by
    2x its size per frame (IoU = 0). Without compensation the track breaks; with GMC it holds."""
    pan = 40.0
    frames = [det([box_at(300 + pan * i, 200)]) for i in range(10)]
    motion = MotionEstimate(np.array([[1, 0, pan], [0, 1, 0]], float), valid=True, n_inliers=50)

    cfg = TrackerConfig(min_hits=2)
    tr_off = ByteTracker(cfg)
    ids_off = {t.track_id for o in run(tr_off, frames) for t in o}
    tr_on = ByteTracker(cfg)
    out_on = run(tr_on, frames, [None] + [motion] * 9)  # type: ignore[list-item]
    ids_on = {t.track_id for o in out_on for t in o}

    assert ids_on == {1}
    assert ids_off != ids_on  # uncompensated: every frame is a miss, no track is ever confirmed
    # compensated velocity is world-relative: ~0 px/s even though image-plane motion is 1200 px/s
    assert np.linalg.norm(out_on[-1][0].velocity) < 100


def test_forecast_and_tail_outputs() -> None:
    tr = ByteTracker(TrackerConfig(min_hits=2, tail_length=10), ForecastConfig(horizon_frames=8))
    out = run(tr, moving_frames(25, v=(6.0, 3.0)))
    t = out[-1][0]
    assert t.forecast_centers.shape == (8, 2)
    assert len(t.tail) == 10
    step = t.forecast_centers[1] - t.forecast_centers[0]
    assert step[0] == pytest.approx(6.0, abs=1.0)
    assert step[1] == pytest.approx(3.0, abs=1.0)
    assert t.forecast_centers[0, 0] > t.center[0]


def test_predicted_boxes_are_non_mutating_and_lead_the_track() -> None:
    tr = ByteTracker(TrackerConfig(min_hits=2))
    run(tr, moving_frames(10))
    before = tr.active_boxes().copy()
    pred = tr.predicted_boxes()
    np.testing.assert_array_equal(tr.active_boxes(), before)
    assert pred[0, 0] > before[0, 0]
    assert ByteTracker().predicted_boxes().shape == (0, 4)


def test_irregular_timestamps_use_actual_dt() -> None:
    tr = ByteTracker(TrackerConfig(min_hits=1))
    v = 300.0  # px/s
    ts = [0, 33_000_000, 66_000_000, 200_000_000, 233_000_000]  # a 134 ms gap (dropped frames)
    last = []
    for t in ts:
        last = tr.update(det([box_at(100 + v * t * 1e-9, 100)]), t)
    assert last[0].velocity[0] == pytest.approx(v, rel=0.15)


def test_default_kalman_config_validation() -> None:
    with pytest.raises(ValueError):
        KalmanConfig(pos_acc_std=-1)
    with pytest.raises(ValueError):
        TrackerConfig(track_low_thresh=0.9, track_high_thresh=0.3)
