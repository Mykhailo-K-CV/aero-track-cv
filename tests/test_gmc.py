import cv2
import numpy as np
import pytest

from aero_track.domain.config import GMCConfig
from aero_track.tracking.gmc import GlobalMotionCompensator, warp_boxes

H, W = 480, 640


def texture(seed: int, h: int = H, w: int = W) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 1.6)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def affine(tx: float, ty: float, rot_deg: float = 0.0, scale: float = 1.0) -> np.ndarray:
    m = cv2.getRotationMatrix2D((W / 2, H / 2), rot_deg, scale)  # maps prev -> curr
    m[:, 2] += (tx, ty)
    return m


def warp(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def assert_affine_close(est: np.ndarray, true: np.ndarray, tol_t: float = 0.5) -> None:
    np.testing.assert_allclose(est[:, :2], true[:, :2], atol=2e-3)
    np.testing.assert_allclose(est[:, 2], true[:, 2], atol=tol_t)


@pytest.mark.parametrize("scale", [1.0, 0.5])
@pytest.mark.parametrize(
    ("tx", "ty", "rot", "zoom"),
    [(12.0, -7.0, 0.0, 1.0), (-25.5, 18.0, 1.5, 1.0), (5.0, 5.0, -2.0, 1.03)],
)
def test_recovers_known_similarity(
    scale: float, tx: float, ty: float, rot: float, zoom: float
) -> None:
    base = texture(1)
    m = affine(tx, ty, rot, zoom)
    gmc = GlobalMotionCompensator(GMCConfig(scale=scale))
    first = gmc.estimate(base)
    assert not first.valid  # needs a previous frame
    est = gmc.estimate(warp(base, m))
    assert est.valid and est.n_inliers >= 10
    assert_affine_close(est.affine, m, tol_t=0.6)


def test_track_box_mask_excludes_independently_moving_object() -> None:
    bg = texture(2)
    obj = texture(3, 400, 560)  # object covers 73% of the frame, so it dominates unmasked RANSAC
    region = (slice(40, 440), slice(40, 600))
    prev = bg.copy()
    prev[region] = obj
    shift = (8.0, 4.0)
    m = affine(*shift)
    curr = warp(bg, m)
    # the object moves (-4, +4) px in the image, i.e. 12 px left of the background's motion
    ys, xs = slice(40 + 4, 440 + 4), slice(40 - 4, 600 - 4)
    curr[ys, xs] = obj

    box = np.array([[40, 40, 600, 440]], dtype=float)  # tracker box in prev-frame coordinates

    masked = GlobalMotionCompensator(GMCConfig(scale=1.0, box_mask_margin=0.03, lk_levels=1))
    masked.estimate(prev)
    est = masked.estimate(curr, exclude_boxes=box)
    assert est.valid
    assert_affine_close(est.affine, m, tol_t=0.6)

    unmasked = GlobalMotionCompensator(GMCConfig(scale=1.0, lk_levels=1))
    unmasked.estimate(prev)
    est_u = unmasked.estimate(curr)
    assert abs(est_u.affine[0, 2] - shift[0]) > 5.0  # locks on the object when not masked


def test_osd_region_mask_ignores_static_overlay() -> None:
    bg = texture(4)
    osd = texture(5, H, 400)  # static, identical in both frames, 62% of the width
    prev = bg.copy()
    prev[:, :400] = osd
    m = affine(10.0, -6.0)
    curr = warp(bg, m)
    curr[:, :400] = osd

    plain = GlobalMotionCompensator(GMCConfig(scale=1.0))
    plain.estimate(prev)
    est_p = plain.estimate(curr)
    assert (not est_p.valid) or abs(est_p.affine[0, 2]) < 2.0  # fooled by the static overlay

    cfg = GMCConfig(scale=1.0, osd_regions=[[0.0, 0.0, 0.65, 1.0]])
    masked = GlobalMotionCompensator(cfg)
    masked.estimate(prev)
    est = masked.estimate(curr)
    assert est.valid
    assert_affine_close(est.affine, m, tol_t=1.0)


def test_mask_construction() -> None:
    g = GlobalMotionCompensator(
        GMCConfig(scale=0.5, box_mask_margin=0.0, osd_regions=[[0, 0, 0.5, 0.25]])
    )
    mask = g.build_mask((100, 200), np.array([[100, 40, 160, 80]]))  # full-res box -> (50,20,80,40)
    assert mask[0, 0] == 0 and mask[24, 99] == 0 and mask[24, 100] == 255 and mask[25, 0] == 255
    assert mask[30, 60] == 0 and mask[30, 90] == 255
    assert mask[mask == 0].size > 0


def test_blank_frames_and_disabled_return_identity() -> None:
    g = GlobalMotionCompensator(GMCConfig())
    blank = np.full((H, W, 3), 90, np.uint8)
    g.estimate(blank)
    est = g.estimate(blank)
    assert not est.valid
    np.testing.assert_array_equal(est.affine, np.eye(2, 3))
    off = GlobalMotionCompensator(GMCConfig(enabled=False))
    off.estimate(texture(1))
    assert not off.estimate(texture(1)).valid


def test_reset_and_size_change() -> None:
    g = GlobalMotionCompensator()
    g.estimate(texture(1))
    g.reset()
    assert not g.estimate(texture(1)).valid
    g.estimate(texture(1, 300, 400))  # different resolution must not crash
    assert not g.estimate(texture(1, 240, 320)).valid


def test_warp_boxes() -> None:
    out = warp_boxes([[0, 0, 10, 20]], [[1, 0, 5], [0, 1, -3]])
    np.testing.assert_allclose(out, [[5, -3, 15, 17]])
    rot = warp_boxes([[0, 0, 10, 20]], [[0, -1, 0], [1, 0, 0]])  # 90 deg
    np.testing.assert_allclose(rot, [[-20, 0, 0, 10]], atol=1e-9)
    assert warp_boxes(np.zeros((0, 4)), np.eye(2, 3)).shape == (0, 4)
