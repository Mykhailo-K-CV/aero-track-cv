import math

import numpy as np
import pytest

from aero_track.domain.config import CameraConfig
from aero_track.domain.geometry import CameraModel


def make_cam(dist: list[float] | None = None, model: str = "pinhole") -> CameraModel:
    return CameraModel(
        CameraConfig(
            width=1920,
            height=1080,
            fx=1000.0,
            fy=1010.0,
            cx=955.0,
            cy=545.0,
            dist_coeffs=dist or [],
            model=model,  # type: ignore[arg-type]
        )
    )


def test_principal_point_is_zero_angle() -> None:
    yaw, pitch = make_cam().pixel_to_angles(955.0, 545.0)
    assert yaw == pytest.approx(0.0, abs=1e-12)
    assert pitch == pytest.approx(0.0, abs=1e-12)


def test_pinhole_closed_form_and_signs() -> None:
    cam = make_cam()
    yaw, pitch = cam.pixel_to_angles(
        955.0 + 1000.0, 545.0 - 1010.0
    )  # right and up by 1 focal length
    assert yaw == pytest.approx(45.0, abs=1e-9)  # right -> positive
    # elevation of ray (1, -1, 1) -> atan(1 / sqrt(2)); positive = up
    assert pitch == pytest.approx(math.degrees(math.atan(1 / math.sqrt(2))), abs=1e-9)
    yaw2, pitch2 = cam.pixel_to_angles(955.0 - 1000.0, 545.0 + 1010.0)
    assert yaw2 == pytest.approx(-45.0, abs=1e-9)
    assert pitch2 == pytest.approx(-pitch, abs=1e-9)


def test_differs_from_naive_linear_approximation_at_edges() -> None:
    cam = make_cam()
    hfov = 2 * math.degrees(math.atan(1920 / 2 / 1000.0))
    u = 955.0 + 480.0  # half-way between the principal point and the right edge
    naive = (u - 955.0) / (1920 / 2) * (hfov / 2)
    exact, _ = cam.pixel_to_angles(u, 545.0)
    assert abs(exact - naive) > 2.0  # linear approximation is visibly wrong off-axis
    assert exact == pytest.approx(math.degrees(math.atan((u - 955.0) / 1000.0)), abs=1e-9)


@pytest.mark.parametrize(
    ("dist", "model"),
    [
        ([-0.30, 0.10, 0.001, -0.0005, 0.0], "pinhole"),
        ([-0.25, 0.08, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0], "pinhole"),
        ([0.05, -0.01, 0.002, -0.001], "fisheye"),
    ],
)
def test_distorted_roundtrip_is_exact(dist: list[float], model: str) -> None:
    cam = make_cam(dist, model)
    rng = np.random.default_rng(0)
    px = np.stack([rng.uniform(100, 1800, 50), rng.uniform(80, 1000, 50)], axis=1)
    angles = cam.pixels_to_angles(px)
    back = cam.angles_to_pixels(angles)
    np.testing.assert_allclose(back, px, atol=1e-3)


def test_distortion_changes_angle_vs_ideal_pinhole() -> None:
    ideal = make_cam()
    dist = make_cam([-0.3, 0.1, 0.0, 0.0, 0.0])
    a_ideal = ideal.pixel_to_angles(1800.0, 900.0)
    a_dist = dist.pixel_to_angles(1800.0, 900.0)
    assert abs(a_ideal[0] - a_dist[0]) > 1.0  # barrel distortion must be corrected


def test_empty_input() -> None:
    assert make_cam([-0.1, 0, 0, 0, 0]).pixels_to_angles(np.zeros((0, 2))).shape == (0, 2)


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        CameraConfig(width=10, height=10, fx=1, fy=1, cx=0, cy=0, dist_coeffs=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        CameraConfig(width=10, height=10, fx=-1, fy=1, cx=0, cy=0)
