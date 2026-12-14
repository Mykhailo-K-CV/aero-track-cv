"""8-state constant-velocity Kalman filter with dynamic ``dt`` and N-step rollout.

State ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (pixels, pixels/second). Measurement
``z = [cx, cy, w, h]``. Because capture may drop frames, ``dt`` is supplied on every
``predict`` (seconds, from frame timestamps) and the process noise follows the discrete
white-noise-acceleration model so that uncertainty grows consistently with elapsed time:

    Q_axis = sigma_a^2 * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]

Noise magnitudes scale with the current box height, giving range-invariant tuning.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from aero_track.domain.config import KalmanConfig

Vec = npt.NDArray[np.float64]
Mat = npt.NDArray[np.float64]

_H: Mat = np.hstack([np.eye(4), np.zeros((4, 4))])


class CVKalmanFilter:
    def __init__(self, cfg: KalmanConfig | None = None) -> None:
        self.cfg = cfg or KalmanConfig()
        c = self.cfg
        self._acc_std = np.array([c.pos_acc_std, c.pos_acc_std, c.size_acc_std, c.size_acc_std])
        self._meas_std = np.array(
            [c.meas_std_pos, c.meas_std_pos, c.meas_std_size, c.meas_std_size]
        )

    # ------------------------------------------------------------------ model matrices
    @staticmethod
    def transition(dt: float) -> Mat:
        f = np.eye(8)
        f[:4, 4:] = np.eye(4) * dt
        return f

    def process_noise(self, height: float, dt: float) -> Mat:
        scale = max(height, self.cfg.min_box_size)
        q = np.zeros((8, 8))
        sig2 = (self._acc_std * scale) ** 2
        for i in range(4):
            q[i, i] = sig2[i] * dt**4 / 4
            q[i, i + 4] = q[i + 4, i] = sig2[i] * dt**3 / 2
            q[i + 4, i + 4] = sig2[i] * dt**2
        return q

    def measurement_noise(self, height: float) -> Mat:
        scale = max(height, self.cfg.min_box_size)
        return np.diag((self._meas_std * scale) ** 2)

    # ------------------------------------------------------------------ filter steps
    def initiate(self, measurement: npt.ArrayLike) -> tuple[Vec, Mat]:
        z = np.asarray(measurement, dtype=np.float64).reshape(4)
        mean = np.concatenate([z, np.zeros(4)])
        scale = max(z[3], self.cfg.min_box_size)
        std = np.concatenate(
            [self._meas_std * scale * 2.0, np.full(4, self.cfg.init_vel_std * scale)]
        )
        return mean, np.diag(std**2)

    def predict(self, mean: Vec, cov: Mat, dt: float) -> tuple[Vec, Mat]:
        f = self.transition(dt)
        mean_p = f @ mean
        mean_p[2:4] = np.maximum(mean_p[2:4], self.cfg.min_box_size)
        cov_p = f @ cov @ f.T + self.process_noise(float(mean[3]), dt)
        return mean_p, 0.5 * (cov_p + cov_p.T)

    def project(self, mean: Vec, cov: Mat) -> tuple[Vec, Mat]:
        s = _H @ cov @ _H.T + self.measurement_noise(float(mean[3]))
        return _H @ mean, s

    def update(self, mean: Vec, cov: Mat, measurement: npt.ArrayLike) -> tuple[Vec, Mat]:
        z = np.asarray(measurement, dtype=np.float64).reshape(4)
        _, s = self.project(mean, cov)
        r = self.measurement_noise(float(mean[3]))
        pht = cov @ _H.T
        gain = np.linalg.solve(s, pht.T).T  # K = P H^T S^-1
        mean_u = mean + gain @ (z - _H @ mean)
        ikh = np.eye(8) - gain @ _H
        cov_u = ikh @ cov @ ikh.T + gain @ r @ gain.T  # Joseph form: stays PSD
        mean_u[2:4] = np.maximum(mean_u[2:4], self.cfg.min_box_size)
        return mean_u, 0.5 * (cov_u + cov_u.T)

    def gating_distance(self, mean: Vec, cov: Mat, measurements: npt.ArrayLike) -> Vec:
        """Squared Mahalanobis distance of ``measurements`` (M,4) to the projected state."""
        zm, s = self.project(mean, cov)
        d = np.asarray(measurements, dtype=np.float64).reshape(-1, 4) - zm
        sol = np.linalg.solve(s, d.T)
        return np.asarray(np.einsum("ij,ji->i", d, sol), dtype=np.float64)

    # ------------------------------------------------------------------ extras
    @staticmethod
    def warp(mean: Vec, cov: Mat, affine: npt.ArrayLike) -> tuple[Vec, Mat]:
        """Re-express a state in the next frame's pixel coordinates (global motion compensation).

        Positions undergo the full affine map; velocities only its linear part (a translation
        does not change velocity); sizes scale with sqrt|det A|. Covariance is propagated
        through the same linear map so uncertainty stays geometrically consistent.
        """
        m = np.asarray(affine, dtype=np.float64).reshape(2, 3)
        a, t = m[:, :2], m[:, 2]
        s = float(np.sqrt(abs(np.linalg.det(a))))
        mean_w = mean.copy()
        mean_w[0:2] = a @ mean[0:2] + t
        mean_w[2:4] = mean[2:4] * s
        mean_w[4:6] = a @ mean[4:6]
        mean_w[6:8] = mean[6:8] * s
        tm = np.eye(8)
        tm[0:2, 0:2] = a
        tm[4:6, 4:6] = a
        tm[2, 2] = tm[3, 3] = tm[6, 6] = tm[7, 7] = s
        cov_w = tm @ cov @ tm.T
        return mean_w, 0.5 * (cov_w + cov_w.T)

    def rollout(self, mean: Vec, n_steps: int, dt: float) -> Vec:
        """Deterministic constant-velocity forecast: (n_steps, 4) boxes ``[cx, cy, w, h]``
        at ``t + k*dt`` for k = 1..n_steps (no covariance needed for the point forecast)."""
        k = (np.arange(1, n_steps + 1, dtype=np.float64) * dt)[:, None]
        out = mean[None, :4] + k * mean[None, 4:]
        out[:, 2:4] = np.maximum(out[:, 2:4], self.cfg.min_box_size)
        return out

    def rollout_covariance(self, mean: Vec, cov: Mat, n_steps: int, dt: float) -> list[Mat]:
        """Predicted state covariance at each of the next ``n_steps`` (uncertainty cone)."""
        covs: list[Mat] = []
        f = self.transition(dt)
        q = self.process_noise(float(mean[3]), dt)
        p = cov
        for _ in range(n_steps):
            p = f @ p @ f.T + q
            covs.append(p)
        return covs
