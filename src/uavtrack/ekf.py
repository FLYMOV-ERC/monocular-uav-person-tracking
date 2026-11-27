"""Extended Kalman filter for a ground-constrained target seen by a moving camera.

This is the estimator of Chapter 6.  The state is the target's planar position
and velocity on the ground plane,

    x = [X, Y, Vx, Vy]^T                                     (Eq. 6.1)

propagated with a constant-velocity, white-acceleration model (Eq. 6.2).  The
measurement is the *foot pixel* of the detection, predicted through the pinhole
projection of the ground point ``[X, Y, z_ground]`` (Eq. 6.3).

The distinguishing feature is the innovation covariance (Eq. 6.10):

    S = H P H^T + J_ext Sigma J_ext^T + R_cam

whose middle term propagates the 6-DoF uncertainty ``Sigma`` of the platform
pose into the filter.  Set ``EKFConfig.extrinsics_cov`` to enable it; leave it
``None`` for the "pose off" ablation of Section 6.3.3.  On the flight data of
that section, dropping the term takes the mean NIS to 3.4e4 against a consistent
value of 2; that measurement belongs to the recordings, which are not
redistributed here.  ``sim/mot_simulator.py`` measures the same mechanism on
synthetic data -- see the README for the numbers it actually produces.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .geometry import CameraIntrinsics, Extrinsics, ray_ground_intersection

logger = logging.getLogger(__name__)


def isotropic_pose_covariance(sigma_pose: float) -> np.ndarray:
    """``Sigma = sigma_pose^2 I_6``, the constant isotropic model of Sec. 6.2.4.

    The first three entries are the rotational perturbation (rad), the last
    three the translational one (m).  Isotropy is a modelling convenience, not a
    physical claim: the TU Berlin navigation solution does not publish its own
    covariance, so a single scale is calibrated a posteriori from the NIS.

    ``sigma_pose`` is a standard deviation.  The calibrated variance on the
    flight data is 1.5e-5, so pass ``sigma_pose = 1.5e-5 ** 0.5``.
    """
    return float(sigma_pose) ** 2 * np.eye(6)


@dataclass
class EKFConfig:
    """Filter tuning.

    Attributes
    ----------
    sigma_acc:
        Acceleration intensity of the white-acceleration process noise, m/s^2.
    sigma_meas_u, sigma_meas_v:
        Pixel measurement noise standard deviations (``R_cam``).
    sigma_init_pos, sigma_init_vel:
        Initial position / velocity standard deviations used on reset.
    z_ground:
        Height of the ground plane in world coordinates, metres.  This is
        *site-specific*, so always set it explicitly rather than relying on the
        default.  The default of ``0.0`` matches every pipeline script and the
        two cases documented in ``docs/conventions.md`` §4: on the flight data
        the vertical coordinate is ``altitude_agl``, a height above the ground,
        so the floor is ``z = 0``; on the fixed-camera recordings ``position.txt``
        gives the camera height above that same floor, so again ``z = 0``.  The
        one case that needs another value is ``--no-altitude-agl`` on the
        TU Berlin flights, which uses ``position_enu['z']`` instead: that
        navigation origin sits 0.56 m above the floor, so ``z_ground = -0.56``.
    extrinsics_cov:
        6x6 pose covariance ``Sigma`` (rotation block first, then translation),
        or ``None`` to disable the extrinsic term entirely.
    gate_threshold:
        Chi-square validation gate on the NIS, used by :meth:`EKFTracker.step`.
        A detection with NIS above it is not used to update the filter.  9.21
        is the 99% quantile of chi-square with 2 degrees of freedom.  ``None``
        disables the gate.
    reinit_gap_s:
        Re-initialization time, seconds, used by :meth:`EKFTracker.step`.  The
        filter is re-initialized from the current detection when no detection
        was received for longer than this, or when the detections of the last
        ``reinit_gap_s`` seconds were all rejected by the gate.  ``None``
        disables it.
    """

    sigma_acc: float = 0.5
    sigma_meas_u: float = 4.0
    sigma_meas_v: float = 4.0
    sigma_init_pos: float = 5.0
    sigma_init_vel: float = 1.0
    z_ground: float = 0.0
    extrinsics_cov: Optional[np.ndarray] = None
    gate_threshold: Optional[float] = None
    reinit_gap_s: Optional[float] = None


class EKFTracker:
    """Single-target ground-plane EKF driven by foot-pixel measurements."""

    def __init__(self, intrinsics: CameraIntrinsics, config: EKFConfig):
        self.intr = intrinsics
        self.cfg = config
        self.state = np.zeros(4, dtype=float)
        self.covariance = np.eye(4, dtype=float)
        self.initialized = False
        self.last_debug: Dict[str, float] = {}
        self.last_action = ""
        self._last_meas_t: Optional[float] = None
        self._last_accept_t: Optional[float] = None

    # ------------------------------------------------------------------ init

    def reset(self, pixel_uv: Tuple[float, float], extr: Extrinsics) -> bool:
        """Initialise the state by ray/ground intersection of one foot pixel.

        This is Eq. (6.4).  Velocity is set to zero with a large covariance so
        that the first measurements dominate.  Returns ``False`` (leaving the
        filter untouched) when the ray does not meet the ground ahead of the
        camera.
        """
        P_w = ray_ground_intersection(
            pixel_uv[0], pixel_uv[1], self.intr, extr, self.cfg.z_ground
        )
        if P_w is None:
            logger.debug(
                "EKF reset skipped; ray/ground intersection failed for pixel %s",
                pixel_uv,
            )
            return False
        self.state = np.array([P_w[0], P_w[1], 0.0, 0.0], dtype=float)
        pos_var = self.cfg.sigma_init_pos**2
        vel_var = self.cfg.sigma_init_vel**2
        self.covariance = np.diag([pos_var, pos_var, vel_var, vel_var])
        self.initialized = True
        self.last_debug = {}
        logger.info(
            "EKF reset at X=%.2f Y=%.2f from measurement %s",
            self.state[0],
            self.state[1],
            pixel_uv,
        )
        return True

    # --------------------------------------------------------------- predict

    def predict(self, dt: float) -> None:
        """Constant-velocity prediction with white-acceleration noise (Eq. 6.2)."""
        if not self.initialized:
            return
        if dt <= 0.0:
            logger.debug("Predict skipped due to non-positive dt=%.5f", dt)
            return
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        G = np.array(
            [
                [0.5 * dt * dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=float,
        )
        Q = (self.cfg.sigma_acc**2) * (G @ G.T)
        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + Q
        logger.debug("Predict dt=%.3f -> state=%.2f,%.2f,%.2f,%.2f", dt, *self.state)

    # ---------------------------------------------------------- measurement

    def _measurement_core(
        self, extr: Extrinsics
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Predicted pixel and the optical-frame point it came from."""
        z = self.cfg.z_ground
        X, Y = self.state[0], self.state[1]
        R = extr.R_wc
        t = extr.t_wc
        X_c = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * z + t[0]
        Y_c = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * z + t[1]
        Z_c = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * z + t[2]
        if Z_c <= 1e-6:
            return None
        u = self.intr.fx * (X_c / Z_c) + self.intr.cx
        v = self.intr.fy * (Y_c / Z_c) + self.intr.cy
        return np.array([u, v], dtype=float), np.array([X_c, Y_c, Z_c], dtype=float)

    def _measurement_jacobian(self, extr: Extrinsics, pc: np.ndarray) -> np.ndarray:
        """Exact analytic ``H`` (2x4) of Eq. (6.7).

        Only the two planar coordinates of the state reach the pixel (the height
        is fixed by the ground-plane constraint and the velocities enter only
        through the prediction step), so the last two columns are zero.
        """
        R = extr.R_wc
        a, b = R[0, 0], R[0, 1]
        d, e = R[1, 0], R[1, 1]
        g, h = R[2, 0], R[2, 1]
        X_c, Y_c, Z_c = pc
        fx, fy = self.intr.fx, self.intr.fy
        denom = Z_c * Z_c
        H = np.zeros((2, 4), dtype=float)
        H[0, 0] = fx * ((a * Z_c - X_c * g) / denom)
        H[0, 1] = fx * ((b * Z_c - X_c * h) / denom)
        H[1, 0] = fy * ((d * Z_c - Y_c * g) / denom)
        H[1, 1] = fy * ((e * Z_c - Y_c * h) / denom)
        return H

    def innovation_covariance(
        self, extr: Extrinsics, pc: np.ndarray, H: np.ndarray
    ) -> np.ndarray:
        """``S = H P H^T + J_ext Sigma J_ext^T + R_cam`` (Eq. 6.10)."""
        R_meas = np.diag([self.cfg.sigma_meas_u**2, self.cfg.sigma_meas_v**2])
        S = H @ self.covariance @ H.T + R_meas
        if self.cfg.extrinsics_cov is not None:
            J_ext = compute_extrinsics_jacobian(self.intr, pc)
            S = S + J_ext @ self.cfg.extrinsics_cov @ J_ext.T
        return S

    # ---------------------------------------------------------------- update

    def update(self, z_meas: Tuple[float, float], extr: Extrinsics) -> bool:
        """Standard EKF update; returns ``False`` if the prediction is degenerate."""
        core = self._measurement_core(extr)
        if core is None:
            return False
        z_pred, pc = core
        H = self._measurement_jacobian(extr, pc)
        innovation = np.asarray(z_meas, dtype=float) - z_pred
        S = self.innovation_covariance(extr, pc, H)
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        K = self.covariance @ H.T @ S_inv
        self.state = self.state + K @ innovation
        self.covariance = (np.eye(4) - K @ H) @ self.covariance
        nis = float(innovation @ S_inv @ innovation)
        self.last_debug = {
            "innovation_norm": float(np.linalg.norm(innovation)),
            "innovation_u": float(innovation[0]),
            "innovation_v": float(innovation[1]),
            "logdet_S": float(np.linalg.slogdet(S)[1]),
            "nis": nis,
            "depth": float(pc[2]),
        }
        logger.debug(
            "Update pixel=%s innovation=(%.2f, %.2f) depth=%.2f NIS=%.3g",
            z_meas,
            innovation[0],
            innovation[1],
            pc[2],
            nis,
        )
        return True

    def nis(self, z_meas: Tuple[float, float], extr: Extrinsics) -> Optional[float]:
        """NIS of a measurement against the current prediction, without updating.

        Returns ``None`` if the filter is not initialized or the prediction is
        degenerate.
        """
        if not self.initialized:
            return None
        core = self._measurement_core(extr)
        if core is None:
            return None
        z_pred, pc = core
        H = self._measurement_jacobian(extr, pc)
        innovation = np.asarray(z_meas, dtype=float) - z_pred
        S = self.innovation_covariance(extr, pc, H)
        try:
            return float(innovation @ np.linalg.solve(S, innovation))
        except np.linalg.LinAlgError:
            return None

    def step(self, z_meas: Tuple[float, float], extr: Extrinsics, t: float) -> str:
        """Handle one detection at time ``t`` (seconds) with gate and re-init.

        Call :meth:`predict` first, as for :meth:`update`.  The detection
        initializes the filter if there is no track yet, or if no detection was
        received in the last ``reinit_gap_s`` seconds.  Otherwise its NIS is
        tested against ``gate_threshold``.  A detection inside the gate updates
        the filter.  One outside the gate is rejected, unless no detection was
        accepted in the last ``reinit_gap_s`` seconds, in which case the filter
        is re-initialized from it.

        Returns what was done: ``"init"``, ``"update"``, ``"reject"``,
        ``"reinit"`` or ``"skip"`` (geometry failed).  The same value is kept in
        :attr:`last_action`.
        """
        gap = self.cfg.reinit_gap_s
        stale = (
            gap is not None
            and self._last_meas_t is not None
            and t - self._last_meas_t > gap
        )
        self._last_meas_t = t
        if not self.initialized or stale:
            action = "init" if self.reset(z_meas, extr) else "skip"
        else:
            action = "update"
            gate = self.cfg.gate_threshold
            if gate is not None:
                nis = self.nis(z_meas, extr)
                if nis is not None and nis > gate:
                    lost = (
                        gap is not None
                        and self._last_accept_t is not None
                        and t - self._last_accept_t > gap
                    )
                    if lost:
                        action = "reinit" if self.reset(z_meas, extr) else "skip"
                    else:
                        action = "reject"
                        self.last_debug = {"nis": nis}
            if action == "update" and not self.update(z_meas, extr):
                action = "skip"
        if action in ("init", "update", "reinit"):
            self._last_accept_t = t
        self.last_action = action
        logger.debug("Step t=%.3f pixel=%s -> %s", t, z_meas, action)
        return action

    @property
    def position(self) -> np.ndarray:
        """Planar position estimate ``[X, Y]``."""
        return self.state[:2].copy()

    def position_3d(self) -> np.ndarray:
        """Estimate lifted onto the ground plane, ``[X, Y, z_ground]``."""
        return np.array([self.state[0], self.state[1], self.cfg.z_ground], dtype=float)


def compute_extrinsics_jacobian(
    intr: CameraIntrinsics, pc: np.ndarray
) -> np.ndarray:
    """Extrinsic Jacobian ``J_ext`` (2x6) of Eq. (6.9).

    ``pc`` is the target point expressed in the optical frame.  The pose
    perturbation is ordered ``[delta_theta (3), delta_t (3)]``, so the left
    block is ``-J_pi [p]_x`` and the right block is ``J_pi``.
    """
    fx, fy = intr.fx, intr.fy
    X_c, Y_c, Z_c = (float(v) for v in np.asarray(pc, dtype=float).reshape(3))
    J_proj = np.array(
        [
            [fx / Z_c, 0.0, -fx * X_c / (Z_c**2)],
            [0.0, fy / Z_c, -fy * Y_c / (Z_c**2)],
        ],
        dtype=float,
    )
    skew = np.array(
        [
            [0.0, -Z_c, Y_c],
            [Z_c, 0.0, -X_c],
            [-Y_c, X_c, 0.0],
        ],
        dtype=float,
    )
    return np.hstack([-J_proj @ skew, J_proj])
