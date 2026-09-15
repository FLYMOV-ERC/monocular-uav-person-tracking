"""Numeric end-to-end checks of the estimator on real recorded poses.

Two things are verified here that unit tests of the individual pieces cannot:

1. The **navigation branch** loads and behaves. The shipped telemetry sample
   (``data/telemetry/flying_1_telemetry_sync.json``, drone pose only -- see
   ``data/README.md``) is run through ``TelemetryPoseProvider`` and the resulting
   camera centres are checked against the recorded altitude, which is the
   assertion that caught the frame bug described in ``docs/coordinate-frames.md``.

2. The **analytic Jacobians** of Eqs. (6.7) and (6.9) match finite
   differences. Those two matrices are the methodological core of Chapter 6 and
   are exactly the kind of thing that stays plausibly wrong for a long time: a
   sign error in the extrinsic Jacobian does not crash anything, it just
   quietly mis-scales the innovation covariance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavtrack.ekf import (
    EKFConfig,
    EKFTracker,
    compute_extrinsics_jacobian,
    isotropic_pose_covariance,
)
from uavtrack.frames import CameraMount, camera_extrinsics
from uavtrack.geometry import (
    CameraIntrinsics,
    Extrinsics,
    project_point,
    ray_ground_intersection,
)
from uavtrack.telemetry import TelemetryPoseProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
TELEMETRY_PATH = REPO_ROOT / "data" / "telemetry" / "flying_1_telemetry_sync.json"

INTRINSICS = CameraIntrinsics(
    fx=1592.257037, fy=1513.221924, cx=640.451350, cy=434.127426
)


# --------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def provider() -> TelemetryPoseProvider:
    if not TELEMETRY_PATH.exists():  # pragma: no cover - the file is committed
        pytest.skip(f"telemetry sample missing: {TELEMETRY_PATH}")
    return TelemetryPoseProvider(TELEMETRY_PATH)


@pytest.fixture(scope="module")
def plain_provider() -> TelemetryPoseProvider:
    """Same file, but with a zero-offset mount so the algebra is exact."""
    if not TELEMETRY_PATH.exists():  # pragma: no cover
        pytest.skip(f"telemetry sample missing: {TELEMETRY_PATH}")
    return TelemetryPoseProvider(
        TELEMETRY_PATH, mount=CameraMount(offset_body=np.zeros(3))
    )


def sample_extrinsics() -> Extrinsics:
    """A hand-built pose: 8 m up, pitched 30 degrees down, yawed 40 degrees."""
    from uavtrack.geometry import rotation_matrix_z

    R_bw = rotation_matrix_z(np.deg2rad(40.0))
    return camera_extrinsics([2.0, -1.0, 8.0], R_bw, CameraMount(pitch_deg=30.0))


# --------------------------------------------------- the navigation branch


def test_telemetry_sample_loads(provider):
    assert len(provider) > 0
    first, last = provider.get_frame_range()
    assert first == 0
    assert last == len(provider) - 1


def test_camera_height_equals_the_recorded_altitude_with_no_mount_offset(
    plain_provider,
):
    """With the offset removed, camera_center[2] *is* altitude_agl, exactly."""
    for frame_idx in (0, 100, 500):
        telemetry = plain_provider.get_telemetry(frame_idx)
        if telemetry is None or telemetry.get("altitude_agl") is None:
            continue
        extr = plain_provider.get_extrinsics(frame_idx)
        assert np.isclose(
            extr.camera_center[2], telemetry["altitude_agl"], atol=1e-9
        ), "the vertical coordinate must be index [2], not [1]"


def test_mount_offset_shifts_the_camera_by_at_most_its_length(provider):
    """With the real 0.21 m pod, the height differs by no more than 0.21 m."""
    mount = CameraMount()
    drop = float(np.linalg.norm(mount.offset_body))
    for frame_idx in (0, 100, 500):
        telemetry = provider.get_telemetry(frame_idx)
        if telemetry is None or telemetry.get("altitude_agl") is None:
            continue
        extr = provider.get_extrinsics(frame_idx)
        assert abs(extr.camera_center[2] - telemetry["altitude_agl"]) <= drop + 1e-9


def test_extrinsics_are_cached(provider):
    assert provider.get_extrinsics(0) is provider.get_extrinsics(0)


def test_missing_frame_raises(provider):
    with pytest.raises(KeyError):
        provider.get_extrinsics(10**9)


def test_rotation_matrices_are_orthonormal_across_the_flight(provider):
    for frame_idx in range(0, len(provider), max(1, len(provider) // 25)):
        R = provider.get_extrinsics(frame_idx).R_wc
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)


def test_time_interpolation_matches_the_endpoints(provider):
    timestamps = [entry["timestamp"] for entry in provider.telemetry_data]
    for frame_idx in (0, 7, len(provider) - 1):
        interpolated = provider.get_extrinsics_at_time(timestamps[frame_idx])
        direct = provider.get_extrinsics(frame_idx)
        assert np.allclose(
            interpolated.camera_center, direct.camera_center, atol=1e-6
        )
        assert np.allclose(interpolated.R_wc, direct.R_wc, atol=1e-6)


def test_time_interpolation_stays_between_its_neighbours(provider):
    timestamps = [entry["timestamp"] for entry in provider.telemetry_data]
    idx = len(provider) // 2
    t_mid = 0.5 * (timestamps[idx] + timestamps[idx + 1])
    mid = provider.get_extrinsics_at_time(t_mid)
    a = provider.get_extrinsics(idx).camera_center
    b = provider.get_extrinsics(idx + 1).camera_center
    assert np.all(mid.camera_center >= np.minimum(a, b) - 1e-6)
    assert np.all(mid.camera_center <= np.maximum(a, b) + 1e-6)


def test_statistics_are_finite(provider):
    stats = provider.get_statistics()
    assert stats["num_frames"] == len(provider)
    assert np.isfinite(stats["altitude_agl"]["mean"])
    assert np.isfinite(stats["speed"]["mean"])
    assert stats["speed"]["min"] >= 0.0


# ------------------------------------------------ the geometry, end to end


def test_projection_round_trip_on_a_recorded_pose(provider):
    """Project a floor point through a real recorded pose and lift it back."""
    z_ground = 0.0
    for frame_idx in (0, 250, 1000):
        if not provider.has_frame(frame_idx):
            continue
        extr = provider.get_extrinsics(frame_idx)
        centre = extr.camera_center
        # Choose a target on the floor a few metres along the optical axis's
        # horizontal projection, so it is certain to be in front of the camera.
        forward = extr.R_wc.T @ np.array([0.0, 0.0, 1.0])
        horizontal = np.array([forward[0], forward[1], 0.0])
        if np.linalg.norm(horizontal) < 1e-6:
            continue
        horizontal /= np.linalg.norm(horizontal)
        target = np.array([centre[0], centre[1], z_ground]) + 5.0 * horizontal

        projection = project_point(target, INTRINSICS, extr)
        if projection is None:
            continue
        u, v, _ = projection
        recovered = ray_ground_intersection(u, v, INTRINSICS, extr, z_ground)
        assert recovered is not None
        assert np.allclose(recovered, target, atol=1e-6)


# ------------------------------------------------------------- Jacobians


def numeric_state_jacobian(
    tracker: EKFTracker, extr: Extrinsics, eps: float = 1e-6
) -> np.ndarray:
    """Finite-difference dH/dx of the predicted pixel, 2x4."""
    base = tracker.state.copy()
    jacobian = np.zeros((2, 4))
    for i in range(4):
        for sign in (+1, -1):
            tracker.state = base.copy()
            tracker.state[i] += sign * eps
            core = tracker._measurement_core(extr)
            assert core is not None
            jacobian[:, i] += sign * core[0] / (2 * eps)
    tracker.state = base
    return jacobian


def perturbed_extrinsics(extr: Extrinsics, xi: np.ndarray) -> Extrinsics:
    """Left-perturb the pose: ``T' = [exp([dtheta]x) | dt] T``.

    Deliberately *not* the first-order formula the analytic Jacobian is derived
    from, so the comparison is a real check rather than a tautology.
    """
    dtheta, dt = xi[:3], xi[3:]
    angle = float(np.linalg.norm(dtheta))
    if angle < 1e-14:
        R_delta = np.eye(3)
    else:
        axis = dtheta / angle
        K = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        R_delta = (
            np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
        )  # Rodrigues
    R_new = R_delta @ extr.R_wc
    t_new = R_delta @ extr.t_wc + dt
    return Extrinsics(R_wc=R_new, t_wc=t_new)


def test_measurement_jacobian_matches_finite_differences():
    extr = sample_extrinsics()
    tracker = EKFTracker(INTRINSICS, EKFConfig(z_ground=0.0))
    tracker.state = np.array([9.0, 4.0, 0.5, -0.3])
    tracker.initialized = True

    core = tracker._measurement_core(extr)
    assert core is not None
    _, pc = core
    analytic = tracker._measurement_jacobian(extr, pc)
    numeric = numeric_state_jacobian(tracker, extr)

    assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-5)
    assert np.allclose(analytic[:, 2:], 0.0), "velocities must not enter the pixel"


def test_extrinsic_jacobian_matches_finite_differences():
    extr = sample_extrinsics()
    target = np.array([9.0, 4.0, 0.0])
    pc = extr.R_wc @ target + extr.t_wc
    analytic = compute_extrinsics_jacobian(INTRINSICS, pc)

    eps = 1e-7
    numeric = np.zeros((2, 6))
    for i in range(6):
        column = np.zeros(2)
        for sign in (+1, -1):
            xi = np.zeros(6)
            xi[i] = sign * eps
            projection = project_point(target, INTRINSICS, perturbed_extrinsics(extr, xi))
            assert projection is not None
            column = column + sign * np.array(projection[:2]) / (2 * eps)
        numeric[:, i] = column

    scale = max(1.0, float(np.abs(analytic).max()))
    assert np.allclose(analytic, numeric, rtol=1e-4, atol=1e-4 * scale)


def test_attitude_dominates_the_pose_error_channel_at_range():
    """Section 6.2.4: attitude, not position, dominates at range.

    The translational block of ``J_ext`` is ``J_pi``, which falls off as 1/Z.
    The rotational block is ``-J_pi [p]_x``, and the cross-product matrix grows
    with the target distance, which cancels that decay. Their *ratio* therefore
    grows roughly linearly with range: the same attitude error costs more pixels
    the farther the target is, while the same position error costs fewer.

    (The rotational norm on its own is not monotone -- on the optical axis it is
    constant, being set by the focal lengths -- so the ratio is what the claim
    actually says.)
    """
    extr = sample_extrinsics()
    forward = extr.R_wc.T @ np.array([0.0, 0.0, 1.0])
    horizontal = np.array([forward[0], forward[1], 0.0])
    horizontal /= np.linalg.norm(horizontal)
    origin = np.array([extr.camera_center[0], extr.camera_center[1], 0.0])

    ratios, trans_norms = [], []
    for distance in (5.0, 10.0, 20.0, 40.0, 80.0):
        target = origin + distance * horizontal
        pc = extr.R_wc @ target + extr.t_wc
        J = compute_extrinsics_jacobian(INTRINSICS, pc)
        rotational = np.linalg.norm(J[:, :3])
        translational = np.linalg.norm(J[:, 3:])
        ratios.append(rotational / translational)
        trans_norms.append(translational)

    assert all(np.diff(trans_norms) < 0), "the translation block must decay with range"
    assert all(np.diff(ratios) > 0), "attitude must dominate more and more with range"
    assert ratios[-1] > 5.0 * ratios[0]


# ------------------------------------------------------------ the filter


def test_pose_term_inflates_the_innovation_covariance():
    """The middle term of Eq. (6.10) can only make S larger, never smaller."""
    extr = sample_extrinsics()
    target = np.array([9.0, 4.0, 0.0])

    def innovation_covariance(sigma_pose):
        config = EKFConfig(
            z_ground=0.0,
            extrinsics_cov=(
                None if sigma_pose is None else isotropic_pose_covariance(sigma_pose)
            ),
        )
        tracker = EKFTracker(INTRINSICS, config)
        tracker.state = np.array([target[0], target[1], 0.0, 0.0])
        tracker.initialized = True
        core = tracker._measurement_core(extr)
        assert core is not None
        _, pc = core
        H = tracker._measurement_jacobian(extr, pc)
        return tracker.innovation_covariance(extr, pc, H)

    S_off = innovation_covariance(None)
    S_small = innovation_covariance(1e-3)
    S_large = innovation_covariance(1e-1)

    assert np.trace(S_small) > np.trace(S_off)
    assert np.trace(S_large) > np.trace(S_small)
    for S in (S_off, S_small, S_large):
        assert np.all(np.linalg.eigvalsh(S) > 0), "S must stay positive definite"


def test_filter_converges_on_a_static_target_seen_through_a_recorded_pose(provider):
    """Feed noiseless pixels of a fixed floor point; the estimate must converge."""
    z_ground = 0.0
    extr = provider.get_extrinsics(0)
    centre = extr.camera_center
    forward = extr.R_wc.T @ np.array([0.0, 0.0, 1.0])
    horizontal = np.array([forward[0], forward[1], 0.0])
    horizontal /= np.linalg.norm(horizontal)
    target = np.array([centre[0], centre[1], z_ground]) + 6.0 * horizontal

    tracker = EKFTracker(
        INTRINSICS,
        EKFConfig(
            sigma_acc=0.1,
            sigma_meas_u=2.0,
            sigma_meas_v=2.0,
            z_ground=z_ground,
            extrinsics_cov=isotropic_pose_covariance(1e-3),
        ),
    )

    projection = project_point(target, INTRINSICS, extr)
    assert projection is not None
    assert tracker.reset(projection[:2], extr)

    initial_error = np.linalg.norm(tracker.position - target[:2])
    for _ in range(50):
        tracker.predict(0.05)
        assert tracker.update(projection[:2], extr)

    final_error = np.linalg.norm(tracker.position - target[:2])
    assert final_error <= initial_error + 1e-9
    assert final_error < 0.05
    assert np.all(np.linalg.eigvalsh(tracker.covariance) > 0)
