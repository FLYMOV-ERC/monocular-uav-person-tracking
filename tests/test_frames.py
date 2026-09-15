"""Regression tests pinning the coordinate conventions.

These exist because the conventions were got wrong once.  During development the
camera pose was briefly expressed in a "Tracker World" frame with **Y** up, and
the ray/plane intersection kept indexing element ``[2]`` as the vertical.  Every
lifted position then landed on the wrong plane and the sanity check rejected
every detection.  The fix was to commit to ENU with **Z** up throughout
(``docs/coordinate-frames.md`` tells the story); these assertions are what stop
it coming back.
"""

from __future__ import annotations

import numpy as np
import pytest

from uavtrack.frames import (
    DEFAULT_CAMERA_DROP_M,
    DEFAULT_CAMERA_PITCH_DEG,
    R_BODY_TO_OPTICAL_LEVEL,
    CameraMount,
    camera_extrinsics,
    camera_extrinsics_from_telemetry,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_euler,
    slerp,
    static_camera_extrinsics,
    world_to_optical,
)
from uavtrack.geometry import (
    CameraIntrinsics,
    project_point,
    ray_ground_intersection,
    rotation_matrix_x,
    rotation_matrix_y,
    rotation_matrix_z,
)

IDENTITY_QUATERNION = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}


# ------------------------------------------------------------------ rotations


def test_identity_quaternion_gives_identity_rotation():
    assert np.allclose(quaternion_to_rotation_matrix(0, 0, 0, 1), np.eye(3))


def test_degenerate_quaternion_falls_back_to_identity():
    assert np.allclose(quaternion_to_rotation_matrix(0, 0, 0, 0), np.eye(3))


def test_quaternion_rotates_east_to_north():
    """A 90-degree yaw about Up must take East to North."""
    qz = np.sin(np.pi / 4)
    qw = np.cos(np.pi / 4)
    R = quaternion_to_rotation_matrix(0.0, 0.0, qz, qw)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_quaternion_is_normalised_before_use():
    R = quaternion_to_rotation_matrix(0.0, 0.0, 0.0, 7.0)
    assert np.allclose(R, np.eye(3))


@pytest.mark.parametrize(
    "roll,pitch,yaw",
    [(0.0, 0.0, 0.0), (0.3, -0.2, 1.1), (-0.9, 0.4, -2.0)],
)
def test_euler_decomposition_round_trips(roll, pitch, yaw):
    R = rotation_matrix_z(yaw) @ rotation_matrix_y(pitch) @ rotation_matrix_x(roll)
    assert np.allclose(rotation_matrix_to_euler(R), (roll, pitch, yaw), atol=1e-9)


# ---------------------------------------------------------------- the mount


def test_level_body_to_optical_maps_the_axes_as_documented():
    """body x -> optical z, body y -> optical -x, body z -> optical -y."""
    R = R_BODY_TO_OPTICAL_LEVEL
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0])
    assert np.allclose(R @ np.array([0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0])
    assert np.allclose(R @ np.array([0.0, 0.0, 1.0]), [0.0, -1.0, 0.0])
    assert np.isclose(np.linalg.det(R), 1.0)


def test_mount_pitches_the_optical_axis_downward():
    """Ten degrees down means (cos 10, 0, -sin 10) in the FLU body frame."""
    axis = CameraMount(pitch_deg=DEFAULT_CAMERA_PITCH_DEG).optical_axis_in_body()
    expected = np.array(
        [np.cos(np.deg2rad(10.0)), 0.0, -np.sin(np.deg2rad(10.0))]
    )
    assert np.allclose(axis, expected, atol=1e-12)
    assert axis[2] < 0.0, "the optical axis must point below the horizon"


def test_zero_pitch_leaves_the_optical_axis_level():
    axis = CameraMount(pitch_deg=0.0).optical_axis_in_body()
    assert np.allclose(axis, [1.0, 0.0, 0.0], atol=1e-12)


def test_camera_sits_below_the_body_origin():
    mount = CameraMount()
    assert np.allclose(mount.offset_body, [0.0, 0.0, -DEFAULT_CAMERA_DROP_M])
    extr = camera_extrinsics([0.0, 0.0, 10.0], np.eye(3), mount)
    assert np.isclose(extr.camera_center[2], 10.0 - DEFAULT_CAMERA_DROP_M)


def test_mount_offset_rotates_with_the_platform():
    """Rolled 90 degrees, the underslung pod swings out sideways, not down."""
    mount = CameraMount()
    R_bw = rotation_matrix_x(np.pi / 2)  # roll +90 deg: body z (up) -> world -y
    extr = camera_extrinsics([0.0, 0.0, 10.0], R_bw, mount)
    assert np.isclose(extr.camera_center[2], 10.0, atol=1e-12)
    assert np.isclose(extr.camera_center[1], DEFAULT_CAMERA_DROP_M, atol=1e-12)


# ------------------------------------------------------------- ENU indexing


def test_altitude_lands_on_index_two_not_index_one():
    """The bug this file exists for: the vertical coordinate is Z, index [2]."""
    altitude = 4.25
    extr = camera_extrinsics_from_telemetry(
        position_enu={"x": 1.0, "y": 2.0, "z": 0.5},
        quaternion=IDENTITY_QUATERNION,
        altitude_agl=altitude,
        mount=CameraMount(offset_body=np.zeros(3)),
    )
    assert np.isclose(extr.camera_center[0], 1.0), "index [0] must be East"
    assert np.isclose(extr.camera_center[1], 2.0), "index [1] must be North"
    assert np.isclose(extr.camera_center[2], altitude), "index [2] must be Up"
    assert not np.isclose(extr.camera_center[1], altitude)


def test_altitude_agl_can_be_disabled_in_favour_of_the_navigation_z():
    extr = camera_extrinsics_from_telemetry(
        position_enu={"x": 1.0, "y": 2.0, "z": 0.5},
        quaternion=IDENTITY_QUATERNION,
        altitude_agl=None,
        mount=CameraMount(offset_body=np.zeros(3)),
    )
    assert np.isclose(extr.camera_center[2], 0.5)


def test_extrinsics_translation_matches_the_camera_centre():
    extr = camera_extrinsics_from_telemetry(
        position_enu={"x": 3.0, "y": -1.0, "z": 2.0},
        quaternion={"x": 0.1, "y": -0.2, "z": 0.3, "w": 0.9},
        altitude_agl=2.0,
    )
    assert np.allclose(extr.t_wc, -extr.R_wc @ extr.camera_center, atol=1e-12)
    assert np.allclose(extr.R_wc @ extr.R_wc.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(extr.R_wc), 1.0)


def test_world_to_optical_is_the_transpose_chain():
    mount = CameraMount()
    R_bw = quaternion_to_rotation_matrix(0.1, -0.2, 0.3, 0.9)
    R_bw = R_bw / np.cbrt(np.linalg.det(R_bw))
    expected = mount.rotation_body_to_optical() @ R_bw.T
    assert np.allclose(world_to_optical(R_bw, mount), expected)


# ----------------------------------------------------- geometry consistency


def test_projection_and_ray_lift_are_inverse_on_the_ground_plane():
    """Project a known floor point, lift the pixel back, recover the point."""
    intr = CameraIntrinsics(fx=1592.257037, fy=1513.221924, cx=640.45135, cy=434.127426)
    extr = static_camera_extrinsics([0.0, 0.0, 6.0], CameraMount(pitch_deg=25.0))
    z_ground = 0.0
    target = np.array([12.0, -3.0, z_ground])

    projection = project_point(target, intr, extr)
    assert projection is not None, "the target must be in front of the camera"
    u, v, _ = projection

    recovered = ray_ground_intersection(u, v, intr, extr, z_ground)
    assert recovered is not None
    assert np.allclose(recovered, target, atol=1e-6)


def test_ray_lift_rejects_a_pixel_above_the_horizon():
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    extr = static_camera_extrinsics([0.0, 0.0, 5.0], CameraMount(pitch_deg=10.0))
    # Far above the principal point: the ray tilts up and never meets the floor.
    assert ray_ground_intersection(320.0, -5000.0, intr, extr, 0.0) is None


def test_static_camera_yaw_rotates_the_footprint():
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    mount = CameraMount(pitch_deg=30.0, offset_body=np.zeros(3))
    east = ray_ground_intersection(
        320.0, 240.0, intr, static_camera_extrinsics([0, 0, 5], mount, 0.0), 0.0
    )
    north = ray_ground_intersection(
        320.0, 240.0, intr, static_camera_extrinsics([0, 0, 5], mount, 90.0), 0.0
    )
    assert east is not None and north is not None
    assert east[0] > 1.0 and abs(east[1]) < 1e-9, "yaw 0 looks along +x (East)"
    assert north[1] > 1.0 and abs(north[0]) < 1e-9, "yaw 90 looks along +y (North)"


# --------------------------------------------------------------------- slerp


def test_slerp_endpoints_and_midpoint():
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    half = np.pi / 4
    q1 = np.array([0.0, 0.0, np.sin(half), np.cos(half)])  # 90 deg about z

    assert np.allclose(slerp(q0, q1, 0.0), q0, atol=1e-12)
    assert np.allclose(slerp(q0, q1, 1.0), q1, atol=1e-12)

    mid = slerp(q0, q1, 0.5)
    R = quaternion_to_rotation_matrix(*mid)
    _, _, yaw = rotation_matrix_to_euler(R)
    assert np.isclose(yaw, np.pi / 4, atol=1e-9), "halfway must be a 45 degree yaw"


def test_slerp_takes_the_shorter_arc():
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    q1 = -q0  # the same rotation, opposite hemisphere
    assert np.allclose(np.abs(slerp(q0, q1, 0.5)), np.abs(q0), atol=1e-12)


def test_slerp_output_is_a_unit_quaternion():
    q0 = np.array([0.1, 0.2, 0.3, 0.9])
    q1 = np.array([-0.4, 0.1, 0.5, 0.7])
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert np.isclose(np.linalg.norm(slerp(q0, q1, t)), 1.0, atol=1e-12)
