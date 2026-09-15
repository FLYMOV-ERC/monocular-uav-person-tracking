"""Coordinate frames and the camera mount convention.

This is the single place where the frame conventions of the repository are
defined.  Everything else (the EKF, the pipeline, the scripts, the simulators,
the notebook) is expected to go through this module rather than re-deriving a
rotation chain locally.  ``docs/conventions.md`` states the same conventions in
prose; the two must be kept in step.

Frames
------
World ``W``  -- ENU: ``x`` East, ``y`` North, ``z`` Up.  ``z`` is the vertical
               axis, so ``camera_center[2]`` is a height.
Body ``B``   -- FLU: ``x`` forward, ``y`` left, ``z`` up.  This is the frame the
               navigation quaternion rotates into the world frame.
Optical ``O``-- OpenCV: ``x`` right, ``y`` down, ``z`` forward along the optical
               axis.  Pixels come from ``u = fx X/Z + cx``.

Camera mount (TU Berlin UBADRON, Chapter 6, "Experimental Platform")
-------------------------------------------------------------------
The camera sits in an underslung pod **0.21 m below the body origin** and is
pitched **10 degrees down** from the horizontal.  In the FLU body frame this is
``offset_body = (0, 0, -0.21)`` metres and a positive ``pitch_deg`` of 10.

The rotation chain, body to optical, is

``R_body_to_optical = R_x(pitch) @ R_BODY_TO_OPTICAL_LEVEL``

where ``R_BODY_TO_OPTICAL_LEVEL`` maps a level FLU body frame onto the optical
axes and ``R_x(pitch)`` is applied *in the optical frame*, tilting the optical
``z`` axis downward.  With ``pitch = 10 deg`` the optical axis expressed in body
coordinates is ``(cos 10, 0, -sin 10)``: forward and down, as required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from .geometry import (
    Extrinsics,
    rotation_matrix_x,
    rotation_matrix_y,
    rotation_matrix_z,
)

__all__ = [
    "R_BODY_TO_OPTICAL_LEVEL",
    "DEFAULT_CAMERA_PITCH_DEG",
    "DEFAULT_CAMERA_DROP_M",
    "CameraMount",
    "quaternion_to_rotation_matrix",
    "rotation_matrix_to_euler",
    "rotation_matrix_x",
    "rotation_matrix_y",
    "rotation_matrix_z",
    "slerp",
    "world_to_optical",
    "camera_extrinsics",
    "camera_extrinsics_from_telemetry",
    "static_camera_extrinsics",
]


#: Rotation from a *level* FLU body frame to the optical frame.
#: body x (forward) -> optical z, body y (left) -> optical -x,
#: body z (up)      -> optical -y.
R_BODY_TO_OPTICAL_LEVEL = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ]
)

#: Downward tilt of the camera pod, degrees (Chapter 6, Experimental Platform).
DEFAULT_CAMERA_PITCH_DEG = 10.0

#: How far the optical centre sits *below* the body origin, metres.
DEFAULT_CAMERA_DROP_M = 0.21


@dataclass
class CameraMount:
    """Fixed rigid transform from the body frame to the optical frame.

    Attributes
    ----------
    pitch_deg:
        Downward tilt of the optical axis, in degrees.  Positive looks down.
    offset_body:
        Position of the optical centre in the FLU body frame, metres.  The
        default places the camera ``DEFAULT_CAMERA_DROP_M`` below the body
        origin, i.e. ``(0, 0, -0.21)``.
    """

    pitch_deg: float = DEFAULT_CAMERA_PITCH_DEG
    offset_body: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, -DEFAULT_CAMERA_DROP_M])
    )

    def __post_init__(self) -> None:
        self.pitch_deg = float(self.pitch_deg)
        self.offset_body = np.asarray(self.offset_body, dtype=float).reshape(3)

    def rotation_body_to_optical(self) -> np.ndarray:
        """3x3 rotation taking a vector from body (FLU) to optical coordinates."""
        return rotation_matrix_x(np.deg2rad(self.pitch_deg)) @ R_BODY_TO_OPTICAL_LEVEL

    def optical_axis_in_body(self) -> np.ndarray:
        """Unit optical axis (``+z`` of the optical frame) in body coordinates."""
        return self.rotation_body_to_optical().T @ np.array([0.0, 0.0, 1.0])

    def transform_body_to_optical(self) -> np.ndarray:
        """4x4 homogeneous body-to-optical transform."""
        R = self.rotation_body_to_optical()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = -R @ self.offset_body
        return T


def quaternion_to_rotation_matrix(
    qx: float, qy: float, qz: float, qw: float
) -> np.ndarray:
    """Convert a quaternion (x, y, z, w order) to a body-to-world rotation.

    Returns the identity for a degenerate (zero-norm) quaternion.
    """
    norm = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-10:
        return np.eye(3)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [
                1 - 2 * (qy**2 + qz**2),
                2 * (qx * qy - qw * qz),
                2 * (qx * qz + qw * qy),
            ],
            [
                2 * (qx * qy + qw * qz),
                1 - 2 * (qx**2 + qz**2),
                2 * (qy * qz - qw * qx),
            ],
            [
                2 * (qx * qz - qw * qy),
                2 * (qy * qz + qw * qx),
                1 - 2 * (qx**2 + qy**2),
            ],
        ]
    )


def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """Decompose a rotation matrix into (roll, pitch, yaw) radians, ZYX order.

    Falls back to ``roll = 0`` at the gimbal-lock singularity.
    """
    R = np.asarray(R, dtype=float).reshape(3, 3)
    sin_pitch = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = float(np.arcsin(sin_pitch))
    if abs(np.cos(pitch)) > 1e-6:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        roll = 0.0
        yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
    return roll, pitch, yaw


def slerp(q0: Sequence[float], q1: Sequence[float], t: float) -> np.ndarray:
    """Spherical linear interpolation between two unit quaternions.

    Component order is irrelevant as long as it is consistent between the two
    inputs; the result uses the same order.  ``t`` in ``[0, 1]``.  The shorter
    arc is always taken, and a linear blend is substituted when the quaternions
    are nearly parallel.
    """
    a = np.asarray(q0, dtype=float)
    b = np.asarray(q1, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return out / np.linalg.norm(out)
    theta_0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    theta = theta_0 * float(t)
    perp = b - a * dot
    perp = perp / np.linalg.norm(perp)
    out = a * np.cos(theta) + perp * np.sin(theta)
    return out / np.linalg.norm(out)


def world_to_optical(
    R_body_to_world: np.ndarray,
    mount: Optional[CameraMount] = None,
) -> np.ndarray:
    """Rotation from the world (ENU) frame to the optical frame."""
    mount = mount or CameraMount()
    R_body_to_world = np.asarray(R_body_to_world, dtype=float).reshape(3, 3)
    return mount.rotation_body_to_optical() @ R_body_to_world.T


def camera_extrinsics(
    body_position_world: Sequence[float],
    R_body_to_world: np.ndarray,
    mount: Optional[CameraMount] = None,
) -> Extrinsics:
    """Build the world-to-optical extrinsics from a platform pose.

    Parameters
    ----------
    body_position_world:
        Position of the *body origin* in the world (ENU) frame, metres.
    R_body_to_world:
        3x3 rotation taking body (FLU) vectors into the world frame.
    mount:
        Camera mount; defaults to the Chapter 6 platform (0.21 m below the body
        origin, pitched 10 degrees down).
    """
    mount = mount or CameraMount()
    R_bw = np.asarray(R_body_to_world, dtype=float).reshape(3, 3)
    body_position = np.asarray(body_position_world, dtype=float).reshape(3)
    camera_center = body_position + R_bw @ mount.offset_body
    R_wc = world_to_optical(R_bw, mount)
    return Extrinsics.from_center(R_wc, camera_center)


def camera_extrinsics_from_telemetry(
    position_enu: Mapping[str, float],
    quaternion: Mapping[str, float],
    altitude_agl: Optional[float] = None,
    mount: Optional[CameraMount] = None,
) -> Extrinsics:
    """Build extrinsics from one synchronised telemetry sample.

    Parameters
    ----------
    position_enu:
        ``{'x': East, 'y': North, 'z': Up}`` position of the body origin, in the
        navigation solution's own ENU frame.
    quaternion:
        ``{'x', 'y', 'z', 'w'}``, the body-to-world (ENU) attitude.
    altitude_agl:
        Height of the body origin above the ground, metres.  When supplied it
        *replaces* ``position_enu['z']`` as the vertical coordinate, which puts
        the ground plane at ``z = 0``.  When ``None`` the navigation frame's own
        ``z`` is kept and the ground plane sits at the site constant
        ``z = ground_z`` instead (``-0.56`` m for the TU Berlin sports-hall
        recordings; see ``docs/conventions.md``).
    mount:
        Camera mount; defaults to the Chapter 6 platform.

    Returns
    -------
    Extrinsics
        with ``camera_center`` in ENU, vertical coordinate at index ``[2]``.
    """
    mount = mount or CameraMount()
    z = float(position_enu["z"]) if altitude_agl is None else float(altitude_agl)
    body_position = np.array(
        [float(position_enu["x"]), float(position_enu["y"]), z], dtype=float
    )
    R_bw = quaternion_to_rotation_matrix(
        float(quaternion["x"]),
        float(quaternion["y"]),
        float(quaternion["z"]),
        float(quaternion["w"]),
    )
    return camera_extrinsics(body_position, R_bw, mount)


def static_camera_extrinsics(
    body_position_world: Sequence[float],
    mount: Optional[CameraMount] = None,
    yaw_deg: float = 0.0,
) -> Extrinsics:
    """Extrinsics for a level, non-moving platform looking along ``+yaw``.

    Used by the fixed-camera 11.4 m / 22.2 m experiments, where the only
    attitude information recorded is the mount's own downward tilt.  ``yaw_deg``
    rotates the body frame about the world vertical (0 means body ``x`` points
    East).
    """
    mount = mount or CameraMount()
    R_bw = rotation_matrix_z(np.deg2rad(yaw_deg))
    return camera_extrinsics(body_position_world, R_bw, mount)
