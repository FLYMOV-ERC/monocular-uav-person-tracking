"""Pinhole projection and ray/ground-plane geometry.

This module is deliberately convention-free: every function takes the
world-to-optical rotation and translation as explicit arguments.  The frame
conventions themselves (ENU world, FLU body, the camera mount) live in
:mod:`uavtrack.frames` and are documented once in ``docs/conventions.md``.

Notation follows the dissertation (Chapter 6):

* ``R_wc`` -- rotation from the world frame to the optical frame,
  written :math:`\\bm{R}^{wo}_k` in the text.
* ``t_wc`` -- the matching translation, :math:`\\bm{t}^{wo}_k`, so that a world
  point maps to the optical frame as ``p_o = R_wc @ X_w + t_wc``.
* ``camera_center`` -- the optical centre expressed in the world frame,
  :math:`\\bm{C}^{\\mathcal{W}} = -\\bm{R}^{wo\\top}\\bm{t}^{wo}`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class CameraIntrinsics:
    """Pinhole intrinsics of the rectified (undistorted) image."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_kwargs(cls, **kwargs: float) -> "CameraIntrinsics":
        return cls(
            fx=float(kwargs["fx"]),
            fy=float(kwargs["fy"]),
            cx=float(kwargs["cx"]),
            cy=float(kwargs["cy"]),
        )

    def matrix(self) -> np.ndarray:
        """Return the 3x3 intrinsic matrix K."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )


@dataclass
class Extrinsics:
    """World-to-optical transform plus the optical centre in world coordinates.

    ``R_wc`` is 3x3, ``t_wc`` and ``camera_center`` are stored as flat
    ``(3,)`` arrays.  Passing column vectors is accepted and normalised.
    """

    R_wc: np.ndarray
    t_wc: np.ndarray
    camera_center: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.R_wc = np.asarray(self.R_wc, dtype=float).reshape(3, 3)
        self.t_wc = np.asarray(self.t_wc, dtype=float).reshape(3)
        if self.camera_center is None:
            self.camera_center = -self.R_wc.T @ self.t_wc
        else:
            self.camera_center = np.asarray(self.camera_center, dtype=float).reshape(3)

    @classmethod
    def from_center(cls, R_wc: np.ndarray, camera_center: np.ndarray) -> "Extrinsics":
        """Build from a rotation and the optical centre (``t = -R C``)."""
        R_wc = np.asarray(R_wc, dtype=float).reshape(3, 3)
        center = np.asarray(camera_center, dtype=float).reshape(3)
        return cls(R_wc=R_wc, t_wc=-R_wc @ center, camera_center=center)

    def matrix(self) -> np.ndarray:
        """Return the 4x4 homogeneous world-to-optical transform."""
        T = np.eye(4)
        T[:3, :3] = self.R_wc
        T[:3, 3] = self.t_wc
        return T


def rotation_matrix_x(angle_rad: float) -> np.ndarray:
    """Right-handed rotation about the x axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_matrix_y(angle_rad: float) -> np.ndarray:
    """Right-handed rotation about the y axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_matrix_z(angle_rad: float) -> np.ndarray:
    """Right-handed rotation about the z axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build_world_to_camera(
    camera_center: np.ndarray,
    R_world_to_optical: np.ndarray,
) -> Extrinsics:
    """Assemble an :class:`Extrinsics` from an optical centre and a rotation.

    The rotation must be supplied explicitly; this function applies no mount
    convention of its own.  Use :func:`uavtrack.frames.world_to_optical` (or
    :func:`uavtrack.frames.static_camera_extrinsics`) to obtain
    ``R_world_to_optical`` for the platform of Chapter 6.
    """
    return Extrinsics.from_center(R_world_to_optical, camera_center)


def project_point(
    point_world: np.ndarray,
    intr: CameraIntrinsics,
    extr: Extrinsics,
    min_depth: float = 1e-6,
) -> Optional[Tuple[float, float, np.ndarray]]:
    """Project a 3D world point to a pixel.

    Returns ``(u, v, p_optical)`` or ``None`` when the point falls behind the
    camera (non-positive depth).
    """
    P_w = np.asarray(point_world, dtype=float).reshape(3)
    P_c = extr.R_wc @ P_w + extr.t_wc
    Z_c = float(P_c[2])
    if Z_c <= min_depth:
        return None
    u = intr.fx * (P_c[0] / Z_c) + intr.cx
    v = intr.fy * (P_c[1] / Z_c) + intr.cy
    return (float(u), float(v), P_c)


def pixel_ray_direction(u: float, v: float, intr: CameraIntrinsics) -> np.ndarray:
    """Unit viewing-ray direction of a pixel, expressed in the optical frame."""
    d = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0], dtype=float)
    return d / np.linalg.norm(d)


def ray_ground_intersection(
    u: float,
    v: float,
    intr: CameraIntrinsics,
    extr: Extrinsics,
    z_ground: float,
    min_den: float = 1e-6,
) -> Optional[np.ndarray]:
    """Intersect the viewing ray of pixel ``(u, v)`` with the plane ``Z = z_ground``.

    This is Equation (6.4) of the dissertation:

    ``d_o = K^-1 [u v 1]``, ``r_w = R_wc^T d_o``, ``C_w = -R_wc^T t_wc``,
    ``lambda = (z_ground - C_w.z) / r_w.z``, ``X_w = C_w + lambda r_w``.

    Returns ``None`` if the ray is parallel to the plane or the intersection
    lies behind the camera (``lambda <= 0``).
    """
    d_c = pixel_ray_direction(u, v, intr)
    d_w = extr.R_wc.T @ d_c
    denom = float(d_w[2])
    if abs(denom) < min_den:
        return None
    lam = (z_ground - float(extr.camera_center[2])) / denom
    if lam <= 0.0:
        return None
    P_w = extr.camera_center + lam * d_w
    P_w = np.asarray(P_w, dtype=float).reshape(3)
    P_w[2] = z_ground
    return P_w


def undistort_pixels(
    points_uv: np.ndarray,
    intr: CameraIntrinsics,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """Invert the plumb-bob distortion model for an Nx2 array of pixels.

    Wraps ``cv2.undistortPoints`` with ``P=K``, so the result is expressed in
    the same pixel units as the input (the rectified image).  OpenCV is
    imported lazily so that the pure-geometry parts of this module stay
    importable without it.
    """
    import cv2  # local import: keeps cv2 optional for the geometry helpers

    pts = np.asarray(points_uv, dtype=np.float32).reshape(-1, 1, 2)
    if pts.size == 0:
        return np.zeros((0, 2), dtype=float)
    K = intr.matrix()
    out = cv2.undistortPoints(pts, K, np.asarray(dist_coeffs, dtype=float), P=K)
    return out.reshape(-1, 2).astype(float)
