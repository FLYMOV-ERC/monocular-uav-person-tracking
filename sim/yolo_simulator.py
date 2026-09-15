"""Synthetic person detector.

Stands in for the CNN of Section 6.2.1 when no imagery and no weights are
available.  Each target is modelled as a vertical cylinder; 16 points are taken
around its bottom rim and 16 around its top rim, projected through the real
intrinsics *and the real distortion coefficients* with ``cv2.projectPoints``,
and the axis-aligned hull of the projections becomes the bounding box.

Because the projection uses the same ``K`` and ``dist_coeffs`` as the live
pipeline, the detector -> undistort -> ray -> EKF chain can be validated end to
end against a target whose true position is known exactly.

``noise_std`` is the per-corner Gaussian pixel noise added to the box.  It is
the sigma that the EKF's ``R_cam`` (``EKFConfig.sigma_meas_u/v``) should be set
to match: if the two disagree, the NIS of the filter will be biased away from
its expected value of 2 for reasons that have nothing to do with pose
uncertainty.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import cv2
import numpy as np


class YOLOSimulator:
    """Project cylindrical targets into bounding boxes with pixel noise."""

    def __init__(
        self,
        object_radius: float,
        object_height: float,
        image_width: float,
        image_height: float,
        K: np.ndarray,
        dist_coeffs: np.ndarray,
        noise_std: float,
        num_points: int = 16,
        rng: np.random.Generator | None = None,
    ):
        self.object_radius = float(object_radius)
        self.object_height = float(object_height)
        self.image_width = float(image_width)
        self.image_height = float(image_height)
        self.K = np.asarray(K, dtype=float)
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=float)
        self.noise_std = float(noise_std)
        self.num_points = int(num_points)
        self.rng = rng if rng is not None else np.random.default_rng()

    def _cylinder_points(self, centre: Sequence[float]) -> np.ndarray:
        """Rim points of the cylinder around ``centre`` (its mid-height point)."""
        angles = np.linspace(0.0, 2.0 * np.pi, num=self.num_points, endpoint=False)
        x = centre[0] + self.object_radius * np.cos(angles)
        y = centre[1] + self.object_radius * np.sin(angles)
        z_bottom = np.full_like(x, centre[2] - self.object_height / 2.0)
        z_top = np.full_like(x, centre[2] + self.object_height / 2.0)
        bottom = np.stack([x, y, z_bottom], axis=1)
        top = np.stack([x, y, z_top], axis=1)
        return np.vstack([bottom, top])

    def detect(
        self,
        objects: Sequence[Sequence[float]],
        R_opt: np.ndarray,
        t_opt: np.ndarray,
    ) -> List[Dict]:
        """Project every target and return one detection dict per target.

        Parameters
        ----------
        objects:
            Sequence of ``[x, y, z]`` mid-height points in world coordinates.
        R_opt, t_opt:
            World-to-optical rotation and translation.

        Returns
        -------
        list of dict
            ``bbox`` (x1, y1, x2, y2), ``center``, ``bottom_center``,
            ``confidence``, ``valid``.
        """
        rvec, _ = cv2.Rodrigues(np.asarray(R_opt, dtype=float))
        tvec = np.asarray(t_opt, dtype=float).reshape(3, 1)

        detections: List[Dict] = []
        for obj in objects:
            points_3d = self._cylinder_points(np.asarray(obj, dtype=float).reshape(3))
            projected, _ = cv2.projectPoints(
                points_3d.astype(np.float32).reshape(-1, 1, 3),
                rvec,
                tvec,
                self.K,
                self.dist_coeffs,
            )
            projected = projected.reshape(-1, 2)

            x1, y1 = projected.min(axis=0)
            x2, y2 = projected.max(axis=0)
            if self.noise_std > 0.0:
                x1, y1, x2, y2 = (
                    np.array([x1, y1, x2, y2])
                    + self.rng.normal(0.0, self.noise_std, size=4)
                )
            x1 = float(np.clip(x1, 0.0, self.image_width))
            y1 = float(np.clip(y1, 0.0, self.image_height))
            x2 = float(np.clip(x2, 0.0, self.image_width))
            y2 = float(np.clip(y2, 0.0, self.image_height))

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "center": np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0]),
                    "bottom_center": np.array([(x1 + x2) / 2.0, y2]),
                    "confidence": 1.0,
                    "valid": True,
                }
            )
        return detections
