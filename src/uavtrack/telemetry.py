"""Per-frame camera pose from the synchronised telemetry file.

``telemetry_sync.json`` is produced by ``tools/rosbag/extract_telemetry.py``.
It is a JSON array, one entry per video frame:

.. code-block:: json

    [{"frame_id": 0,
      "timestamp": 1762520379.5999825,
      "telemetry": {"altitude_agl": 0.188,
                    "position_enu": {"x": ..., "y": ..., "z": ...},
                    "velocity_enu": {"x": ..., "y": ..., "z": ...},
                    "quaternion":   {"x": ..., "y": ..., "z": ..., "w": ...}}}]

This module turns that into an :class:`~uavtrack.geometry.Extrinsics` per frame,
applying the camera mount of :mod:`uavtrack.frames`.  It is the navigation
branch of Figure 6.1: without it the moving-platform half of Chapter 6 cannot be
reproduced.

Two access paths are offered.  :meth:`TelemetryPoseProvider.get_extrinsics`
looks the pose up by frame index (the file is already frame-aligned).
:meth:`TelemetryPoseProvider.get_extrinsics_at_time` interpolates between
samples -- position linearly, attitude by SLERP -- which is the temporal
synchronisation of Section 6.2.5 and is what you want when the frame timestamps
have been shifted by a camera latency.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .frames import (
    CameraMount,
    camera_extrinsics,
    camera_extrinsics_from_telemetry,
    quaternion_to_rotation_matrix,
    slerp,
)
from .geometry import Extrinsics

logger = logging.getLogger(__name__)


class TelemetryPoseProvider:
    """Load ``telemetry_sync.json`` and serve camera extrinsics per frame.

    Example
    -------
    >>> provider = TelemetryPoseProvider("telemetry_sync.json")  # doctest: +SKIP
    >>> extr = provider.get_extrinsics(0)                        # doctest: +SKIP
    >>> extr.camera_center[2]   # vertical coordinate, ENU       # doctest: +SKIP
    """

    def __init__(
        self,
        telemetry_path,
        mount: Optional[CameraMount] = None,
        use_altitude_agl: bool = True,
        cache_enabled: bool = True,
    ):
        """
        Parameters
        ----------
        telemetry_path:
            Path to ``telemetry_sync.json``.
        mount:
            Camera mount; defaults to the Chapter 6 platform (0.21 m below the
            body origin, pitched 10 degrees down).
        use_altitude_agl:
            When ``True`` (default) the ``altitude_agl`` field is used as the
            vertical coordinate of the body origin, which puts the ground plane
            at ``z = 0``.  When ``False`` the navigation frame's own
            ``position_enu['z']`` is kept and the ground plane sits at the site
            constant instead (``-0.56`` m for these recordings).
        cache_enabled:
            Cache the computed extrinsics per frame.
        """
        self.telemetry_path = Path(telemetry_path)
        self.mount = mount or CameraMount()
        self.use_altitude_agl = bool(use_altitude_agl)
        self.cache_enabled = bool(cache_enabled)

        self.telemetry_data = self._load_telemetry()
        self.telemetry_by_frame: Dict[int, dict] = {
            int(entry["frame_id"]): entry["telemetry"] for entry in self.telemetry_data
        }
        self._timestamps = np.array(
            [float(entry.get("timestamp", np.nan)) for entry in self.telemetry_data],
            dtype=float,
        )
        self._extrinsics_cache: Dict[int, Extrinsics] = {}

        logger.info(
            "Loaded %d telemetry frames from %s (frames %d-%d)",
            len(self.telemetry_by_frame),
            self.telemetry_path.name,
            min(self.telemetry_by_frame),
            max(self.telemetry_by_frame),
        )

    # ------------------------------------------------------------------ load

    def _load_telemetry(self) -> List[dict]:
        if not self.telemetry_path.exists():
            raise FileNotFoundError(f"Telemetry file not found: {self.telemetry_path}")
        with self.telemetry_path.open("r") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list, got {type(data).__name__}")
        if not data:
            raise ValueError("Telemetry file is empty")
        for required in ("frame_id", "telemetry"):
            if required not in data[0]:
                raise ValueError(f"Telemetry entries must contain '{required}'")
        return data

    # ------------------------------------------------------------- accessors

    def __len__(self) -> int:
        return len(self.telemetry_by_frame)

    def get_telemetry(self, frame_idx: int) -> Optional[dict]:
        """Raw telemetry record for a frame, or ``None``."""
        return self.telemetry_by_frame.get(int(frame_idx))

    def has_frame(self, frame_idx: int) -> bool:
        return int(frame_idx) in self.telemetry_by_frame

    def get_frame_range(self) -> Tuple[int, int]:
        keys = self.telemetry_by_frame.keys()
        return min(keys), max(keys)

    def get_extrinsics(self, frame_idx: int) -> Extrinsics:
        """Camera extrinsics for a frame.

        Raises
        ------
        KeyError
            If no telemetry is available for ``frame_idx``.
        """
        frame_idx = int(frame_idx)
        if self.cache_enabled and frame_idx in self._extrinsics_cache:
            return self._extrinsics_cache[frame_idx]
        if frame_idx not in self.telemetry_by_frame:
            raise KeyError(f"No telemetry available for frame {frame_idx}")

        telemetry = self.telemetry_by_frame[frame_idx]
        extrinsics = camera_extrinsics_from_telemetry(
            position_enu=telemetry["position_enu"],
            quaternion=telemetry["quaternion"],
            altitude_agl=(
                telemetry.get("altitude_agl") if self.use_altitude_agl else None
            ),
            mount=self.mount,
        )
        if self.cache_enabled:
            self._extrinsics_cache[frame_idx] = extrinsics
        return extrinsics

    def get_extrinsics_at_time(self, timestamp_s: float) -> Extrinsics:
        """Camera extrinsics at an arbitrary instant (Section 6.2.5).

        Position is interpolated linearly, attitude by SLERP of the unit
        quaternions, which respects the geometry of SO(3).  Clamps to the first
        or last sample outside the recorded interval.
        """
        ts = self._timestamps
        if not np.all(np.isfinite(ts)):
            raise ValueError(
                "Telemetry file has no usable 'timestamp' field; "
                "time-based interpolation is unavailable."
            )
        t = float(timestamp_s)
        if t <= ts[0]:
            return self._extrinsics_from_entry(self.telemetry_data[0]["telemetry"])
        if t >= ts[-1]:
            return self._extrinsics_from_entry(self.telemetry_data[-1]["telemetry"])

        idx_after = int(np.searchsorted(ts, t))
        idx_before = idx_after - 1
        t0, t1 = ts[idx_before], ts[idx_after]
        alpha = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)

        a = self.telemetry_data[idx_before]["telemetry"]
        b = self.telemetry_data[idx_after]["telemetry"]
        pos = (1.0 - alpha) * self._position(a) + alpha * self._position(b)
        quat = slerp(self._quaternion(a), self._quaternion(b), alpha)
        R_bw = quaternion_to_rotation_matrix(*quat)
        return camera_extrinsics(pos, R_bw, self.mount)

    # -------------------------------------------------------------- helpers

    def _position(self, telemetry: dict) -> np.ndarray:
        p = telemetry["position_enu"]
        z = (
            float(telemetry["altitude_agl"])
            if self.use_altitude_agl and telemetry.get("altitude_agl") is not None
            else float(p["z"])
        )
        return np.array([float(p["x"]), float(p["y"]), z], dtype=float)

    @staticmethod
    def _quaternion(telemetry: dict) -> np.ndarray:
        q = telemetry["quaternion"]
        return np.array(
            [float(q["x"]), float(q["y"]), float(q["z"]), float(q["w"])], dtype=float
        )

    def _extrinsics_from_entry(self, telemetry: dict) -> Extrinsics:
        R_bw = quaternion_to_rotation_matrix(*self._quaternion(telemetry))
        return camera_extrinsics(self._position(telemetry), R_bw, self.mount)

    # ----------------------------------------------------------- statistics

    def get_statistics(self) -> dict:
        """Summary of the loaded flight: position range, altitude, speed."""
        positions = []
        altitudes = []
        speeds = []
        for telemetry in self.telemetry_by_frame.values():
            p = telemetry["position_enu"]
            positions.append([float(p["x"]), float(p["y"]), float(p["z"])])
            alt = telemetry.get("altitude_agl")
            if alt is not None:
                altitudes.append(float(alt))
            v = telemetry.get("velocity_enu")
            if v is not None:
                speeds.append(
                    float(np.linalg.norm([float(v["x"]), float(v["y"]), float(v["z"])]))
                )

        positions = np.asarray(positions, dtype=float)
        altitudes = np.asarray(altitudes, dtype=float) if altitudes else np.zeros(1)
        speeds = np.asarray(speeds, dtype=float) if speeds else np.zeros(1)

        return {
            "num_frames": len(self.telemetry_by_frame),
            "position_range": {
                "x_enu": (positions[:, 0].min(), positions[:, 0].max()),
                "y_enu": (positions[:, 1].min(), positions[:, 1].max()),
                "z_enu": (positions[:, 2].min(), positions[:, 2].max()),
            },
            "altitude_agl": {
                "min": float(altitudes.min()),
                "max": float(altitudes.max()),
                "mean": float(altitudes.mean()),
                "std": float(altitudes.std()),
            },
            "speed": {
                "min": float(speeds.min()),
                "max": float(speeds.max()),
                "mean": float(speeds.mean()),
                "std": float(speeds.std()),
            },
        }

    def clear_cache(self) -> None:
        self._extrinsics_cache.clear()
