"""Fixed camera extrinsics for the stationary recordings.

The 11.4 m and 22.2 m recordings were made with the camera held still, and the
only pose information kept is a four-line ``position.txt`` written on site:

.. code-block:: text

    frame: x forward, y left, z down (body frame)
    cam: 10 degrees tilted downwards (from forward perspective)
    position: x = 0, y = 0, z = -1

    person: x = 11.4, y = 0, z= -1 to 0.7 (1.7m person size)

``position`` is the position of the **camera itself**, in a frame whose ``z``
points down, so ``z = -1`` means one metre above the floor.  ``person`` is the
surveyed ground truth the ray/plane lift is checked against.

Note on the recorded note: the first line says "x forward, y left, z down",
which is not a right-handed convention as written (a y-left frame has z up).
What the numbers unambiguously encode is a downward-positive ``z``, and that is
all this parser relies on.  The horizontal sign convention for ``y`` in those
files is **unknown** and is exposed as ``y_axis_is_left`` rather than guessed;
both surveyed targets in the shipped files have ``y >= 0``, so nothing in the
repository currently depends on it.

Providing the same ``get_extrinsics(frame_idx)`` interface as
:class:`~uavtrack.telemetry.TelemetryPoseProvider` is what lets one tracker
script cover both the fixed-camera and the flying experiments.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .frames import CameraMount, static_camera_extrinsics
from .geometry import Extrinsics

logger = logging.getLogger(__name__)


@dataclass
class SurveyedTarget:
    """A person position recorded in ``position.txt``, in the file's own frame."""

    label: str
    x: float
    y: float
    height_m: Optional[float] = None


class PositionTxtParser:
    """Parse the hand-written ``position.txt`` files."""

    def __init__(self, position_txt_path):
        self.path = Path(position_txt_path)
        if not self.path.exists():
            raise FileNotFoundError(f"position.txt not found: {self.path}")
        text = self.path.read_text()
        self.camera_pitch_deg = self._parse_pitch(text)
        self.camera_x, self.camera_y, camera_z_down = self._parse_position(text)
        #: Camera height above the floor, metres (``z`` in the file points down).
        self.camera_height_m = -camera_z_down
        self.targets = self._parse_targets(text)

    @staticmethod
    def _parse_pitch(text: str) -> float:
        match = re.search(
            r"cam:\s*([-+]?\d+(?:\.\d+)?)\s*degrees?\s*tilted\s*downwards?",
            text,
            re.IGNORECASE,
        )
        return float(match.group(1)) if match else 0.0

    @staticmethod
    def _parse_position(text: str) -> Tuple[float, float, float]:
        match = re.search(
            r"position:\s*x\s*=\s*([-+]?\d+(?:\.\d+)?)\s*,\s*"
            r"y\s*=\s*([-+]?\d+(?:\.\d+)?)\s*,\s*"
            r"z\s*=\s*([-+]?\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if not match:
            # Default of the shipped files: camera at the origin, 1 m up.
            return 0.0, 0.0, -1.0
        return (
            float(match.group(1)),
            float(match.group(2)),
            float(match.group(3)),
        )

    @staticmethod
    def _parse_targets(text: str) -> List[SurveyedTarget]:
        targets: List[SurveyedTarget] = []
        pattern = re.compile(
            r"^(person[^:]*):\s*x\s*=\s*([-+]?\d+(?:\.\d+)?)\s*,\s*"
            r"y\s*=\s*([-+]?\d+(?:\.\d+)?)",
            re.IGNORECASE | re.MULTILINE,
        )
        size_pattern = re.compile(r"\(([-+]?\d+(?:\.\d+)?)\s*m\s*person size\)", re.I)
        for line in text.splitlines():
            match = pattern.match(line.strip())
            if not match:
                continue
            size = size_pattern.search(line)
            targets.append(
                SurveyedTarget(
                    label=match.group(1).strip(),
                    x=float(match.group(2)),
                    y=float(match.group(3)),
                    height_m=float(size.group(1)) if size else None,
                )
            )
        return targets

    def __repr__(self) -> str:
        return (
            f"PositionTxtParser(height={self.camera_height_m:.2f} m, "
            f"pitch={self.camera_pitch_deg:.1f} deg, "
            f"targets={len(self.targets)})"
        )


class StaticExtrinsicsProvider:
    """Fixed camera pose, served through the pose-provider interface."""

    def __init__(
        self,
        camera_height_m: float,
        camera_pitch_deg: float,
        camera_position_world: Tuple[float, float] = (0.0, 0.0),
        ground_z: float = 0.0,
        yaw_deg: float = 0.0,
        mount: Optional[CameraMount] = None,
    ):
        """
        Parameters
        ----------
        camera_height_m:
            Height of the optical centre above the ground plane, metres.
        camera_pitch_deg:
            Downward tilt of the optical axis, degrees.
        camera_position_world:
            Horizontal ``(x, y)`` of the camera in the world frame.
        ground_z:
            Height of the ground plane in the world frame.  Defaults to ``0.0``,
            which is the natural choice here since ``position.txt`` gives the
            camera height above that very floor.  The flying recordings use the
            site constant ``-0.56`` instead; see ``docs/conventions.md``.
        yaw_deg:
            Heading of the camera about the world vertical.  ``0`` points the
            optical axis along ``+x``.
        mount:
            Body-to-optical mount.  Defaults to a mount with **zero** body
            offset, because ``position.txt`` records the camera position
            directly rather than a body origin the camera hangs below.
        """
        self.camera_height = float(camera_height_m)
        self.pitch_deg = float(camera_pitch_deg)
        self.ground_z = float(ground_z)
        self.yaw_deg = float(yaw_deg)
        self.mount = mount or CameraMount(
            pitch_deg=self.pitch_deg, offset_body=np.zeros(3)
        )

        x, y = camera_position_world
        self.camera_center = np.array(
            [float(x), float(y), self.ground_z + self.camera_height], dtype=float
        )
        self.extrinsics = static_camera_extrinsics(
            self.camera_center, mount=self.mount, yaw_deg=self.yaw_deg
        )

        logger.info(
            "Static camera: centre=(%.2f, %.2f, %.2f) m, pitch=%.1f deg down, "
            "ground plane z=%.2f m",
            *self.camera_center,
            self.pitch_deg,
            self.ground_z,
        )

    @classmethod
    def from_position_file(
        cls,
        position_txt_path,
        ground_z: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> "StaticExtrinsicsProvider":
        """Build from a ``position.txt`` file."""
        parser = PositionTxtParser(position_txt_path)
        logger.info("Loaded %s: %r", Path(position_txt_path).name, parser)
        return cls(
            camera_height_m=parser.camera_height_m,
            camera_pitch_deg=parser.camera_pitch_deg,
            camera_position_world=(parser.camera_x, parser.camera_y),
            ground_z=ground_z,
            yaw_deg=yaw_deg,
        )

    # --------------------------------------------- pose-provider interface

    def get_extrinsics(self, frame_idx: Optional[int] = None) -> Extrinsics:
        """The same extrinsics for every frame: the camera does not move."""
        return self.extrinsics

    def get_extrinsics_at_time(self, timestamp_s: float) -> Extrinsics:
        return self.extrinsics

    def get_telemetry(self, frame_idx: Optional[int] = None) -> dict:
        return {
            "position_enu": {
                "x": float(self.camera_center[0]),
                "y": float(self.camera_center[1]),
                "z": float(self.camera_center[2]),
            },
            "velocity_enu": {"x": 0.0, "y": 0.0, "z": 0.0},
            "altitude_agl": self.camera_height,
            "stationary": True,
        }

    def has_frame(self, frame_idx: int) -> bool:
        return True

    def get_statistics(self) -> dict:
        return {
            "num_frames": 0,
            "altitude_agl": {
                "mean": self.camera_height,
                "std": 0.0,
                "min": self.camera_height,
                "max": self.camera_height,
            },
            "speed": {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0},
        }

    @property
    def telemetry_by_frame(self) -> dict:
        """Empty: there is no per-frame telemetry for a fixed camera."""
        return {}
