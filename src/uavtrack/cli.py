"""Shared command-line plumbing for the scripts in ``scripts/``.

Keeps the intrinsics resolution, the camera-mount flags and the pose-covariance
loader in one place so that every entry point exposes the same surface and the
calibration constants of Chapter 6 are written down exactly once.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .frames import DEFAULT_CAMERA_DROP_M, DEFAULT_CAMERA_PITCH_DEG, CameraMount
from .geometry import CameraIntrinsics

try:  # optional: only used to parse ROS camera_info YAML
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

logger = logging.getLogger(__name__)


#: Calibration of the TU Berlin UBADRON camera (Raspberry Pi Global Shutter,
#: Sony IMX296, 6 mm C-mount lens, 1280x960), from an offline checkerboard
#: calibration. Chapter 6, "Experimental Platform", quotes these rounded to
#: fx = 1592.3, fy = 1513.2, cx = 640.5, cy = 434.1.
DEFAULT_INTRINSICS = CameraIntrinsics(
    fx=1592.257037,
    fy=1513.221924,
    cx=640.451350,
    cy=434.127426,
)

#: Plumb-bob distortion coefficients [k1, k2, p1, p2, k3] of the same
#: calibration. The strong barrel term k1 = -0.494 is why every measurement is
#: undistorted before it enters the filter (Section 6.2.2).
DEFAULT_DIST_COEFFS = np.array(
    [-0.494101, 0.262606, 0.000923, -0.002056, 0.000000], dtype=float
)

#: Native image size the calibration above refers to.
DEFAULT_IMAGE_SIZE = (1280, 960)


# --------------------------------------------------------------------- flags


def add_intrinsics_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the camera-calibration flags shared by every script."""
    group = parser.add_argument_group("camera calibration")
    group.add_argument(
        "--intrinsics-json",
        type=Path,
        help="JSON file with fx, fy, cx, cy (highest priority after the "
        "individual --fx/--fy/--cx/--cy overrides).",
    )
    group.add_argument(
        "--camera-info",
        type=Path,
        help="ROS camera_info YAML with camera_matrix or projection_matrix.",
    )
    group.add_argument("--fx", type=float, help="Override fx.")
    group.add_argument("--fy", type=float, help="Override fy.")
    group.add_argument("--cx", type=float, help="Override cx.")
    group.add_argument("--cy", type=float, help="Override cy.")
    group.add_argument(
        "--dist-coeffs",
        type=float,
        nargs=5,
        metavar=("K1", "K2", "P1", "P2", "K3"),
        help=(
            "Plumb-bob distortion coefficients. Defaults to the TU Berlin "
            "calibration; pass five zeros to disable undistortion."
        ),
    )


def add_mount_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the camera-mount flags (see ``docs/conventions.md``)."""
    group = parser.add_argument_group("camera mount")
    group.add_argument(
        "--camera-pitch-deg",
        type=float,
        default=DEFAULT_CAMERA_PITCH_DEG,
        help=(
            "Downward tilt of the optical axis, degrees "
            f"(default: {DEFAULT_CAMERA_PITCH_DEG:g}, the flight platform)."
        ),
    )
    group.add_argument(
        "--camera-offset-body",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=[0.0, 0.0, -DEFAULT_CAMERA_DROP_M],
        help=(
            "Position of the optical centre in the FLU body frame, metres "
            f"(default: 0 0 -{DEFAULT_CAMERA_DROP_M:g}, i.e. "
            f"{DEFAULT_CAMERA_DROP_M:g} m below the body origin)."
        ),
    )


def mount_from_args(args: argparse.Namespace) -> CameraMount:
    """Build a :class:`~uavtrack.frames.CameraMount` from parsed arguments."""
    return CameraMount(
        pitch_deg=args.camera_pitch_deg,
        offset_body=np.array(args.camera_offset_body, dtype=float),
    )


def dist_coeffs_from_args(args: argparse.Namespace) -> np.ndarray:
    """Distortion coefficients, defaulting to the TU Berlin calibration."""
    if getattr(args, "dist_coeffs", None) is None:
        return DEFAULT_DIST_COEFFS.copy()
    return np.array(args.dist_coeffs, dtype=float)


# --------------------------------------------------------------- resolution


def read_video_shape(video_path: Path) -> Tuple[int, int]:
    """Return ``(width, height)`` of a video file."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Failed to read video dimensions from {video_path}")
    return width, height


def resolve_intrinsics(
    args: argparse.Namespace,
    video_shape: Optional[Tuple[int, int]] = None,
    metadata_path: Optional[Path] = None,
) -> CameraIntrinsics:
    """Resolve the intrinsics from the flags, a metadata file, or the default.

    Priority: individual ``--fx/--fy/--cx/--cy`` overrides, then
    ``--intrinsics-json``, then ``--camera-info``, then per-frame metadata, then
    :data:`DEFAULT_INTRINSICS`.
    """
    candidate: Optional[CameraIntrinsics] = None
    if getattr(args, "intrinsics_json", None):
        candidate = load_intrinsics_from_json(args.intrinsics_json)
    if candidate is None and getattr(args, "camera_info", None):
        candidate = load_intrinsics_from_camera_info(args.camera_info)
    if candidate is None and metadata_path is not None:
        candidate = load_intrinsics_from_metadata(metadata_path)
    if candidate is None:
        candidate = DEFAULT_INTRINSICS
        if video_shape is not None and tuple(video_shape) != DEFAULT_IMAGE_SIZE:
            logger.warning(
                "Using the default %dx%d calibration on a %dx%d video; pass "
                "--intrinsics-json or --camera-info for your own camera.",
                *DEFAULT_IMAGE_SIZE,
                *video_shape,
            )
    fx = args.fx if getattr(args, "fx", None) is not None else candidate.fx
    fy = args.fy if getattr(args, "fy", None) is not None else candidate.fy
    cx = args.cx if getattr(args, "cx", None) is not None else candidate.cx
    cy = args.cy if getattr(args, "cy", None) is not None else candidate.cy
    return CameraIntrinsics(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy))


def load_intrinsics_from_json(path: Path) -> CameraIntrinsics:
    data = json.loads(Path(path).read_text())
    required = {"fx", "fy", "cx", "cy"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"Intrinsics JSON {path} is missing keys: {sorted(missing)}")
    return CameraIntrinsics.from_kwargs(**data)


def load_intrinsics_from_metadata(path: Path) -> Optional[CameraIntrinsics]:
    """Scan a JSONL metadata file for an intrinsics block."""
    path = Path(path)
    if not path.exists():
        return None
    with path.open("r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            for block in (entry, entry.get("intrinsics")):
                if isinstance(block, dict) and all(
                    k in block for k in ("fx", "fy", "cx", "cy")
                ):
                    return CameraIntrinsics.from_kwargs(
                        **{k: block[k] for k in ("fx", "fy", "cx", "cy")}
                    )
    return None


def load_intrinsics_from_camera_info(path: Path) -> Optional[CameraIntrinsics]:
    """Parse a ROS ``camera_info`` YAML, with a regex fallback if PyYAML is absent."""
    path = Path(path)
    if not path.exists():
        return None
    text = path.read_text()
    parsed = None
    if yaml is not None:
        try:
            parsed = yaml.safe_load(text)
        except Exception:  # pragma: no cover - malformed YAML falls back to regex
            parsed = None
    if isinstance(parsed, dict):
        intr = _from_camera_info_dict(parsed)
        if intr is not None:
            return intr
    return _from_camera_info_text(text)


def _from_camera_info_dict(data: dict) -> Optional[CameraIntrinsics]:
    proj = data.get("projection_matrix")
    if isinstance(proj, dict) and isinstance(proj.get("data"), (list, tuple)):
        return _from_projection_array([float(v) for v in proj["data"]])
    cam = data.get("camera_matrix")
    if isinstance(cam, dict) and isinstance(cam.get("data"), (list, tuple)):
        return _from_camera_matrix_array([float(v) for v in cam["data"]])
    return None


def _from_camera_info_text(text: str) -> Optional[CameraIntrinsics]:
    proj = _extract_matrix_data(text, "projection_matrix")
    if proj:
        return _from_projection_array(proj)
    cam = _extract_matrix_data(text, "camera_matrix")
    if cam:
        return _from_camera_matrix_array(cam)
    return None


def _extract_matrix_data(text: str, key: str) -> Optional[list]:
    pattern = rf"{key}\s*:\s*(?:\n[^\n]*)*?\n[^\S\n]*data:\s*\[([^\]]+)\]"
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        return None
    values = []
    for token in match.group(1).replace("\n", " ").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values or None


def _from_projection_array(values: list) -> Optional[CameraIntrinsics]:
    if len(values) < 8:
        return None
    return CameraIntrinsics(fx=values[0], fy=values[5], cx=values[2], cy=values[6])


def _from_camera_matrix_array(values: list) -> Optional[CameraIntrinsics]:
    if len(values) < 6:
        return None
    return CameraIntrinsics(fx=values[0], fy=values[4], cx=values[2], cy=values[5])


def load_extrinsics_cov(path: Optional[Path]) -> Optional[np.ndarray]:
    """Load a 6x6 pose covariance from a JSON array or a ``.npy`` file."""
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        matrix = np.load(path)
    else:
        matrix = np.asarray(json.loads(path.read_text()), dtype=float)
    if matrix.shape != (6, 6):
        raise ValueError(
            f"Pose covariance must be 6x6 (rotation block first), got {matrix.shape}"
        )
    return matrix


def configure_logging(level: str) -> None:
    """Standard logging setup for the scripts."""
    logging.basicConfig(
        level=getattr(logging, str(level).upper()),
        format="%(levelname)s %(name)s: %(message)s",
    )
