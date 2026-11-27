#!/usr/bin/env python3
"""Single-target reference implementation, with explicit temporal synchronisation.

The minimal readable version of the chain: one detection, one EKF, no data
association.  Where ``track_multi_target.py`` indexes the camera pose by frame
number, this script does the thing Section 6.2.5 actually describes:

1. read each frame's capture timestamp,
2. subtract a fixed camera latency ``tau`` (the capture-to-timestamp delay),
3. interpolate the platform pose to that corrected instant -- position
   linearly, attitude by SLERP of the unit quaternions, which respects the
   geometry of SO(3).

A pose paired with a mis-synchronised frame injects a spurious apparent motion
of the target, so this step is a prerequisite for the extrinsic-aware
covariance of Eq. (6.10) to reflect real pose uncertainty rather than a timing
artefact.  Sweeping ``--latency`` and watching the mean innovation norm in the
CSV is the practical way to find ``tau`` for a new rig.

Frame timestamps come from the recorder's ``metadata.jsonl`` (one JSON object
per frame) or, failing that, from the ``timestamp`` field of the telemetry file
itself.

Example
-------
::

    python scripts/track_single_target.py \\
        --video      /path/to/stream.mp4 \\
        --telemetry  /path/to/telemetry_sync.json \\
        --timestamps /path/to/metadata.jsonl \\
        --weights    /path/to/person.pt \\
        --latency    0.05 \\
        --csv        out/single_target.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from uavtrack.cli import (  # noqa: E402
    add_intrinsics_arguments,
    add_mount_arguments,
    configure_logging,
    dist_coeffs_from_args,
    load_extrinsics_cov,
    mount_from_args,
    read_video_shape,
    resolve_intrinsics,
)
from uavtrack.ekf import EKFConfig, EKFTracker, isotropic_pose_covariance  # noqa: E402
from uavtrack.geometry import project_point, undistort_pixels  # noqa: E402
from uavtrack.telemetry import TelemetryPoseProvider  # noqa: E402

logger = logging.getLogger("track_single_target")


def load_frame_timestamps(path: Path) -> List[float]:
    """Read per-frame capture timestamps, in seconds, from a JSONL or JSON file.

    Accepts the recorder's ``metadata.jsonl`` (keys ``server_capture_utc_ns``,
    ``server_capture_utc_s``, ``client_receive_time_s``, ``timestamp_ns`` or
    ``timestamp``) as well as a plain JSON array of numbers.  Values larger than
    1e6 are taken to be nanoseconds.
    """
    path = Path(path)
    text = path.read_text()

    def to_seconds(value) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, dict):
            for key in (
                "server_capture_utc_ns",
                "timestamp_ns",
                "time_ns",
                "last_capture_utc_ns",
            ):
                if key in value:
                    return float(value[key]) / 1e9
            for key in (
                "server_capture_utc_s",
                "client_receive_time_s",
                "timestamp",
                "time_s",
                "time",
            ):
                if key in value:
                    return float(value[key])
            return None
        number = float(value)
        return number / 1e9 if abs(number) >= 1e6 else number

    entries = []
    try:
        data = json.loads(text)
        entries = data if isinstance(data, list) else data.get("timestamps", [])
    except json.JSONDecodeError:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                entries.append(float(line))

    timestamps = [to_seconds(entry) for entry in entries]
    timestamps = [t for t in timestamps if t is not None]
    if not timestamps:
        raise ValueError(f"No usable frame timestamps found in {path}")
    return timestamps


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Single-target monocular tracking with latency-corrected, "
            "SLERP-interpolated camera poses."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io_group = parser.add_argument_group("inputs and outputs")
    io_group.add_argument("--video", required=True, type=Path, help="Input video.")
    io_group.add_argument(
        "--telemetry", required=True, type=Path, help="telemetry_sync.json."
    )
    io_group.add_argument(
        "--timestamps",
        type=Path,
        help="Per-frame capture timestamps (metadata.jsonl). Falls back to the "
        "telemetry file's own 'timestamp' field when omitted.",
    )
    io_group.add_argument("--output", type=Path, help="Annotated output video.")
    io_group.add_argument("--csv", type=Path, help="Per-frame state/innovation CSV.")
    io_group.add_argument("--max-frames", type=int)

    det = parser.add_argument_group("detector")
    det.add_argument("--weights", required=True, type=Path, help="YOLO weights (.pt).")
    det.add_argument("--device", default=None, help="Torch device; autodetected.")
    det.add_argument("--conf", default=0.5, type=float)
    det.add_argument("--no-undistort", action="store_true")

    add_intrinsics_arguments(parser)
    add_mount_arguments(parser)

    sync = parser.add_argument_group("temporal synchronisation")
    sync.add_argument(
        "--latency",
        default=0.0,
        type=float,
        help="Fixed camera latency tau, seconds, subtracted from every frame "
        "timestamp before the pose is interpolated.",
    )
    sync.add_argument(
        "--by-frame-index",
        action="store_true",
        help="Disable interpolation and look the pose up by frame index "
        "(what track_multi_target.py does).",
    )

    geom = parser.add_argument_group("scene geometry")
    geom.add_argument("--z-ground", default=0.0, type=float)
    geom.add_argument("--no-altitude-agl", action="store_true")

    flt = parser.add_argument_group("filter")
    flt.add_argument("--sigma-acc", default=0.5, type=float)
    flt.add_argument("--sigma-meas", default=10.0, type=float)
    flt.add_argument("--sigma-init-pos", default=5.0, type=float)
    flt.add_argument("--sigma-init-vel", default=1.0, type=float)
    flt.add_argument(
        "--sigma-pose",
        default=1.5e-5**0.5,
        type=float,
        help="Standard deviation of the isotropic pose uncertainty, "
        "Sigma = sigma^2 I_6. The default (3.87e-3) is the variance 1.5e-5 "
        "calibrated from the NIS on the flight data.",
    )
    flt.add_argument("--extrinsics-cov", type=Path)
    flt.add_argument("--pose-off", action="store_true")
    flt.add_argument(
        "--gate",
        default=9.21,
        type=float,
        help="Chi-square gate on the NIS (99%% for 2 DoF). Detections above it "
        "do not update the filter. Use 0 to disable.",
    )
    flt.add_argument(
        "--reinit-gap",
        default=0.5,
        type=float,
        help="Seconds without a received or an accepted detection after which "
        "the filter is re-initialized from the current detection. Use 0 to "
        "disable.",
    )

    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)

    from ultralytics import YOLO  # lazy: optional dependency

    video_shape = read_video_shape(args.video)
    intrinsics = resolve_intrinsics(args, video_shape)
    dist_coeffs = dist_coeffs_from_args(args)
    undistort = (not args.no_undistort) and bool(np.any(dist_coeffs))

    provider = TelemetryPoseProvider(
        args.telemetry,
        mount=mount_from_args(args),
        use_altitude_agl=not args.no_altitude_agl,
    )

    timestamps: Optional[List[float]] = None
    if not args.by_frame_index:
        if args.timestamps is not None:
            timestamps = load_frame_timestamps(args.timestamps)
            logger.info("Loaded %d frame timestamps", len(timestamps))
        else:
            timestamps = [
                float(entry["timestamp"])
                for entry in provider.telemetry_data
                if "timestamp" in entry
            ] or None
            if timestamps is None:
                logger.warning(
                    "No frame timestamps available; falling back to frame-index "
                    "lookup (--latency has no effect)."
                )

    if args.pose_off:
        extrinsics_cov = None
    elif args.extrinsics_cov is not None:
        extrinsics_cov = load_extrinsics_cov(args.extrinsics_cov)
    else:
        extrinsics_cov = isotropic_pose_covariance(args.sigma_pose)

    tracker = EKFTracker(
        intrinsics,
        EKFConfig(
            sigma_acc=args.sigma_acc,
            sigma_meas_u=args.sigma_meas,
            sigma_meas_v=args.sigma_meas,
            sigma_init_pos=args.sigma_init_pos,
            sigma_init_vel=args.sigma_init_vel,
            z_ground=args.z_ground,
            extrinsics_cov=extrinsics_cov,
            gate_threshold=args.gate if args.gate > 0 else None,
            reinit_gap_s=args.reinit_gap if args.reinit_gap > 0 else None,
        ),
    )

    model = YOLO(str(args.weights))
    if args.device:
        model.to(args.device)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width, height = video_shape

    writer = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    csv_handle = None
    csv_writer = None
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        csv_handle = args.csv.open("w", newline="")
        csv_writer = csv.writer(csv_handle)
        csv_writer.writerow(
            ["frame", "time_s", "u", "v", "X", "Y", "Vx", "Vy", "innovation", "nis"]
        )

    frame_idx = 0
    prev_time: Optional[float] = None

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            if timestamps is not None and frame_idx < len(timestamps):
                capture_time = timestamps[frame_idx] - args.latency
                try:
                    extrinsics = provider.get_extrinsics_at_time(capture_time)
                except ValueError:
                    timestamps = None
                    continue
                rel_time = capture_time
            else:
                try:
                    extrinsics = provider.get_extrinsics(frame_idx)
                except KeyError:
                    logger.warning("No pose for frame %d; skipping", frame_idx)
                    frame_idx += 1
                    continue
                rel_time = frame_idx / fps

            dt = 1.0 / fps if prev_time is None else max(rel_time - prev_time, 1e-6)
            prev_time = rel_time

            results = model(
                frame, classes=[0], conf=args.conf, verbose=False, stream=True
            )
            best = None
            for result in results:
                for box in result.boxes:
                    confidence = float(box.conf[0].item())
                    if best is None or confidence > best[1]:
                        best = (
                            [float(v) for v in box.xyxy[0].cpu().numpy()],
                            confidence,
                        )

            if tracker.initialized:
                tracker.predict(dt)

            foot = None
            nis = float("nan")
            innovation = float("nan")
            if best is not None:
                x1, y1, x2, y2 = best[0]
                u, v = (x1 + x2) / 2.0, y2
                if undistort:
                    u, v = undistort_pixels(
                        np.array([[u, v]]), intrinsics, dist_coeffs
                    )[0]
                foot = (float(u), float(v))
                if tracker.step(foot, extrinsics, rel_time) in ("update", "reject"):
                    nis = tracker.last_debug.get("nis", float("nan"))
                    innovation = tracker.last_debug.get(
                        "innovation_norm", float("nan")
                    )

            if csv_writer is not None:
                csv_writer.writerow(
                    [
                        frame_idx,
                        f"{rel_time:.6f}",
                        f"{foot[0]:.3f}" if foot else "nan",
                        f"{foot[1]:.3f}" if foot else "nan",
                        (
                            f"{tracker.state[0]:.6f}"
                            if tracker.initialized
                            else "nan"
                        ),
                        (
                            f"{tracker.state[1]:.6f}"
                            if tracker.initialized
                            else "nan"
                        ),
                        (
                            f"{tracker.state[2]:.6f}"
                            if tracker.initialized
                            else "nan"
                        ),
                        (
                            f"{tracker.state[3]:.6f}"
                            if tracker.initialized
                            else "nan"
                        ),
                        f"{innovation:.4f}",
                        f"{nis:.6g}",
                    ]
                )

            if writer is not None:
                canvas = frame.copy()
                if best is not None:
                    x1, y1, x2, y2 = (int(v) for v in best[0])
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 255), 2)
                if foot is not None:
                    cv2.circle(
                        canvas, (int(foot[0]), int(foot[1])), 5, (0, 255, 0), -1
                    )
                if tracker.initialized:
                    proj = project_point(
                        tracker.position_3d(), intrinsics, extrinsics
                    )
                    if proj is not None:
                        cv2.circle(
                            canvas, (int(proj[0]), int(proj[1])), 6, (0, 0, 255), -1
                        )
                    cv2.putText(
                        canvas,
                        f"X={tracker.state[0]:.2f} Y={tracker.state[1]:.2f} "
                        f"NIS={nis:.3g}",
                        (24, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                writer.write(canvas)

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_handle is not None:
            csv_handle.close()

    logger.info("Processed %d frames.", frame_idx)
    if args.csv is not None:
        logger.info("CSV: %s", args.csv)
    if args.output is not None:
        logger.info("Video: %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
