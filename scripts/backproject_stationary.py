#!/usr/bin/env python3
"""No-filter ablation: back-project every detection to the ground, no EKF.

Same detector, same intrinsics, same extrinsics as ``track_stationary.py``, but
the EKF is switched off entirely and each foot pixel is lifted independently by
the ray/plane intersection of Eq. (6.4).  Running the two side by side isolates
what the recursive filter actually buys over the raw single-frame geometry --
the comparison Table 6.1 makes for the flight data, where the per-frame lift
reaches a median of 1.05 m and the end-to-end tracker 1.43 m.

Writes ``backprojected_points.csv`` with one row per detection
(``frame, det_id, time_s, u, v, X, Y, Z, valid``) and an annotated video.

Example
-------
::

    python scripts/backproject_stationary.py \\
        --video    /path/to/stream.mp4 \\
        --metadata /path/to/metadata.jsonl \\
        --position data/stationary/11_4m/position.txt \\
        --output   out/backproject_11_4m \\
        --skip-detection
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from uavtrack.cli import (  # noqa: E402
    add_intrinsics_arguments,
    configure_logging,
    dist_coeffs_from_args,
    read_video_shape,
    resolve_intrinsics,
)
from uavtrack.detector import (  # noqa: E402
    Measurement,
    MetadataMeasurementProvider,
    YOLODetector,
)
from uavtrack.geometry import (  # noqa: E402
    CameraIntrinsics,
    Extrinsics,
    ray_ground_intersection,
    undistort_pixels,
)
from uavtrack.static_extrinsics import StaticExtrinsicsProvider  # noqa: E402

logger = logging.getLogger("backproject")

OVERLAY_COLORS = [(0, 255, 0), (0, 200, 255), (255, 100, 0), (200, 0, 255)]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ray/plane back-projection of detections, with no filtering.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", required=True, type=Path, help="Input MP4.")
    parser.add_argument(
        "--metadata", required=True, type=Path, help="Per-frame metadata JSONL."
    )
    parser.add_argument(
        "--position", required=True, type=Path, help="Surveyed position.txt."
    )
    parser.add_argument("--output", required=True, type=Path, help="Output directory.")
    parser.add_argument("--max-frames", type=int, help="Stop after this many frames.")

    det = parser.add_argument_group("detector")
    det.add_argument("--weights", type=Path, help="YOLO weights (.pt).")
    det.add_argument("--device", default="cpu", help="Torch device for YOLO.")
    det.add_argument("--detector-conf", default=0.05, type=float)
    det.add_argument("--detector-top-cutoff", default=0.0, type=float)
    det.add_argument(
        "--max-detections", default=3, type=int, help="Detections kept per frame."
    )
    det.add_argument(
        "--skip-detection",
        action="store_true",
        help="Replay detections from --metadata instead of running YOLO.",
    )

    add_intrinsics_arguments(parser)
    parser.add_argument(
        "--no-undistort",
        action="store_true",
        help="Skip the plumb-bob undistortion of the foot pixel.",
    )

    geom = parser.add_argument_group("scene geometry")
    geom.add_argument("--z-ground", default=0.0, type=float)
    geom.add_argument("--pitch-deg", type=float, help="Override camera tilt (deg).")
    geom.add_argument("--yaw-deg", default=0.0, type=float)
    geom.add_argument("--camera-x", type=float)
    geom.add_argument("--camera-y", type=float)
    geom.add_argument("--camera-height", type=float)

    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser.parse_args(argv)


def build_provider(args: argparse.Namespace) -> StaticExtrinsicsProvider:
    provider = StaticExtrinsicsProvider.from_position_file(
        args.position, ground_z=args.z_ground, yaw_deg=args.yaw_deg
    )
    height = (
        args.camera_height if args.camera_height is not None else provider.camera_height
    )
    pitch = args.pitch_deg if args.pitch_deg is not None else provider.pitch_deg
    x = args.camera_x if args.camera_x is not None else float(provider.camera_center[0])
    y = args.camera_y if args.camera_y is not None else float(provider.camera_center[1])
    return StaticExtrinsicsProvider(
        camera_height_m=height,
        camera_pitch_deg=pitch,
        camera_position_world=(x, y),
        ground_z=args.z_ground,
        yaw_deg=args.yaw_deg,
    )


def measurements_for_frame(
    args: argparse.Namespace,
    metadata: MetadataMeasurementProvider,
    detector: Optional[YOLODetector],
    frame_idx: int,
    frame: np.ndarray,
) -> List[Measurement]:
    if args.skip_detection:
        measurement = metadata.get_measurement(frame_idx)
        return [measurement] if measurement else []
    if detector is None:
        raise RuntimeError("Detector not initialised")
    return detector.detect_all(frame, frame_idx, max_detections=args.max_detections)


def draw_overlay(
    frame: np.ndarray,
    rows: Sequence[Tuple[Measurement, Optional[np.ndarray], int]],
) -> np.ndarray:
    canvas = frame.copy()
    if not rows:
        cv2.putText(
            canvas,
            "No detections",
            (24, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas
    for measurement, world, det_id in rows:
        color = OVERLAY_COLORS[det_id % len(OVERLAY_COLORS)]
        text_origin = (24, 40 + 20 * det_id)
        if measurement.bbox:
            x1, y1, x2, y2 = map(int, measurement.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            text_origin = (x1, max(20, y1 - 10))
        if measurement.feet:
            u, v = map(int, measurement.feet)
            cv2.circle(canvas, (u, v), 4, color, -1)
            if not measurement.bbox:
                text_origin = (u + 5, max(20, v - 10))
        text = (
            f"#{det_id} X={world[0]:.2f} Y={world[1]:.2f} Z={world[2]:.2f}"
            if world is not None
            else f"#{det_id} no intersection"
        )
        cv2.putText(
            canvas,
            text,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def run(args: argparse.Namespace) -> Tuple[Path, Path]:
    video_shape = read_video_shape(args.video)
    intrinsics: CameraIntrinsics = resolve_intrinsics(
        args, video_shape, metadata_path=args.metadata
    )
    dist_coeffs = dist_coeffs_from_args(args)
    undistort = (not args.no_undistort) and bool(np.any(dist_coeffs))

    provider = build_provider(args)
    extr: Extrinsics = provider.get_extrinsics()

    metadata = MetadataMeasurementProvider(args.metadata)
    detector: Optional[YOLODetector] = None
    if not args.skip_detection:
        if args.weights is None:
            logger.warning("No --weights given; switching to metadata replay.")
            args.skip_detection = True
        else:
            detector = YOLODetector(
                args.weights,
                device=args.device,
                conf=args.detector_conf,
                top_cutoff_ratio=args.detector_top_cutoff,
            )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "backprojected_points.csv"
    video_out = output_dir / "backprojected_video.mp4"

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = video_shape
    writer = cv2.VideoWriter(
        str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to create video writer at {video_out}")

    dt = 1.0 / max(fps, 1e-6)
    base_time: Optional[float] = None
    frame_idx = 0
    n_valid = 0
    n_total = 0

    try:
        with csv_path.open("w", newline="") as handle:
            csv_writer = csv.writer(handle)
            csv_writer.writerow(
                ["frame", "det_id", "time_s", "u", "v", "X", "Y", "Z", "valid"]
            )
            while True:
                if args.max_frames is not None and frame_idx >= args.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break

                timestamp = metadata.get_timestamp(frame_idx)
                if timestamp is not None:
                    if base_time is None:
                        base_time = timestamp
                    time_s = timestamp - base_time
                else:
                    time_s = frame_idx * dt

                rows: List[Tuple[Measurement, Optional[np.ndarray], int]] = []
                for det_id, measurement in enumerate(
                    measurements_for_frame(args, metadata, detector, frame_idx, frame)
                ):
                    world = None
                    if measurement.feet:
                        u, v = float(measurement.feet[0]), float(measurement.feet[1])
                        if undistort:
                            u, v = undistort_pixels(
                                np.array([[u, v]]), intrinsics, dist_coeffs
                            )[0]
                        world = ray_ground_intersection(
                            u, v, intrinsics, extr, args.z_ground
                        )
                    n_total += 1
                    if world is None:
                        csv_writer.writerow(
                            [
                                frame_idx,
                                det_id,
                                f"{time_s:.6f}",
                                (
                                    f"{measurement.feet[0]:.3f}"
                                    if measurement.feet
                                    else "nan"
                                ),
                                (
                                    f"{measurement.feet[1]:.3f}"
                                    if measurement.feet
                                    else "nan"
                                ),
                                "nan",
                                "nan",
                                "nan",
                                0,
                            ]
                        )
                    else:
                        n_valid += 1
                        csv_writer.writerow(
                            [
                                frame_idx,
                                det_id,
                                f"{time_s:.6f}",
                                f"{measurement.feet[0]:.3f}",
                                f"{measurement.feet[1]:.3f}",
                                f"{world[0]:.6f}",
                                f"{world[1]:.6f}",
                                f"{world[2]:.6f}",
                                1,
                            ]
                        )
                    rows.append((measurement, world, det_id))

                writer.write(draw_overlay(frame, rows))
                frame_idx += 1
    finally:
        cap.release()
        writer.release()

    logger.info(
        "Processed %d frames, %d detections, %d lifted to the ground plane.",
        frame_idx,
        n_total,
        n_valid,
    )
    return video_out, csv_path


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    video_out, csv_out = run(args)
    logger.info("Done. Video: %s  CSV: %s", video_out, csv_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
