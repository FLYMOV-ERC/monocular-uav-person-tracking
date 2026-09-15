#!/usr/bin/env python3
"""Track one person from a fixed camera (the 11.4 m / 22.2 m recordings).

This is the simplest entry point into the pipeline: the camera does not move, so
the extrinsics come straight from the surveyed ``position.txt`` and the only
thing varying frame to frame is the detection.  It is the right script to read
first, and the right one to reach for when checking a change to the geometry or
the filter against a known standoff.

The measurement source is either the YOLO detector (``--weights``) or a replay
of pre-computed detections from a metadata JSONL (``--skip-detection``).  The
trained weights of Chapter 6 are not distributed; see the README.

Example
-------
::

    python scripts/track_stationary.py \\
        --video    /path/to/stream.mp4 \\
        --metadata /path/to/metadata.jsonl \\
        --position data/stationary/11_4m/position.txt \\
        --output   out/stationary_11_4m \\
        --skip-detection

Outputs ``out/.../states.csv`` (per-frame state, covariance diagonal and NIS)
and ``out/.../video_tracked.mp4``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from uavtrack.cli import (  # noqa: E402
    add_intrinsics_arguments,
    configure_logging,
    load_extrinsics_cov,
    read_video_shape,
    resolve_intrinsics,
)
from uavtrack.ekf import EKFConfig  # noqa: E402
from uavtrack.pipeline import PipelineConfig, TrackingPipeline  # noqa: E402
from uavtrack.static_extrinsics import StaticExtrinsicsProvider  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ground-plane EKF tracking from a stationary camera.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io_group = parser.add_argument_group("inputs and outputs")
    io_group.add_argument("--video", required=True, type=Path, help="Input MP4.")
    io_group.add_argument(
        "--metadata",
        required=True,
        type=Path,
        help="Per-frame metadata JSONL (timestamps, and detections when "
        "--skip-detection is used).",
    )
    io_group.add_argument(
        "--position",
        required=True,
        type=Path,
        help="Surveyed position.txt describing the fixed camera pose.",
    )
    io_group.add_argument(
        "--output", required=True, type=Path, help="Output directory."
    )
    io_group.add_argument(
        "--max-frames", type=int, help="Stop after this many frames."
    )

    det = parser.add_argument_group("detector")
    det.add_argument(
        "--weights", type=Path, help="YOLO weights (.pt). Required unless "
        "--skip-detection is given."
    )
    det.add_argument("--device", default="cpu", help="Torch device for YOLO.")
    det.add_argument(
        "--detector-conf", default=0.05, type=float, help="Confidence threshold."
    )
    det.add_argument(
        "--detector-top-cutoff",
        default=0.0,
        type=float,
        help="Reject detections whose foot pixel falls in this top fraction of "
        "the image (0 disables).",
    )
    det.add_argument(
        "--skip-detection",
        action="store_true",
        help="Replay detections from --metadata instead of running YOLO.",
    )

    add_intrinsics_arguments(parser)

    geom = parser.add_argument_group("scene geometry")
    geom.add_argument(
        "--z-ground",
        default=0.0,
        type=float,
        help="Height of the ground plane in the world frame. The default of 0 "
        "pairs with position.txt, which gives the camera height above that "
        "same floor.",
    )
    geom.add_argument(
        "--pitch-deg",
        type=float,
        help="Override the downward camera tilt read from position.txt.",
    )
    geom.add_argument(
        "--yaw-deg",
        default=0.0,
        type=float,
        help="Heading of the camera about the world vertical; 0 points the "
        "optical axis along +x.",
    )
    geom.add_argument("--camera-x", type=float, help="Override camera x (m).")
    geom.add_argument("--camera-y", type=float, help="Override camera y (m).")
    geom.add_argument(
        "--camera-height",
        type=float,
        help="Override the camera height above the ground plane (m).",
    )

    flt = parser.add_argument_group("filter")
    flt.add_argument(
        "--sigma-acc", default=0.5, type=float, help="Acceleration intensity (m/s^2)."
    )
    flt.add_argument(
        "--sigma-meas", default=4.0, type=float, help="Pixel noise std, both axes."
    )
    flt.add_argument("--sigma-meas-u", type=float, help="Override pixel noise std, u.")
    flt.add_argument("--sigma-meas-v", type=float, help="Override pixel noise std, v.")
    flt.add_argument(
        "--sigma-init-pos", default=5.0, type=float, help="Initial position std (m)."
    )
    flt.add_argument(
        "--sigma-init-vel", default=1.0, type=float, help="Initial velocity std (m/s)."
    )
    flt.add_argument(
        "--extrinsics-cov",
        type=Path,
        help="6x6 pose covariance Sigma as a JSON array or a .npy file "
        "(rotation block first). Omit to disable the extrinsic term of "
        "Eq. 6.10.",
    )

    parser.add_argument("--debug-visual", action="store_true", help="Extra overlay.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)

    if not args.skip_detection and args.weights is None:
        logging.warning(
            "No --weights given; falling back to metadata replay "
            "(equivalent to --skip-detection)."
        )
        args.skip_detection = True

    video_shape = read_video_shape(args.video)
    intrinsics = resolve_intrinsics(args, video_shape, metadata_path=args.metadata)

    provider = StaticExtrinsicsProvider.from_position_file(
        args.position, ground_z=args.z_ground, yaw_deg=args.yaw_deg
    )
    # Apply the command-line overrides by rebuilding the provider.
    height = (
        args.camera_height if args.camera_height is not None else provider.camera_height
    )
    pitch = args.pitch_deg if args.pitch_deg is not None else provider.pitch_deg
    x = args.camera_x if args.camera_x is not None else float(provider.camera_center[0])
    y = args.camera_y if args.camera_y is not None else float(provider.camera_center[1])
    provider = StaticExtrinsicsProvider(
        camera_height_m=height,
        camera_pitch_deg=pitch,
        camera_position_world=(x, y),
        ground_z=args.z_ground,
        yaw_deg=args.yaw_deg,
    )

    sigma_u = args.sigma_meas_u if args.sigma_meas_u is not None else args.sigma_meas
    sigma_v = args.sigma_meas_v if args.sigma_meas_v is not None else args.sigma_meas
    ekf_config = EKFConfig(
        sigma_acc=args.sigma_acc,
        sigma_meas_u=sigma_u,
        sigma_meas_v=sigma_v,
        sigma_init_pos=args.sigma_init_pos,
        sigma_init_vel=args.sigma_init_vel,
        z_ground=args.z_ground,
        extrinsics_cov=load_extrinsics_cov(args.extrinsics_cov),
    )

    pipeline = TrackingPipeline(
        PipelineConfig(
            video_path=args.video,
            metadata_path=args.metadata,
            output_dir=args.output,
            intrinsics=intrinsics,
            pose_provider=provider,
            ekf_config=ekf_config,
            skip_detection=args.skip_detection,
            debug_visual=args.debug_visual,
            detector_weights=args.weights,
            detector_device=args.device,
            detector_conf=args.detector_conf,
            detector_top_cutoff=args.detector_top_cutoff,
            max_frames=args.max_frames,
        )
    )
    video_out, states_out = pipeline.run()
    logging.info("Done. Video: %s  States: %s", video_out, states_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
