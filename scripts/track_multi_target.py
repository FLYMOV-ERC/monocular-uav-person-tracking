#!/usr/bin/env python3
"""Multi-target person tracking from a moving UAV -- the flagship entry point.

Runs the complete chain of Figure 6.1 over a recorded video:

    YOLO detection
      -> plumb-bob undistortion of the foot pixel        (Section 6.2.2)
      -> ray/ground-plane intersection                    (Eq. 6.4)
      -> SORT association (IoU + Hungarian)               (Section 6.3.1)
      -> one ground-plane EKF per track, with the platform-pose covariance
         propagated into the innovation                   (Eq. 6.10)
      -> annotated video and a per-frame detections JSON

Two camera-pose sources are supported, selected with ``--mode``:

``moving``
    A synchronised telemetry file produced by
    ``tools/rosbag/extract_telemetry.py``.  This is the flight case of
    Chapter 6.

``stationary``
    A surveyed ``position.txt``.  This is what made the separate
    "stationary" copy of this script unnecessary.

What is not here: the trained detector weights and the flight video.  Neither is
redistributed (see the README).  Point ``--weights`` at your own checkpoint and
``--video`` at your own footage; to see the estimator run with no data at all,
use ``sim/mot_simulator.py`` instead.

Example
-------
::

    python scripts/track_multi_target.py \\
        --mode moving \\
        --video     /path/to/stream.mp4 \\
        --telemetry /path/to/telemetry_sync.json \\
        --weights   /path/to/person.pt \\
        --output    out/flight.mp4 \\
        --detections-json out/flight_detections.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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
from uavtrack.ekf import EKFConfig, isotropic_pose_covariance  # noqa: E402
from uavtrack.geometry import (  # noqa: E402
    CameraIntrinsics,
    Extrinsics,
    ray_ground_intersection,
    undistort_pixels,
)
from uavtrack.sort import Detection, SORTTracker, Track, track_color  # noqa: E402
from uavtrack.static_extrinsics import StaticExtrinsicsProvider  # noqa: E402
from uavtrack.telemetry import TelemetryPoseProvider  # noqa: E402

logger = logging.getLogger("track_multi_target")


# --------------------------------------------------------------------- cache


class DetectionCache:
    """Cache YOLO detections per video so re-runs skip inference entirely.

    The key covers the video, the pose source and the weights, plus the mtimes
    of the first two, so the cache invalidates when any input changes.  This is
    what makes it practical to re-tune the filter: detection is the expensive
    stage (Section 6.2.6 puts the detector two to three seconds behind a live
    20 Hz stream on a laptop GPU), the EKF is not.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, video_path: Path, pose_path: Path, weights_path) -> str:
        parts = [str(video_path), str(pose_path), str(weights_path)]
        for path in (video_path, pose_path):
            try:
                parts.append(str(Path(path).stat().st_mtime))
            except OSError:
                pass
        return hashlib.md5("_".join(parts).encode()).hexdigest()

    def path_for(self, video_path: Path, pose_path: Path, weights_path) -> Path:
        return self.cache_dir / f"detections_{self._key(video_path, pose_path, weights_path)}.pkl"

    def load(self, video_path: Path, pose_path: Path, weights_path) -> Optional[dict]:
        path = self.path_for(video_path, pose_path, weights_path)
        if not path.exists():
            return None
        try:
            with path.open("rb") as handle:
                data = pickle.load(handle)
            logger.info(
                "Loaded %d cached frames from %s",
                len(data["detections_by_frame"]),
                path.name,
            )
            return data
        except Exception as exc:  # pragma: no cover - corrupt cache is not fatal
            logger.warning("Could not read cache %s: %s", path.name, exc)
            return None

    def save(
        self,
        video_path: Path,
        pose_path: Path,
        weights_path,
        detections_by_frame: dict,
        metadata: Optional[dict] = None,
    ) -> None:
        path = self.path_for(video_path, pose_path, weights_path)
        try:
            with path.open("wb") as handle:
                pickle.dump(
                    {
                        "detections_by_frame": detections_by_frame,
                        "metadata": metadata or {},
                        "timestamp": time.time(),
                    },
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            logger.info("Wrote %d frames to cache %s", len(detections_by_frame), path.name)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not write cache %s: %s", path.name, exc)


# ----------------------------------------------------------------- detection


class GroundPlaneDetector:
    """YOLO person detection followed by the ray/ground lift of each foot pixel."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        weights_path: Path,
        intrinsics: CameraIntrinsics,
        dist_coeffs: np.ndarray,
        z_ground: float,
        conf_threshold: float = 0.5,
        device: Optional[str] = None,
        max_distance_m: float = 50.0,
        plane_tolerance_m: float = 0.2,
        undistort: bool = True,
    ):
        from ultralytics import YOLO  # imported lazily: optional dependency
        import torch

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        logger.info("Loading YOLO weights from %s", weights_path)
        self.model = YOLO(str(weights_path))
        self.model.to(device)
        self.device = device
        logger.info("YOLO running on %s", device.upper())

        self.intrinsics = intrinsics
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=float)
        self.z_ground = float(z_ground)
        self.conf_threshold = float(conf_threshold)
        self.max_distance_m = float(max_distance_m)
        self.plane_tolerance_m = float(plane_tolerance_m)
        self.undistort = bool(undistort) and bool(np.any(self.dist_coeffs))

    def detect(self, frame: np.ndarray, extrinsics: Extrinsics) -> List[Detection]:
        detections: List[Detection] = []
        results = self.model(
            frame,
            classes=[self.PERSON_CLASS_ID],
            conf=self.conf_threshold,
            verbose=False,
            stream=True,
        )
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].cpu().numpy())
                confidence = float(box.conf[0].item())
                foot = ((x1 + x2) / 2.0, y2)
                detections.append(
                    self._lift(foot, (x1, y1, x2, y2), confidence, extrinsics)
                )
        return detections

    def _lift(
        self,
        foot_pixel,
        bbox,
        confidence: float,
        extrinsics: Extrinsics,
    ) -> Detection:
        u, v = float(foot_pixel[0]), float(foot_pixel[1])
        if self.undistort:
            u, v = undistort_pixels(np.array([[u, v]]), self.intrinsics, self.dist_coeffs)[0]
        world = ray_ground_intersection(
            u, v, self.intrinsics, extrinsics, self.z_ground
        )
        distance = None
        valid = False
        if world is not None:
            distance = float(np.linalg.norm(world - extrinsics.camera_center))
            valid = self._is_plausible(world, distance)
            if not valid:
                world = None
                distance = None
        return Detection(
            bbox=bbox,
            foot_pixel=foot_pixel,
            confidence=confidence,
            position_3d=world,
            distance=distance,
            valid=valid,
        )

    def _is_plausible(self, world: np.ndarray, distance: float) -> bool:
        """Reject lifts that are impossibly far or off the constrained plane."""
        if not np.all(np.isfinite(world)):
            return False
        if distance > self.max_distance_m:
            return False
        return abs(float(world[2]) - self.z_ground) <= self.plane_tolerance_m


# -------------------------------------------------------------- annotation


def annotate(
    frame: np.ndarray,
    tracks: Sequence[Track],
    detections: Sequence[Detection],
    extrinsics: Optional[Extrinsics],
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """Draw raw detections in grey and confirmed tracks in their track colour."""
    canvas = frame.copy()
    height = canvas.shape[0]

    for det_idx, det in enumerate(detections):
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        grey = (200, 200, 200)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), grey, 2)
        cv2.putText(
            canvas,
            f"DET{det_idx}",
            (x1, max(y1 - 40, 45)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            grey,
            2,
        )
        if det.position_3d is not None:
            cv2.putText(
                canvas,
                f"x:{det.position_3d[0]:.1f} y:{det.position_3d[1]:.1f}",
                (x1, max(y1 - 25, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                grey,
                2,
            )
            if det.distance is not None:
                cv2.putText(
                    canvas,
                    f"D:{det.distance:.1f}m",
                    (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    grey,
                    2,
                )
        else:
            cv2.putText(
                canvas,
                "no ground lift",
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (100, 100, 100),
                2,
            )

    for track in tracks:
        bbox = track.predicted_bbox
        if not all(np.isfinite(v) for v in bbox):
            continue
        x1, y1, x2, y2 = (int(v) for v in bbox)
        if not all(-10000 < v < 10000 for v in (x1, y1, x2, y2)):
            continue
        color = track_color(track.track_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            canvas,
            f"ID:{track.track_id}",
            (x1, max(y1 - 60, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
        pos = track.get_position_3d()
        cv2.putText(
            canvas,
            f"x:{pos[0]:.2f} y:{pos[1]:.2f} z:{pos[2]:.2f}m",
            (x1, max(y1 - 40, 40)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
        cv2.putText(
            canvas,
            f"v:{track.speed:.2f}m/s",
            (x1, max(y1 - 20, 60)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    cv2.putText(
        canvas,
        f"Tracks: {len(tracks)} | Detections: {len(detections)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    if extrinsics is not None:
        cv2.putText(
            canvas,
            f"Camera height: {extrinsics.camera_center[2]:.2f} m",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
    cv2.putText(
        canvas,
        f"Frame: {frame_idx + 1}/{total_frames}",
        (10, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    return canvas


# --------------------------------------------------------------------- CLI


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Multi-target person tracking from a moving or stationary camera: "
            "YOLO -> ray/ground lift -> SORT -> pose-aware EKF."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["moving", "stationary"],
        default="moving",
        help="Camera-pose source: telemetry file, or surveyed position.txt.",
    )

    io_group = parser.add_argument_group("inputs and outputs")
    io_group.add_argument("--video", required=True, type=Path, help="Input video.")
    io_group.add_argument(
        "--telemetry", type=Path, help="telemetry_sync.json (required for --mode moving)."
    )
    io_group.add_argument(
        "--position", type=Path, help="position.txt (required for --mode stationary)."
    )
    io_group.add_argument(
        "--output", type=Path, help="Annotated output video. Omit to skip rendering."
    )
    io_group.add_argument(
        "--detections-json",
        type=Path,
        help="Write per-frame tracks and detections here. This is the schema "
        "consumed by tools/viz/plot_tracks_3d.py and "
        "tools/viz/render_annotated_video.py.",
    )
    io_group.add_argument("--max-frames", type=int, help="Stop after this many frames.")
    io_group.add_argument(
        "--show", action="store_true", help="Open a live preview window."
    )

    det = parser.add_argument_group("detector")
    det.add_argument(
        "--weights", required=True, type=Path, help="YOLO weights (.pt)."
    )
    det.add_argument(
        "--device", default=None, help="Torch device; autodetected when omitted."
    )
    det.add_argument("--conf", default=0.5, type=float, help="Confidence threshold.")
    det.add_argument(
        "--max-distance",
        default=50.0,
        type=float,
        help="Reject ground lifts farther than this from the camera (m).",
    )
    det.add_argument(
        "--no-undistort", action="store_true", help="Skip plumb-bob undistortion."
    )

    add_intrinsics_arguments(parser)
    add_mount_arguments(parser)

    geom = parser.add_argument_group("scene geometry")
    geom.add_argument(
        "--z-ground",
        type=float,
        default=None,
        help="Height of the ground plane in the world frame. Defaults to 0 in "
        "--mode moving (altitude AGL is used as the vertical coordinate) and "
        "to 0 in --mode stationary (position.txt gives the height above the "
        "floor). Use -0.56 with --no-altitude-agl on the TU Berlin flights, "
        "whose navigation origin sits 0.56 m above the floor.",
    )
    geom.add_argument(
        "--no-altitude-agl",
        action="store_true",
        help="Use the navigation frame's own z instead of altitude_agl as the "
        "vertical coordinate of the platform.",
    )
    geom.add_argument(
        "--yaw-deg",
        default=0.0,
        type=float,
        help="Camera heading for --mode stationary.",
    )

    flt = parser.add_argument_group("filter and association")
    flt.add_argument("--sigma-acc", default=0.5, type=float)
    flt.add_argument(
        "--sigma-meas", default=10.0, type=float, help="Pixel noise std, both axes."
    )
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
    flt.add_argument(
        "--extrinsics-cov",
        type=Path,
        help="Full 6x6 pose covariance (JSON or .npy), overriding --sigma-pose.",
    )
    flt.add_argument(
        "--pose-off",
        action="store_true",
        help="Drop the extrinsic term of Eq. 6.10 entirely (the ablation).",
    )
    flt.add_argument(
        "--max-age",
        default=5,
        type=int,
        help="Open-loop horizon in frames. Past it the track is dropped and the "
        "next detection re-initialises by ray/plane intersection.",
    )
    flt.add_argument("--min-hits", default=3, type=int)
    flt.add_argument("--iou-threshold", default=0.3, type=float)

    cache = parser.add_argument_group("detection cache")
    cache.add_argument("--cache-dir", type=Path, default=Path("cache"))
    cache.add_argument("--no-cache", action="store_true", help="Disable the cache.")
    cache.add_argument(
        "--force-redetect", action="store_true", help="Ignore an existing cache."
    )

    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser.parse_args(argv)


def build_pose_provider(args: argparse.Namespace):
    if args.mode == "moving":
        if args.telemetry is None:
            raise SystemExit("--telemetry is required with --mode moving")
        return TelemetryPoseProvider(
            args.telemetry,
            mount=mount_from_args(args),
            use_altitude_agl=not args.no_altitude_agl,
        ), args.telemetry
    if args.position is None:
        raise SystemExit("--position is required with --mode stationary")
    return (
        StaticExtrinsicsProvider.from_position_file(
            args.position, ground_z=args.z_ground, yaw_deg=args.yaw_deg
        ),
        args.position,
    )


def _xyz(vector: Optional[np.ndarray]) -> Optional[dict]:
    if vector is None:
        return None
    return {"x": float(vector[0]), "y": float(vector[1]), "z": float(vector[2])}


def detections_to_json(
    frame_idx: int,
    timestamp: float,
    extrinsics: Optional[Extrinsics],
    tracks: Sequence[Track],
    detections: Sequence[Detection],
) -> dict:
    """One record of the detections JSON.

    The schema is the one ``tools/viz/plot_tracks_3d.py`` and
    ``tools/viz/render_annotated_video.py`` read: ``frame_id``, a
    ``drone_state`` block with ``altitude_agl``, and a ``detections`` list whose
    ``position_3d`` is an ``{x, y, z}`` object in world (ENU) coordinates.  It is
    documented in ``docs/pipeline.md``.

    Each detection carries the ``track_id`` of the confirmed track it was
    assigned to, or ``-1`` when it was not associated, so the annotators can
    colour boxes by track.
    """
    matched: Dict[int, int] = {}
    for track in tracks:
        if track.last_detection is None:
            continue
        for index, det in enumerate(detections):
            if det is track.last_detection:
                matched[index] = track.track_id
                break

    record = {
        "frame_id": frame_idx,
        "timestamp": timestamp,
        "detections": [
            {
                "bbox": list(det.bbox),
                "confidence": det.confidence,
                "foot_pixel": list(det.foot_pixel),
                "position_3d": _xyz(det.position_3d),
                "distance": det.distance,
                "valid": det.valid,
                "track_id": matched.get(index, -1),
            }
            for index, det in enumerate(detections)
        ],
        "tracks": [
            {
                "track_id": track.track_id,
                "state": track.get_state().tolist(),
                "position_3d": _xyz(track.get_position_3d()),
                "speed": track.speed,
                "bbox": list(track.predicted_bbox),
            }
            for track in tracks
        ],
    }
    if extrinsics is not None:
        record["drone_state"] = {
            "position_enu": _xyz(extrinsics.camera_center),
            "altitude_agl": float(extrinsics.camera_center[2]),
        }
    return record


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)

    if args.z_ground is None:
        args.z_ground = -0.56 if (args.mode == "moving" and args.no_altitude_agl) else 0.0
        logger.info("Ground plane not given; using z_ground = %.2f m", args.z_ground)

    pose_provider, pose_path = build_pose_provider(args)
    video_shape = read_video_shape(args.video)
    intrinsics = resolve_intrinsics(args, video_shape)
    dist_coeffs = dist_coeffs_from_args(args)

    if args.pose_off:
        extrinsics_cov = None
    elif args.extrinsics_cov is not None:
        extrinsics_cov = load_extrinsics_cov(args.extrinsics_cov)
    else:
        extrinsics_cov = isotropic_pose_covariance(args.sigma_pose)

    ekf_config = EKFConfig(
        sigma_acc=args.sigma_acc,
        sigma_meas_u=args.sigma_meas,
        sigma_meas_v=args.sigma_meas,
        sigma_init_pos=args.sigma_init_pos,
        sigma_init_vel=args.sigma_init_vel,
        z_ground=args.z_ground,
        extrinsics_cov=extrinsics_cov,
    )
    tracker = SORTTracker(
        intrinsics=intrinsics,
        ekf_config=ekf_config,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold,
    )

    use_cache = not args.no_cache
    cache = DetectionCache(args.cache_dir) if use_cache else None
    cached: Optional[Dict[int, List[Detection]]] = None
    if cache is not None and not args.force_redetect:
        payload = cache.load(args.video, pose_path, args.weights)
        if payload is not None:
            cached = payload["detections_by_frame"]

    detector: Optional[GroundPlaneDetector] = None
    if cached is None:
        detector = GroundPlaneDetector(
            weights_path=args.weights,
            intrinsics=intrinsics,
            dist_coeffs=dist_coeffs,
            z_ground=args.z_ground,
            conf_threshold=args.conf,
            device=args.device,
            max_distance_m=args.max_distance,
            undistort=not args.no_undistort,
        )

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width, height = video_shape
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            cap.release()
            raise SystemExit(f"Could not create output video: {args.output}")

    logger.info("Video: %dx%d @ %.2f fps, %d frames", width, height, fps, total_frames)

    new_detections: Dict[int, List[Detection]] = {}
    records: List[dict] = []
    frame_idx = 0
    start = time.time()

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            try:
                extrinsics = pose_provider.get_extrinsics(frame_idx)
            except KeyError:
                logger.warning("No camera pose for frame %d; skipping", frame_idx)
                frame_idx += 1
                continue

            if cached is not None:
                detections = cached.get(frame_idx, [])
            else:
                assert detector is not None
                detections = detector.detect(frame, extrinsics)
                if use_cache:
                    new_detections[frame_idx] = detections

            tracks = tracker.update(detections, 1.0 / fps, extrinsics)

            if args.detections_json is not None:
                records.append(
                    detections_to_json(
                        frame_idx, frame_idx / fps, extrinsics, tracks, detections
                    )
                )

            if writer is not None or args.show:
                canvas = annotate(
                    frame, tracks, detections, extrinsics, frame_idx, total_frames
                )
                if writer is not None:
                    writer.write(canvas)
                if args.show:
                    cv2.imshow("monocular person tracking", canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Interrupted by the user")
                        break

            if frame_idx and frame_idx % 100 == 0:
                elapsed = time.time() - start
                logger.info(
                    "%d/%d frames (%.1f fps) | tracks: %d | detections: %d",
                    frame_idx,
                    total_frames,
                    frame_idx / max(elapsed, 1e-6),
                    len(tracks),
                    len(detections),
                )
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if cache is not None and cached is None and new_detections:
        cache.save(
            args.video,
            pose_path,
            args.weights,
            new_detections,
            metadata={"frames": frame_idx, "fps": fps},
        )

    if args.detections_json is not None:
        args.detections_json.parent.mkdir(parents=True, exist_ok=True)
        args.detections_json.write_text(json.dumps(records, indent=2))
        logger.info("Wrote %d frame records to %s", len(records), args.detections_json)

    elapsed = time.time() - start
    logger.info(
        "Done: %d frames in %.1f s (%.2f fps), %d tracks created.",
        frame_idx,
        elapsed,
        frame_idx / max(elapsed, 1e-6),
        tracker.next_id - 1,
    )
    if args.output is not None:
        logger.info("Annotated video: %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
