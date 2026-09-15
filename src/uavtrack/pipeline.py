"""Single-target tracking pipeline: detector -> geometry -> EKF -> CSV + overlay.

This is the smallest object that wires the whole chain of Figure 6.1 together
for one target, and it is the one to read first.  Per frame it

1. obtains a foot-pixel measurement (YOLO, or replayed from a metadata JSONL),
2. asks a *pose provider* for the camera extrinsics at that frame,
3. predicts and updates the ground-plane EKF,
4. reprojects the estimate for an overlay and writes a CSV row with the state,
   its covariance diagonal and the innovation diagnostics.

The pose provider is injected, so the same pipeline serves the fixed-camera
recordings (:class:`~uavtrack.static_extrinsics.StaticExtrinsicsProvider`) and
the flights (:class:`~uavtrack.telemetry.TelemetryPoseProvider`).  For the
multi-target case use :mod:`uavtrack.sort` instead.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Tuple

import cv2
import numpy as np

from .detector import Measurement, MetadataMeasurementProvider, YOLODetector
from .ekf import EKFConfig, EKFTracker
from .geometry import CameraIntrinsics, Extrinsics, project_point

logger = logging.getLogger(__name__)


class PoseProvider(Protocol):
    """Anything that can hand back camera extrinsics for a frame index."""

    def get_extrinsics(self, frame_idx: int) -> Extrinsics: ...


@dataclass
class PipelineConfig:
    video_path: Path
    metadata_path: Path
    output_dir: Path
    intrinsics: CameraIntrinsics
    pose_provider: PoseProvider
    ekf_config: EKFConfig
    skip_detection: bool = True
    debug_visual: bool = False
    detector_weights: Optional[Path] = None
    detector_device: str = "cpu"
    detector_conf: float = 0.05
    detector_top_cutoff: float = 0.0
    max_frames: Optional[int] = None


class TrackingPipeline:
    """Run the monocular tracking chain over a video and write the outputs."""

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.metadata = MetadataMeasurementProvider(config.metadata_path)
        self.tracker = EKFTracker(config.intrinsics, config.ekf_config)
        self.detector: Optional[YOLODetector] = None
        if not config.skip_detection:
            if config.detector_weights is None:
                raise ValueError(
                    "YOLO weights must be provided when detection is enabled."
                )
            self.detector = YOLODetector(
                config.detector_weights,
                device=config.detector_device,
                conf=config.detector_conf,
                top_cutoff_ratio=config.detector_top_cutoff,
            )
            logger.info(
                "YOLO detection enabled with weights=%s device=%s conf=%.2f",
                config.detector_weights,
                config.detector_device,
                config.detector_conf,
            )
        else:
            logger.info("Metadata-only measurements (--skip-detection) enabled.")

    def run(self) -> Tuple[Path, Path]:
        """Process the video; returns ``(annotated_video, states_csv)`` paths."""
        video_path = Path(self.cfg.video_path)
        output_dir = Path(self.cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        states_path = output_dir / "states.csv"
        video_out_path = output_dir / "video_tracked.mp4"

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        default_dt = 1.0 / max(fps, 1e-6)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (width, height))
        if not video_writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video writer at {video_out_path}")
        logger.info(
            "Starting pipeline: frames=%dx%d @ %.2f fps, output=%s",
            width,
            height,
            fps,
            output_dir,
        )

        try:
            with states_path.open("w", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(
                    [
                        "frame",
                        "time_s",
                        "X",
                        "Y",
                        "Vx",
                        "Vy",
                        "Pxx",
                        "Pyy",
                        "Pvxvx",
                        "Pvyvy",
                        "nis",
                    ]
                )
                self._process_stream(cap, video_writer, writer, default_dt)
        finally:
            cap.release()
            video_writer.release()
        return video_out_path, states_path

    def _process_stream(
        self,
        cap: "cv2.VideoCapture",
        writer: "cv2.VideoWriter",
        csv_writer,
        default_dt: float,
    ) -> None:
        frame_idx = 0
        prev_time: Optional[float] = None
        base_time: Optional[float] = None
        intr = self.cfg.intrinsics
        while True:
            if self.cfg.max_frames is not None and frame_idx >= self.cfg.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            try:
                extr = self.cfg.pose_provider.get_extrinsics(frame_idx)
            except KeyError:
                logger.warning("No camera pose for frame %d; skipping", frame_idx)
                frame_idx += 1
                continue

            measurement = self._obtain_measurement(frame_idx, frame)
            ts_absolute = self.metadata.get_timestamp(frame_idx)
            if ts_absolute is not None:
                if base_time is None:
                    base_time = ts_absolute
                rel_time = ts_absolute - base_time
            else:
                rel_time = frame_idx * default_dt
            dt = default_dt if prev_time is None else max(rel_time - prev_time, 1e-6)
            prev_time = rel_time

            if self.tracker.initialized:
                self.tracker.predict(dt)
            self._ingest_measurement(measurement, extr)

            estimate_pixel = None
            if self.tracker.initialized:
                proj = project_point(self.tracker.position_3d(), intr, extr)
                if proj is not None:
                    estimate_pixel = (proj[0], proj[1])

            overlay = self._draw_overlay(frame, measurement, estimate_pixel)
            debug_text = (
                f"dt={dt:.3f}s  X={self.tracker.state[0]:.2f}  "
                f"Y={self.tracker.state[1]:.2f}"
            )
            cv2.putText(
                overlay,
                debug_text,
                (24, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if self.cfg.debug_visual:
                self._draw_debug_info(overlay, dt)
            writer.write(overlay)
            self._write_state_row(csv_writer, frame_idx, rel_time)
            logger.debug(
                "Frame %d: t=%.3fs dt=%.3fs measurement=%s initialized=%s",
                frame_idx,
                rel_time,
                dt,
                "yes" if measurement and measurement.feet else "no",
                self.tracker.initialized,
            )
            frame_idx += 1

    def _obtain_measurement(
        self, frame_idx: int, frame: np.ndarray
    ) -> Optional[Measurement]:
        if self.cfg.skip_detection:
            measurement = self.metadata.get_measurement(frame_idx)
            if measurement is None and frame_idx == 0:
                logger.warning(
                    "Metadata contains no detections; the tracker will wait for "
                    "measurements."
                )
            return measurement
        if self.detector is None:
            raise RuntimeError("Detector not initialized")
        return self.detector.detect(frame, frame_idx)

    def _ingest_measurement(
        self, measurement: Optional[Measurement], extr: Extrinsics
    ) -> None:
        if measurement is None or measurement.feet is None:
            return
        if not self.tracker.initialized:
            if not self.tracker.reset(measurement.feet, extr):
                logger.debug("Reset skipped: ray/ground intersection failed.")
            return
        if not self.tracker.update(measurement.feet, extr):
            logger.debug("Update skipped for measurement %s", measurement.feet)

    def _draw_overlay(
        self,
        frame: np.ndarray,
        measurement: Optional[Measurement],
        estimate_pixel: Optional[Tuple[float, float]],
    ) -> np.ndarray:
        overlay = frame.copy()
        if measurement and measurement.bbox:
            x1, y1, x2, y2 = map(int, measurement.bbox)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 128, 255), 2)
        if measurement and measurement.feet:
            u, v = map(int, measurement.feet)
            cv2.circle(overlay, (u, v), 6, (0, 255, 0), -1)
        if estimate_pixel is not None:
            u_est, v_est = map(int, estimate_pixel)
            cv2.circle(overlay, (u_est, v_est), 6, (0, 0, 255), -1)
            vel = math.hypot(self.tracker.state[2], self.tracker.state[3])
            text = (
                f"X={self.tracker.state[0]:.2f}m "
                f"Y={self.tracker.state[1]:.2f}m "
                f"Z={self.cfg.ekf_config.z_ground:.2f}m "
                f"|V|={vel:.2f}m/s"
            )
            cv2.putText(
                overlay,
                text,
                (24, overlay.shape[0] - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return overlay

    def _draw_debug_info(self, frame: np.ndarray, dt: float) -> None:
        debug = self.tracker.last_debug
        if not debug:
            return
        lines = [
            f"dt={dt:.3f}s",
            f"depth={debug.get('depth', float('nan')):.2f} m",
            f"|nu|={debug.get('innovation_norm', float('nan')):.2f}",
            f"nu_u={debug.get('innovation_u', float('nan')):.2f}",
            f"nu_v={debug.get('innovation_v', float('nan')):.2f}",
            f"logdetS={debug.get('logdet_S', float('nan')):.2f}",
            f"NIS={debug.get('nis', float('nan')):.3g}",
        ]
        for i, text in enumerate(lines):
            cv2.putText(
                frame,
                text,
                (24, 64 + 24 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (50, 240, 50),
                2,
                cv2.LINE_AA,
            )

    def _write_state_row(self, csv_writer, frame_idx: int, time_s: float) -> None:
        if self.tracker.initialized:
            diag = np.diag(self.tracker.covariance)
            nis = self.tracker.last_debug.get("nis", float("nan"))
            row = [
                frame_idx,
                f"{time_s:.6f}",
                f"{self.tracker.state[0]:.6f}",
                f"{self.tracker.state[1]:.6f}",
                f"{self.tracker.state[2]:.6f}",
                f"{self.tracker.state[3]:.6f}",
                f"{diag[0]:.6f}",
                f"{diag[1]:.6f}",
                f"{diag[2]:.6f}",
                f"{diag[3]:.6f}",
                f"{nis:.6g}",
            ]
        else:
            row = [frame_idx, f"{time_s:.6f}"] + ["nan"] * 9
        csv_writer.writerow(row)
