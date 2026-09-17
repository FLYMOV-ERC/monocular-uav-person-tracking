#!/usr/bin/env python3
"""
Pipeline variant for processing external MP4 video alongside telemetry
extracted from the new KISS rosbag topics.

Compared to the default pipeline this script:
  * Reuses a prerecorded MP4 stream instead of extracting frames from the bag
  * Runs the dedicated telemetry extractor that understands `/fmu/out/distance_sensor`
    and `/kiss/aspnpvt`
  * Accepts an optional JSON file with frame timestamps captured during RTSP recording
"""

import argparse
import shutil
import sys
from pathlib import Path

from run_pipeline import DetectionPipeline  # Reuse core pipeline logic


class ExternalVideoPipeline(DetectionPipeline):
    def __init__(self, rosbag_path, video_path, timestamps_path, output_dir,
                 yolo_model, use_ekf=False, use_sort=False, skip_detection=False, debug_visual=False, tracking_point='center'):
        super().__init__(rosbag_path, output_dir, yolo_model, use_ekf=use_ekf, use_sort=use_sort,
                         skip_detection=skip_detection, debug_visual=debug_visual, tracking_point=tracking_point)

        self.source_video = Path(video_path).absolute()
        if not self.source_video.exists():
            raise FileNotFoundError(f"Video file not found: {self.source_video}")

        self.timestamps_path = Path(timestamps_path).absolute() if timestamps_path else None

    def extract_from_rosbag(self):
        """Prepare external video and extract telemetry from rosbag."""
        # Copy video into output directory so downstream steps use a stable path
        if self.source_video.resolve() != self.video_path.resolve():
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"\nCopying video to working path: {self.video_path}")
            shutil.copy2(self.source_video, self.video_path)
        else:
            print(f"\nUsing video already located at: {self.video_path}")

        # Use venv Python if available for telemetry extraction
        venv_python = Path("/Users/ericlima/tub/sprind/venv/bin/python3")
        python_cmd = str(venv_python) if venv_python.exists() else sys.executable

        telemetry_script = self.project_root / "src/extraction/extract_rosbag_telemetry_kiss.py"
        cmd = [
            python_cmd,
            str(telemetry_script),
            "--bag", str(self.rosbag_path),
            "--output", str(self.telemetry_path),
        ]
        if self.timestamps_path:
            cmd += ["--timestamps", str(self.timestamps_path)]

        self.run_command(cmd, "Extract telemetry (KISS setup)", cwd=self.project_root)


def main():
    parser = argparse.ArgumentParser(
        description="Run detection pipeline with external video and KISS telemetry")
    parser.add_argument("--rosbag", required=True,
                        help="Path to ROS bag file or directory (telemetry only)")
    parser.add_argument("--video", required=True,
                        help="Path to the MP4 video captured from RTSP stream")
    parser.add_argument("--timestamps",
                        help="Path to JSON file containing frame timestamps")
    parser.add_argument("--model", type=str,
                        default="data/models/model_- 19 september 2025 21_03.pt",
                        help="Path to YOLO model")
    parser.add_argument("--output", type=str, default="outputs/pipeline_external",
                        help="Output directory for results")
    parser.add_argument("--skip-detection", action="store_true",
                        help="Skip YOLO detection step and use existing detections from output/detections_raw/labels")
    parser.add_argument("--debug-visual", action="store_true",
                        help="Enable debug visual mode: show raw detections, NMS filtering, predictions, and associations")
    parser.add_argument("--tracking-point", type=str,
                        choices=['center', 'bottom'], default='center',
                        help="Point to track: center (bbox center, default) or bottom (feet/ground contact)")

    tracking_group = parser.add_mutually_exclusive_group()
    tracking_group.add_argument("--use-ekf", action="store_true",
                                help="Use EKF tracking for temporal consistency")
    tracking_group.add_argument("--use-sort", action="store_true",
                                help="Use SORT tracking algorithm")

    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        project_root = Path(__file__).parent.absolute()
        candidate = project_root / model_path
        if candidate.exists():
            model_path = candidate
        elif not model_path.exists():
            parser.error(f"Model file not found: {args.model}")

    pipeline = ExternalVideoPipeline(
        rosbag_path=args.rosbag,
        video_path=args.video,
        timestamps_path=args.timestamps,
        output_dir=args.output,
        yolo_model=model_path,
        use_ekf=args.use_ekf,
        use_sort=args.use_sort,
        skip_detection=args.skip_detection,
        debug_visual=args.debug_visual,
        tracking_point=args.tracking_point,
    )
    pipeline.run()


if __name__ == "__main__":
    main()

