#!/usr/bin/env python3
"""
Main pipeline script for processing ROS bag data through detection and visualization
"""

import argparse
import subprocess
import sys
from pathlib import Path
import json
import os

class DetectionPipeline:
    def __init__(self, rosbag_path, output_dir, yolo_model, use_ekf=False, use_sort=False, skip_detection=False, debug_visual=False, tracking_point='center', ignore_attitude=False):
        self.rosbag_path = Path(rosbag_path).absolute()
        self.output_dir = Path(output_dir).absolute()
        self.yolo_model = Path(yolo_model).absolute()
        self.use_ekf = use_ekf
        self.use_sort = use_sort
        self.skip_detection = skip_detection
        self.debug_visual = debug_visual
        self.tracking_point = tracking_point
        self.ignore_attitude = ignore_attitude

        # Get the project root directory
        self.project_root = Path(__file__).parent.absolute()

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Define intermediate paths
        self.video_path = self.output_dir / "extracted_video.mp4"
        self.telemetry_path = self.output_dir / "telemetry.json"
        self.detections_raw_path = self.output_dir / "detections_raw"

        # Use different output names based on tracking method
        if self.use_ekf:
            self.detections_json_path = self.output_dir / "detections_ekf_3d.json"
            self.annotated_video_path = self.output_dir / "annotated_video_ekf.mp4"
            self.map_video_path = self.output_dir / "map_visualization_ekf.mp4"
            self.visualization_3d_path = self.output_dir / "visualization_3d_ekf.mp4"
        elif self.use_sort:
            self.detections_json_path = self.output_dir / "detections_sort_3d.json"
            self.annotated_video_path = self.output_dir / "annotated_video_sort.mp4"
            self.map_video_path = self.output_dir / "map_visualization_sort.mp4"
            self.visualization_3d_path = self.output_dir / "visualization_3d_sort.mp4"
        else:
            self.detections_json_path = self.output_dir / "detections_3d.json"
            self.annotated_video_path = self.output_dir / "annotated_video.mp4"
            self.map_video_path = self.output_dir / "map_visualization.mp4"
            self.visualization_3d_path = self.output_dir / "visualization_3d.mp4"

    def run_command(self, cmd, description, cwd=None, timeout=600):
        """Run a command and handle errors"""
        print(f"\n{'='*60}")
        print(f"Step: {description}")
        print(f"Command: {' '.join(cmd)}")
        print('='*60)

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout)

        except subprocess.TimeoutExpired:
            print(f"Error: {description} timed out after {timeout} seconds")
            sys.exit(1)

        if result.returncode != 0:
            print(f"Error in {description}:")
            print(result.stderr)
            print(result.stdout)
            sys.exit(1)

        print(f"✓ {description} completed successfully")
        if result.stdout:
            print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
        return result

    def extract_from_rosbag(self):
        """Extract video and telemetry from rosbag"""
        # Use venv Python if available
        venv_python = Path("/Users/ericlima/tub/sprind/venv/bin/python3")
        python_cmd = str(venv_python) if venv_python.exists() else sys.executable

        # Extract video
        cmd = [
            python_cmd, str(self.project_root / "src/extraction/extract_rosbag_video_sqlite.py"),
            "--rosbag", str(self.rosbag_path),
            "--output", str(self.video_path),
            "--direct"  # Use direct extraction method that works
        ]
        self.run_command(cmd, "Extract video from rosbag", cwd=self.project_root)

        # Extract telemetry
        cmd = [
            python_cmd, str(self.project_root / "src/extraction/extract_rosbag_telemetry.py"),
            "--bag", str(self.rosbag_path),  # Note: this script uses --bag not --rosbag
            "--output", str(self.telemetry_path)
        ]
        self.run_command(cmd, "Extract telemetry from rosbag", cwd=self.project_root)

    def run_detection(self):
        """Run YOLO detection on extracted video"""
        # Ensure model exists
        if not self.yolo_model.exists():
            print(f"Error: Model not found at {self.yolo_model}")
            sys.exit(1)

        # Use venv YOLO if available, otherwise try system yolo
        yolo_venv = Path("/Users/ericlima/tub/sprind/venv/bin/yolo")
        yolo_cmd = str(yolo_venv) if yolo_venv.exists() else "yolo"

        cmd = [
            yolo_cmd, "detect", "predict",
            f"model={self.yolo_model}",
            f"source={self.video_path}",
            "save=true", "save_txt=true", "save_conf=true",
            "conf=0.1",
            f"project={self.output_dir}",
            "name=detections_raw",
            "exist_ok=true"
        ]
        self.run_command(cmd, "Run YOLO detection", timeout=1200)  # 20 minutes for YOLO

    def process_detections_3d(self):
        """Process detections to 3D positions using homography, EKF, or SORT"""
        labels_dir = self.detections_raw_path / "labels"

        if not labels_dir.exists():
            print(f"Error: Labels directory not found at {labels_dir}")
            sys.exit(1)

        # Use venv Python if available
        venv_python = Path("/Users/ericlima/tub/sprind/venv/bin/python3")
        python_cmd = str(venv_python) if venv_python.exists() else sys.executable

        if self.use_ekf:
            # Use EKF tracking for temporal consistency
            cmd = [
                python_cmd, str(self.project_root / "src/detection/process_detections_ekf.py"),
                "--labels", str(labels_dir),
                "--output", str(self.detections_json_path),
                "--telemetry", str(self.telemetry_path),
                "--fps", "20.0"
            ]
            self.run_command(cmd, "Process detections with EKF tracking", cwd=self.project_root)
        elif self.use_sort:
            # Use SORT tracking algorithm
            cmd = [
                python_cmd, str(self.project_root / "src/detection/process_detections_sort.py"),
                "--labels", str(labels_dir),
                "--output", str(self.detections_json_path),
                "--telemetry", str(self.telemetry_path),
                "--max-age", "30",  # Keep tracks for up to 30 frames without detection (1.5 seconds)
                "--min-hits", "3",  # Require 3 consecutive detections to confirm track (prevents rapid ID changes)
                "--iou-threshold", "0.2",  # SORT IoU threshold for track-detection association
                "--nms-threshold", "0.45",  # NMS threshold (improved from 0.2)
                "--match-distance", "1.5",  # Max distance to match track to YOLO detection
                "--tracking-point", self.tracking_point  # Point to track: center or bottom
            ]
            if self.debug_visual:
                cmd.append("--debug-visual")
            if self.ignore_attitude:
                cmd.append("--ignore-attitude")
            self.run_command(cmd, "Process detections with SORT tracking", cwd=self.project_root)
        else:
            # Use standard homography method
            cmd = [
                python_cmd, str(self.project_root / "src/detection/process_detections_homography.py"),
                "--labels", str(labels_dir),
                "--output", str(self.detections_json_path),
                "--telemetry", str(self.telemetry_path)
            ]
            self.run_command(cmd, "Process detections to 3D positions", cwd=self.project_root)

    def generate_visualizations(self):
        """Generate all visualization videos"""
        # Use venv Python if available
        venv_python = Path("/Users/ericlima/tub/sprind/venv/bin/python3")
        python_cmd = str(venv_python) if venv_python.exists() else sys.executable

        # Annotated video with detections
        cmd = [
            python_cmd, str(self.project_root / "src/visualization/generate_detection_videos.py"),
            "--video", str(self.video_path),
            "--detections", str(self.detections_json_path),
            "--output-annotated", str(self.annotated_video_path),
            "--output-map", str(self.map_video_path)
        ]
        if self.debug_visual:
            cmd.append("--debug-mode")
        self.run_command(cmd, "Generate annotated and map videos", cwd=self.project_root, timeout=900)  # 15 minutes for video generation

        # 3D visualization
        cmd = [
            python_cmd, str(self.project_root / "src/visualization/generate_3d_visualization.py"),
            "--detections", str(self.detections_json_path),
            "--output", str(self.visualization_3d_path)
        ]
        self.run_command(cmd, "Generate 3D visualization", cwd=self.project_root, timeout=600)

    def print_summary(self):
        """Print summary of results"""
        print(f"\n{'='*60}")
        print("PIPELINE COMPLETE")
        print('='*60)

        # Load detection statistics
        if self.detections_json_path.exists():
            with open(self.detections_json_path, 'r') as f:
                detections = json.load(f)

            total_detections = sum(len(frame.get('detections', [])) for frame in detections)
            frames_with_detections = sum(1 for frame in detections if frame.get('detections'))

            print(f"\nDetection Statistics:")
            print(f"  Total detections: {total_detections}")
            print(f"  Frames with detections: {frames_with_detections}/{len(detections)}")

        print(f"\nOutput Files:")
        print(f"  Video: {self.video_path}")
        print(f"  Telemetry: {self.telemetry_path}")
        print(f"  Detections: {self.detections_json_path}")
        print(f"  Annotated Video: {self.annotated_video_path}")
        print(f"  Map Visualization: {self.map_video_path}")
        print(f"  3D Visualization: {self.visualization_3d_path}")

    def run(self):
        """Run the complete pipeline"""
        print(f"Starting detection pipeline...")
        print(f"  Rosbag: {self.rosbag_path}")
        print(f"  Model: {self.yolo_model}")
        print(f"  Output: {self.output_dir}")

        tracking_method = 'Homography only'
        if self.use_ekf:
            tracking_method = 'EKF'
        elif self.use_sort:
            tracking_method = 'SORT'
        print(f"  Tracking: {tracking_method}")

        # Run pipeline steps
        self.extract_from_rosbag()

        if self.skip_detection:
            # Verify that detections exist
            labels_dir = self.detections_raw_path / "labels"
            if not labels_dir.exists() or not list(labels_dir.glob("*.txt")):
                print(f"\n{'='*60}")
                print(f"ERROR: --skip-detection was specified but no detections found!")
                print(f"Expected detections at: {labels_dir}")
                print(f"Please run detection first or remove --skip-detection flag")
                print('='*60)
                sys.exit(1)

            print(f"\n{'='*60}")
            print(f"SKIPPING DETECTION (using existing detections)")
            print(f"Detections directory: {labels_dir}")
            label_count = len(list(labels_dir.glob("*.txt")))
            print(f"Found {label_count} detection files")
            print('='*60)
        else:
            self.run_detection()

        self.process_detections_3d()
        self.generate_visualizations()
        self.print_summary()


def main():
    parser = argparse.ArgumentParser(description='Run complete detection pipeline')
    parser.add_argument('--rosbag', type=str, required=True,
                       help='Path to ROS bag file or directory')
    parser.add_argument('--model', type=str,
                       default='data/models/model_- 19 september 2025 21_03.pt',
                       help='Path to YOLO model')
    parser.add_argument('--output', type=str, default='outputs/pipeline_run',
                       help='Output directory for results')
    parser.add_argument('--skip-detection', action='store_true',
                       help='Skip YOLO detection step and use existing detections from output/detections_raw/labels')
    parser.add_argument('--debug-visual', action='store_true',
                       help='Enable debug visual mode: show raw detections, NMS filtering, predictions, and associations')
    parser.add_argument('--tracking-point', type=str,
                       choices=['center', 'bottom'], default='center',
                       help='Point to track: center (bbox center, default) or bottom (feet/ground contact)')
    parser.add_argument('--ignore-attitude', action='store_true',
                       help='Ignore drone attitude (assume level flight). Use when orientation is relative to starting frame, not absolute ENU.')

    # Tracking method options (mutually exclusive)
    tracking_group = parser.add_mutually_exclusive_group()
    tracking_group.add_argument('--use-ekf', action='store_true',
                               help='Use EKF tracking for temporal consistency')
    tracking_group.add_argument('--use-sort', action='store_true',
                               help='Use SORT tracking algorithm')

    args = parser.parse_args()

    # Handle relative paths for model
    model_path = Path(args.model)
    if not model_path.is_absolute():
        # Check if it's relative to project root
        project_root = Path(__file__).parent.absolute()
        if (project_root / model_path).exists():
            model_path = project_root / model_path
        elif not model_path.exists():
            print(f"Error: Model file not found: {args.model}")
            print(f"Searched in: {model_path.absolute()}")
            print(f"Also tried: {project_root / model_path}")
            sys.exit(1)

    # Create and run pipeline
    pipeline = DetectionPipeline(args.rosbag, args.output, model_path,
                                use_ekf=args.use_ekf, use_sort=args.use_sort,
                                skip_detection=args.skip_detection,
                                debug_visual=args.debug_visual,
                                tracking_point=args.tracking_point,
                                ignore_attitude=args.ignore_attitude)
    pipeline.run()


if __name__ == "__main__":
    main()