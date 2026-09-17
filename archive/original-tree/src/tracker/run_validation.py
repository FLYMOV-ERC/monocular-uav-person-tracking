#!/usr/bin/env python3
"""
Run complete validation pipeline for tracking results against GPS ground truth
"""

import numpy as np
import json
from pathlib import Path
import argparse
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from tracking_validator import TrackingValidator
from validation_visualizer import ValidationVisualizer
from gps_processor import GPSProcessor
from time_synchronizer import TimeSynchronizer


def load_frame_timestamps(metadata_path):
    """Load frame timestamps from metadata.jsonl"""
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    return np.array(timestamps)


def run_validation(drone='blue', tracking_results_path=None, output_dir='output/validation'):
    """
    Run complete validation pipeline

    Args:
        drone: Which drone to validate ('blue' or 'white')
        tracking_results_path: Path to tracking results NPZ file
        output_dir: Directory for output files
    """

    print("="*60)
    print(f"TRACKING VALIDATION PIPELINE - {drone.upper()} DRONE")
    print("="*60)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set paths based on drone
    if drone == 'blue':
        metadata_path = "data/multi-view-dataset/data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"
        video_path = "data/multi-view-dataset/data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
    else:
        metadata_path = "data/multi-view-dataset/data_white_drone/camera_recordings_stream_white/session_20251217_142844/metadata.jsonl"
        video_path = "data/multi-view-dataset/data_white_drone/camera_recordings_stream_white/session_20251217_142844/stream.mp4"

    # Default tracking results path
    if tracking_results_path is None:
        # Try multiple possible paths
        possible_paths = [
            f"output/tracking_{drone}_drone.npz",
            "output/tracking_results_multi_view.npz",
            f"output/tracking_results_{drone}.npz"
        ]

        for path in possible_paths:
            if Path(path).exists():
                tracking_results_path = path
                break

        if tracking_results_path is None:
            print(f"\n❌ Error: No tracking results found!")
            print(f"Searched for: {possible_paths}")
            print(f"\nPlease run tracking first:")
            print(f"  python3 src/tracker/multi_target_tracking_ulg.py --drone {drone}")
            return

    print(f"\n📁 Input Files:")
    print(f"  Tracking results: {tracking_results_path}")
    print(f"  Metadata: {metadata_path}")
    print(f"  Video: {video_path}")
    print(f"  Output directory: {output_dir}")

    # Load frame timestamps
    print("\n📊 Loading data...")
    try:
        frame_timestamps = load_frame_timestamps(metadata_path)
        print(f"  ✓ Loaded {len(frame_timestamps)} frame timestamps")
    except Exception as e:
        print(f"  ✗ Error loading timestamps: {e}")
        return

    # Initialize validator
    validator = TrackingValidator()

    # Run validation (only Leon has GPS data)
    print("\n🔍 Running validation...")
    metrics = validator.validate_tracking(
        tracking_results_path,
        frame_timestamps,
        person_name='leon'
    )

    if 'error' in metrics:
        print(f"\n❌ Validation failed: {metrics['error']}")
        return

    # Generate report
    print("\n📝 Generating report...")
    report_path = output_dir / "validation_report.txt"
    validator.generate_report(str(report_path))

    # Create visualizations
    print("\n📈 Creating visualizations...")
    visualizer = ValidationVisualizer()

    # Load data for visualization
    gps_processor = GPSProcessor()
    gps_df = gps_processor.load_gps_track('leon')
    gps_df = gps_processor.convert_gps_to_local(gps_df)

    # Get best track
    if validator.tracking_results and metrics['best_track_id'] in validator.tracking_results:
        track_positions = validator.tracking_results[metrics['best_track_id']]

        # 1. Trajectory comparison
        print("  Creating trajectory plot...")
        visualizer.plot_trajectories_2d(
            track_positions,
            gps_df,
            title=f"Tracking vs GPS - {drone.upper()} Drone (Track {metrics['best_track_id']})",
            save_path=str(output_dir / "trajectories.png")
        )

        # 2. Error over time
        print("  Creating error plot...")
        gps_start_utc = gps_processor.get_gps_start_time_utc('leon')
        gps_interp = gps_processor.interpolate_gps_to_timestamps(
            gps_df, frame_timestamps, gps_start_utc
        )

        visualizer.plot_error_over_time(
            track_positions,
            gps_interp,
            frame_timestamps,
            save_path=str(output_dir / "error_over_time.png")
        )

        # 3. Accuracy heatmap
        print("  Creating heatmap...")
        visualizer.plot_accuracy_heatmap(
            track_positions,
            gps_df,
            grid_size=2.0,
            save_path=str(output_dir / "density_heatmap.png")
        )

        # 4. Metrics summary
        print("  Creating metrics summary...")
        visualizer.plot_metrics_summary(
            metrics,
            save_path=str(output_dir / "metrics_summary.png")
        )

        # 5. Optional: Create validation video (slower)
        create_video = input("\n  Create validation video? (y/n): ").strip().lower()
        if create_video == 'y':
            print("  Creating validation video (this may take a while)...")
            visualizer.create_validation_video(
                video_path,
                track_positions,
                gps_interp,
                output_path=str(output_dir / "validation_video.avi")
            )
    else:
        print("  ⚠️ No track data available for visualization")

    # Print summary
    print("\n" + "="*60)
    print("VALIDATION COMPLETE")
    print("="*60)

    if 'tracking_metrics' in metrics:
        tm = metrics['tracking_metrics']
        print(f"\n📊 Key Metrics:")
        print(f"  RMSE: {tm['rmse']:.2f} meters")
        print(f"  MAE: {tm['mae']:.2f} meters")
        print(f"  Matched frames: {tm['matched_percentage']:.1f}%")
        print(f"  Valid comparisons: {tm['valid_comparisons']}")

    print(f"\n📁 Output files saved in: {output_dir}/")
    print("  - validation_report.txt")
    print("  - trajectories.png")
    print("  - error_over_time.png")
    print("  - density_heatmap.png")
    print("  - metrics_summary.png")

    print("\n✅ Validation pipeline completed successfully!")


def main():
    parser = argparse.ArgumentParser(description='Validate tracking results against GPS ground truth')
    parser.add_argument('--drone', type=str, default='blue',
                        choices=['blue', 'white'],
                        help='Which drone to validate')
    parser.add_argument('--tracking-results', type=str, default=None,
                        help='Path to tracking results NPZ file')
    parser.add_argument('--output-dir', type=str, default='output/validation',
                        help='Output directory for validation results')

    args = parser.parse_args()

    try:
        run_validation(
            drone=args.drone,
            tracking_results_path=args.tracking_results,
            output_dir=args.output_dir
        )
    except KeyboardInterrupt:
        print("\n\n⚠️ Validation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during validation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()