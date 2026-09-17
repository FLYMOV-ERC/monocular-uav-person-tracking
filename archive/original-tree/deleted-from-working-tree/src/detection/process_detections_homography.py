#!/usr/bin/env python3
"""
Process YOLO detections with homography-based 3D position calculation
Uses the correct model detections and applies homography method
"""

import json
from pathlib import Path
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / 'core'))
from position_3d_homography import HomographyCalculator, CameraParams, DroneAttitude

def parse_yolo_detections(labels_dir: Path):
    """
    Parse YOLO detection files and organize by frame

    Args:
        labels_dir: Directory containing YOLO label files

    Returns:
        Dictionary mapping frame_id to list of detections
    """
    detections_by_frame = {}

    label_files = sorted(labels_dir.glob('*.txt'))
    print(f"Found {len(label_files)} detection files")

    for label_file in label_files:
        # Extract frame number from filename
        frame_str = label_file.stem.split('_')[-1]
        try:
            frame_id = int(frame_str)
        except:
            continue

        detections = []
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    if class_id == 0:  # Only person class
                        # Convert normalized coords to pixels
                        x_center = float(parts[1]) * 1280
                        y_center = float(parts[2]) * 960
                        width = float(parts[3]) * 1280
                        height = float(parts[4]) * 960
                        confidence = float(parts[5]) if len(parts) > 5 else 1.0

                        # Convert to bbox format [x1, y1, x2, y2]
                        x1 = x_center - width/2
                        y1 = y_center - height/2
                        x2 = x_center + width/2
                        y2 = y_center + height/2

                        detections.append({
                            'bbox': [x1, y1, x2, y2],
                            'confidence': confidence,
                            'class': 'person'
                        })

        if detections:
            detections_by_frame[frame_id] = detections

    return detections_by_frame

def process_detections_with_homography(detections_by_frame: dict,
                                      telemetry_file: str = None,
                                      default_altitude: float = 25.0,
                                      use_synthetic_attitude: bool = True):
    """
    Process detections using homography method for 3D positions

    Args:
        detections_by_frame: Dictionary of detections by frame
        telemetry_file: Path to JSON file with telemetry data
        default_altitude: Default altitude AGL in meters if no telemetry
        use_synthetic_attitude: Use synthetic attitude data for testing

    Returns:
        List of frame data with 3D positions calculated via homography
    """
    # Load telemetry data if available
    telemetry_by_frame = {}
    if telemetry_file and Path(telemetry_file).exists():
        print(f"Loading telemetry from {telemetry_file}")
        with open(telemetry_file, 'r') as f:
            telemetry_data = json.load(f)

        # Create lookup by frame ID
        for entry in telemetry_data:
            if 'frame_id' in entry:
                telemetry_by_frame[entry['frame_id']] = entry
        print(f"Loaded telemetry for {len(telemetry_by_frame)} frames")

    # Initialize homography calculator with calibrated camera params
    camera = CameraParams()
    calc = HomographyCalculator(camera)

    processed_frames = []
    total_detections = 0

    # Process each frame
    for frame_id in sorted(detections_by_frame.keys()):
        detections = detections_by_frame[frame_id]

        # Get telemetry for this frame
        drone_altitude = default_altitude
        roll = 0.0
        pitch = 0.0
        yaw = 0.0

        if frame_id in telemetry_by_frame:
            telemetry = telemetry_by_frame[frame_id]
            # Use actual altitude from telemetry
            if 'altitude_agl' in telemetry['telemetry']:
                drone_altitude = telemetry['telemetry']['altitude_agl']
            # Use actual attitude if available
            if 'roll' in telemetry['telemetry']:
                roll = telemetry['telemetry']['roll']
                pitch = telemetry['telemetry']['pitch']
                yaw = telemetry['telemetry']['yaw']
        elif use_synthetic_attitude:
            # Synthetic attitude for testing (slight variations)
            roll = 0.02 * np.sin(frame_id * 0.01)  # Small roll oscillation
            pitch = -0.05 + 0.01 * np.sin(frame_id * 0.02)  # Slight forward pitch
            yaw = 0.1 * frame_id / 1000.0  # Slow rotation

        # Create drone attitude for this frame
        attitude = DroneAttitude(
            roll=roll,
            pitch=pitch,
            yaw=yaw
        )

        frame_detections = []
        for det in detections:
            bbox = det['bbox']

            # Process detection with homography
            result = calc.calculate_3d_position(
                bbox,
                drone_altitude_agl=drone_altitude,
                attitude=attitude
            )

            if result:
                # Create detection with 3D position from homography
                detection_3d = {
                    'bbox': bbox,
                    'confidence': det['confidence'],
                    'class': det['class'],
                    'position_3d': {
                        'x': float(result.x_east),  # East
                        'y': float(result.y_north),  # North
                        'z': float(result.z_up),  # Up (negative = below drone, ENU frame)
                        'height_agl': float(result.height_agl),  # Height above ground
                        'distance': float(result.horizontal_distance),
                        'method': 'homography'
                    }
                }
                frame_detections.append(detection_3d)
                total_detections += 1

        # Create frame data
        frame_data = {
            'frame_id': frame_id,
            'timestamp': frame_id / 20.0,  # 20 fps
            'drone_state': {
                'altitude_agl': float(drone_altitude),
                'roll': float(roll),
                'pitch': float(pitch),
                'yaw': float(yaw)
            },
            'detections': frame_detections
        }
        processed_frames.append(frame_data)

    print(f"\nProcessed {total_detections} detections across {len(processed_frames)} frames")

    return processed_frames

def main():
    import argparse

    parser = argparse.ArgumentParser(description='Process YOLO detections with homography 3D positioning')
    parser.add_argument('--labels', type=str,
                       default='output_correct_model/detections_correct/labels',
                       help='Directory with YOLO label files from correct model')
    parser.add_argument('--output', type=str,
                       default='output_rosbag_final/detections_homography_3d.json',
                       help='Output JSON file with 3D positions')
    parser.add_argument('--altitude', type=float, default=25.0,
                       help='Default drone altitude AGL in meters')
    parser.add_argument('--telemetry', type=str,
                       default='output_rosbag_final/telemetry_sync.json',
                       help='Path to telemetry JSON file')
    parser.add_argument('--use-synthetic-attitude', action='store_true',
                       help='Use synthetic attitude data instead of real telemetry')

    args = parser.parse_args()

    # Parse YOLO detections from correct model
    print(f"Loading detections from: {args.labels}")
    labels_dir = Path(args.labels)
    if not labels_dir.exists():
        print(f"Error: Labels directory not found: {labels_dir}")
        print("Waiting for YOLO processing to complete...")
        return

    detections_by_frame = parse_yolo_detections(labels_dir)

    if not detections_by_frame:
        print("No detections found. Make sure YOLO processing is complete.")
        return

    # Process with homography method
    print(f"\nProcessing detections with homography method...")

    # Check if telemetry file exists
    telemetry_path = Path(args.telemetry)
    if telemetry_path.exists():
        print(f"Using telemetry from: {args.telemetry}")
    else:
        print(f"Telemetry file not found, using default altitude: {args.altitude}m AGL")

    processed_frames = process_detections_with_homography(
        detections_by_frame,
        telemetry_file=args.telemetry if telemetry_path.exists() else None,
        default_altitude=args.altitude,
        use_synthetic_attitude=args.use_synthetic_attitude
    )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving results to: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(processed_frames, f, indent=2)

    # Print statistics
    total_detections = sum(len(f['detections']) for f in processed_frames)
    frames_with_detections = sum(1 for f in processed_frames if f['detections'])

    print(f"\n=== Statistics ===")
    print(f"Total detections processed: {total_detections}")
    print(f"Frames with detections: {frames_with_detections}/{len(processed_frames)}")

    if total_detections > 0:
        all_distances = []
        for frame in processed_frames:
            for det in frame['detections']:
                if 'position_3d' in det:
                    all_distances.append(det['position_3d']['distance'])

        if all_distances:
            print(f"\nDistance statistics (homography method):")
            print(f"  Min: {min(all_distances):.2f}m")
            print(f"  Max: {max(all_distances):.2f}m")
            print(f"  Avg: {np.mean(all_distances):.2f}m")
            print(f"  Median: {np.median(all_distances):.2f}m")

if __name__ == "__main__":
    main()