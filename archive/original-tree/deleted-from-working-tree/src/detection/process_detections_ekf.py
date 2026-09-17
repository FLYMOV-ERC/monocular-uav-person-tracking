#!/usr/bin/env python3
"""
Process YOLO detections with EKF tracking for temporal consistency
Integrates homography-based 3D position with Kalman filtering
"""

import json
from pathlib import Path
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'tracker'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'core'))

from multi_object_tracker import MultiObjectTracker, TrackingParams
from ekf_tracker import EKFParams, DroneAttitude
from position_3d_homography import CameraParams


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


def process_detections_with_ekf(detections_by_frame: dict,
                               telemetry_file: str = None,
                               default_altitude: float = 25.0,
                               fps: float = 20.0):
    """
    Process detections using EKF tracking for temporal consistency

    Args:
        detections_by_frame: Dictionary of detections by frame
        telemetry_file: Path to JSON file with telemetry data
        default_altitude: Default altitude AGL in meters if no telemetry
        fps: Video frame rate for computing dt

    Returns:
        List of frame data with tracked 3D positions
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

    # Initialize camera parameters with calibrated values
    camera_params = CameraParams()

    # Initialize EKF parameters
    ekf_params = EKFParams(
        sigma_acc=0.5,  # m/s^2 - acceleration noise
        sigma_pixel=5.0,  # pixels - measurement noise
        object_height=0.85,  # meters - person center height
        initial_position_sigma=2.0,  # meters
        initial_velocity_sigma=1.0  # m/s
    )

    # Initialize tracking parameters
    tracking_params = TrackingParams(
        max_association_distance=300.0,  # pixels - very permissive for association
        min_hits_to_confirm=1,  # Confirm immediately after first detection
        max_age_to_delete=20,  # Keep tracks longer
        min_confidence_to_report=0.05,  # Very low threshold to report all tracks
        ekf_params=ekf_params
    )

    # Initialize multi-object tracker
    tracker = MultiObjectTracker(
        params=tracking_params,
        camera_params=camera_params
    )

    processed_frames = []
    dt = 1.0 / fps  # Time step between frames

    # Get all frame IDs and ensure continuous processing
    all_frame_ids = sorted(detections_by_frame.keys())
    if all_frame_ids:
        min_frame = min(all_frame_ids)
        max_frame = max(all_frame_ids)
    else:
        return processed_frames

    print(f"Processing frames {min_frame} to {max_frame}")
    total_tracks = 0
    active_tracks_count = []

    # Process each frame sequentially
    for frame_id in range(min_frame, max_frame + 1):
        # Get detections for this frame (might be empty)
        frame_detections = detections_by_frame.get(frame_id, [])

        if frame_id % 20 == 0 or frame_detections:  # Log every 20 frames or when detections present
            print(f"Frame {frame_id}: {len(frame_detections)} raw detections")

        # Extract bboxes and confidences
        bboxes = [det['bbox'] for det in frame_detections]
        confidences = [det['confidence'] for det in frame_detections]

        # Get telemetry for this frame
        drone_altitude = default_altitude
        attitude = None

        if frame_id in telemetry_by_frame:
            telemetry = telemetry_by_frame[frame_id]
            # Use actual altitude from telemetry
            if 'altitude_agl' in telemetry.get('telemetry', {}):
                tel_altitude = telemetry['telemetry']['altitude_agl']
                # Sanity check: drone should be at least 5m above ground for normal operations
                if tel_altitude > 5.0:
                    drone_altitude = tel_altitude
                else:
                    # Telemetry altitude is unrealistically low, use default
                    if frame_id % 50 == 0:  # Log occasionally
                        print(f"  Warning: telemetry altitude {tel_altitude:.2f}m too low, using default {default_altitude}m")
            # Use actual attitude if available
            if all(k in telemetry.get('telemetry', {}) for k in ['roll', 'pitch', 'yaw']):
                attitude = DroneAttitude(
                    roll=telemetry['telemetry']['roll'],
                    pitch=telemetry['telemetry']['pitch'],
                    yaw=telemetry['telemetry']['yaw']
                )

        # Update tracker
        tracks = tracker.update(
            detections=bboxes,
            confidences=confidences,
            drone_altitude=drone_altitude,
            dt=dt,
            attitude=attitude
        )

        # Store active tracks count for statistics
        active_tracks_count.append(len(tracks))

        # Debug logging
        if frame_detections or len(tracks) > 0:
            print(f"  -> Tracker reports {len(tracks)} active tracks")
            print(f"  -> Total tracks created: {tracker.next_track_id}")
        if len(tracks) > total_tracks:
            total_tracks = len(tracks)

        # Convert tracks to detection format
        tracked_detections = []
        for track_state in tracks:
            # Find corresponding detection if this is a new update
            bbox = None
            det_confidence = track_state['confidence']

            # Try to find the detection that was associated with this track
            # This is approximate - ideally we'd return this from the tracker
            best_dist = float('inf')
            for det in frame_detections:
                det_center = np.array([
                    (det['bbox'][0] + det['bbox'][2]) / 2,
                    (det['bbox'][1] + det['bbox'][3]) / 2
                ])
                # Project track position to image (would need drone params)
                # For now, just use the detection bbox if available
                if bbox is None:
                    bbox = det['bbox']
                    det_confidence = det['confidence']

            if bbox is None:
                # Track without current detection - predict bbox from state
                # This would require projecting the 3D position back to image
                # For now, create a dummy bbox
                bbox = [0, 0, 100, 100]  # Placeholder

            detection_3d = {
                'track_id': track_state['track_id'],
                'bbox': bbox,
                'confidence': det_confidence,
                'class': 'person',
                'position_3d': {
                    'x': track_state['position']['x'],  # East
                    'y': track_state['position']['y'],  # North
                    'z': track_state['position']['z'],  # Down
                    'height_agl': -track_state['position']['z'],  # Height above ground
                    'distance': np.sqrt(
                        track_state['position']['x']**2 +
                        track_state['position']['y']**2
                    ),
                    'method': 'ekf_homography'
                },
                'velocity': {
                    'vx': track_state['velocity']['vx'],
                    'vy': track_state['velocity']['vy'],
                    'speed': np.sqrt(
                        track_state['velocity']['vx']**2 +
                        track_state['velocity']['vy']**2
                    )
                },
                'uncertainty': {
                    'position_x_std': track_state['covariance']['position_x'],
                    'position_y_std': track_state['covariance']['position_y'],
                    'velocity_x_std': track_state['covariance']['velocity_x'],
                    'velocity_y_std': track_state['covariance']['velocity_y']
                },
                'track_info': {
                    'age': track_state['age'],
                    'hits': track_state['hits'],
                    'confidence': track_state['confidence']
                }
            }
            tracked_detections.append(detection_3d)

        # Create frame data
        frame_data = {
            'frame_id': frame_id,
            'timestamp': frame_id / fps,
            'drone_state': {
                'altitude_agl': float(drone_altitude)
            },
            'detections': tracked_detections,
            'num_active_tracks': len(tracks),
            'num_raw_detections': len(frame_detections)
        }

        # Add attitude if available
        if attitude:
            frame_data['drone_state'].update({
                'roll': float(attitude.roll),
                'pitch': float(attitude.pitch),
                'yaw': float(attitude.yaw)
            })

        processed_frames.append(frame_data)

    # Print statistics
    print(f"\n=== EKF Tracking Statistics ===")
    print(f"Total frames processed: {len(processed_frames)}")
    print(f"Total unique tracks: {tracker.next_track_id}")
    print(f"Maximum simultaneous tracks: {total_tracks}")
    if active_tracks_count:
        print(f"Average active tracks per frame: {np.mean(active_tracks_count):.2f}")

    return processed_frames


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Process YOLO detections with EKF tracking')
    parser.add_argument('--labels', type=str,
                       default='output_correct_model/detections_correct/labels',
                       help='Directory with YOLO label files')
    parser.add_argument('--output', type=str,
                       default='output_rosbag_final/detections_ekf_3d.json',
                       help='Output JSON file with tracked 3D positions')
    parser.add_argument('--altitude', type=float, default=25.0,
                       help='Default drone altitude AGL in meters')
    parser.add_argument('--telemetry', type=str,
                       default='output_rosbag_final/telemetry_sync.json',
                       help='Path to telemetry JSON file')
    parser.add_argument('--fps', type=float, default=20.0,
                       help='Video frame rate')

    args = parser.parse_args()

    # Parse YOLO detections
    print(f"Loading detections from: {args.labels}")
    labels_dir = Path(args.labels)
    if not labels_dir.exists():
        print(f"Error: Labels directory not found: {labels_dir}")
        return

    detections_by_frame = parse_yolo_detections(labels_dir)

    if not detections_by_frame:
        print("No detections found.")
        return

    # Process with EKF tracking
    print(f"\nProcessing detections with EKF tracking...")

    # Check if telemetry file exists
    telemetry_path = Path(args.telemetry) if args.telemetry else None

    processed_frames = process_detections_with_ekf(
        detections_by_frame,
        telemetry_file=str(telemetry_path) if telemetry_path and telemetry_path.exists() else None,
        default_altitude=args.altitude,
        fps=args.fps
    )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving results to: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(processed_frames, f, indent=2)

    # Print final statistics
    total_detections = sum(len(f['detections']) for f in processed_frames)
    frames_with_detections = sum(1 for f in processed_frames if f['detections'])

    print(f"\n=== Final Statistics ===")
    print(f"Total tracked detections: {total_detections}")
    print(f"Frames with active tracks: {frames_with_detections}/{len(processed_frames)}")

    if total_detections > 0:
        all_distances = []
        all_speeds = []
        for frame in processed_frames:
            for det in frame['detections']:
                if 'position_3d' in det:
                    all_distances.append(det['position_3d']['distance'])
                if 'velocity' in det:
                    all_speeds.append(det['velocity']['speed'])

        if all_distances:
            print(f"\nDistance statistics:")
            print(f"  Min: {min(all_distances):.2f}m")
            print(f"  Max: {max(all_distances):.2f}m")
            print(f"  Avg: {np.mean(all_distances):.2f}m")
            print(f"  Median: {np.median(all_distances):.2f}m")

        if all_speeds:
            print(f"\nVelocity statistics:")
            print(f"  Min speed: {min(all_speeds):.2f} m/s")
            print(f"  Max speed: {max(all_speeds):.2f} m/s")
            print(f"  Avg speed: {np.mean(all_speeds):.2f} m/s")


if __name__ == "__main__":
    main()