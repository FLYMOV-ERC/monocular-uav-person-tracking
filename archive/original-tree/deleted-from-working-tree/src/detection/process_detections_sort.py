#!/usr/bin/env python3
"""
Process YOLO detections with SORT tracking
Applies SORT algorithm for multi-object tracking then calculates 3D positions
"""

import json
from pathlib import Path
import numpy as np
import sys
import os

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'tracker'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'core'))

from sort_multi_tracker import Sort
from position_3d_homography import HomographyCalculator, CameraParams, DroneAttitude


def apply_nms(detections: list, iou_threshold: float = 0.3, debug: bool = False):
    """
    Apply Non-Maximum Suppression to remove duplicate detections

    Args:
        detections: List of detection dicts with 'bbox' and 'confidence'
        iou_threshold: Maximum IoU to consider detections as duplicates (default 0.3)
        debug: Print debug information

    Returns:
        Filtered list of detections
    """
    if len(detections) <= 1:
        return detections

    original_count = len(detections)

    # Sort by confidence (highest first)
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)

    keep = []
    removed_indices = set()

    for i, det1 in enumerate(detections):
        if i in removed_indices:
            continue

        duplicate = False
        bbox1 = det1['bbox']
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])

        # Check against already kept detections
        for j, det2 in enumerate(keep):
            bbox2 = det2['bbox']
            area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])

            # Calculate intersection
            x1 = max(bbox1[0], bbox2[0])
            y1 = max(bbox1[1], bbox2[1])
            x2 = min(bbox1[2], bbox2[2])
            y2 = min(bbox1[3], bbox2[3])

            if x2 > x1 and y2 > y1:
                intersection = (x2 - x1) * (y2 - y1)
                union = area1 + area2 - intersection
                iou = intersection / union if union > 0 else 0

                # Check containment: if bbox1 is mostly inside bbox2
                containment1 = intersection / area1 if area1 > 0 else 0
                containment2 = intersection / area2 if area2 > 0 else 0

                # Remove if: high IoU OR high containment (bbox inside another)
                if iou > iou_threshold or containment1 > 0.8 or containment2 > 0.8:
                    duplicate = True
                    if debug and (containment1 > 0.8 or containment2 > 0.8):
                        print(f"  Removed contained bbox: IoU={iou:.2f}, contain1={containment1:.2f}, contain2={containment2:.2f}")
                    break

        if not duplicate:
            keep.append(det1)

    if debug and original_count > len(keep):
        print(f"  NMS: {original_count} -> {len(keep)} detections (removed {original_count - len(keep)})")

    return keep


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


def process_detections_with_sort(detections_by_frame: dict,
                                telemetry_file: str = None,
                                default_altitude: float = 25.0,
                                max_age: int = 1,
                                min_hits: int = 3,
                                iou_threshold: float = 0.3,
                                nms_threshold: float = 0.45,
                                match_distance: float = 1.5,
                                tracking_point: str = 'center',
                                debug: bool = False,
                                debug_visual: bool = False,
                                ignore_attitude: bool = False):
    """
    Process detections using SORT tracking then calculate 3D positions

    Args:
        detections_by_frame: Dictionary of detections by frame
        telemetry_file: Path to JSON file with telemetry data
        default_altitude: Default altitude AGL in meters if no telemetry
        max_age: SORT parameter - max frames without detection
        min_hits: SORT parameter - min detections to confirm track
        iou_threshold: SORT parameter - min IoU for association
        nms_threshold: NMS IoU threshold (default 0.45)
        match_distance: Max distance in meters to match track to detection (default 1.5m)
        tracking_point: Point to track - 'center' (bbox center) or 'bottom' (feet) (default 'center')
        debug: Print debug statistics
        debug_visual: Save extra data for visual debugging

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

    # Initialize SORT 3D tracker with appropriate parameters
    # Using distance_threshold instead of iou_threshold for 3D tracking
    # Adjusted for realistic 3D conversion error and reduced false positives
    distance_threshold = 4.0  # meters (increased to tolerate 3D conversion error)
    mot_tracker = Sort(
        max_age=max_age,
        min_hits=3,  # Require 3 consecutive detections before confirming track (reduces noise)
        distance_threshold=distance_threshold,
        dt=0.05,  # 20 fps
        sigma_acc=0.5,  # Same as EKF
        sigma_pos=0.8,  # Realistic position measurement noise for 3D conversion (was: 0.3)
        outlier_threshold=5.0  # 5-sigma outlier rejection (was: 3.0)
    )

    # Initialize homography calculator for 3D positions
    camera = CameraParams()
    calc = HomographyCalculator(camera)

    processed_frames = []
    total_tracks = 0

    # Get all frame IDs and ensure continuous processing
    all_frame_ids = sorted(detections_by_frame.keys())
    if all_frame_ids:
        min_frame = min(all_frame_ids)
        max_frame = max(all_frame_ids)
    else:
        return processed_frames

    print(f"\nProcessing frames {min_frame} to {max_frame} with SORT 3D tracking")
    print(f"SORT 3D parameters: max_age={max_age}, min_hits=3 (require 3 detections), distance_threshold={distance_threshold}m")
    print(f"Noise parameters: sigma_pos=0.8m, sigma_acc=0.5m/s², outlier_threshold=5.0σ")
    print(f"Post-processing: NMS threshold={nms_threshold}, match_distance={match_distance}m")
    print(f"Tracking point: {tracking_point.upper()} ({'feet/ground contact' if tracking_point == 'bottom' else 'body center'})")
    if tracking_point == 'bottom':
        print(f"  → Using ground-level homography (h=0.0m) at exact foot pixel")
        print(f"  → Foot pixel: (center_x, bottom_y) where bottom_y = bbox[3]")
    else:
        print(f"  → Using center-height homography (h=0.85m)")
    print(f"Debug visual mode: {'ENABLED' if debug_visual else 'DISABLED'}")

    # Track statistics
    tracks_per_frame = []
    unique_tracks = set()

    # Filtering statistics
    stats_raw_detections = 0
    stats_post_nms = 0
    stats_post_3d = 0
    stats_tracks_with_detection = 0
    stats_tracks_prediction_only = 0

    # Process each frame sequentially
    for frame_id in range(min_frame, max_frame + 1):
        # Get detections for this frame (might be empty)
        frame_detections_raw = detections_by_frame.get(frame_id, [])

        # Track statistics
        stats_raw_detections += len(frame_detections_raw)

        # Apply NMS to remove duplicate detections
        frame_detections = frame_detections_raw
        if frame_detections:
            original_count = len(frame_detections)
            frame_detections = apply_nms(frame_detections, iou_threshold=nms_threshold, debug=debug)
            stats_post_nms += len(frame_detections)
            if debug and original_count != len(frame_detections):
                print(f"Frame {frame_id}: NMS reduced {original_count} to {len(frame_detections)} detections")

        # Get telemetry for this frame BEFORE processing detections
        drone_altitude = default_altitude
        roll = 0.0
        pitch = 0.0
        yaw = 0.0
        quaternion = None  # Initialize quaternion variable

        if frame_id in telemetry_by_frame:
            telemetry = telemetry_by_frame[frame_id]
            # Use actual altitude from telemetry
            if 'altitude_agl' in telemetry.get('telemetry', {}):
                alt = telemetry['telemetry']['altitude_agl']
                # Sanity check: altitude should be positive and reasonable
                # Accept anything from 10cm to 200m
                if 0.1 < alt < 200.0:
                    drone_altitude = alt
            # Use quaternion directly if available (better than Euler conversion)
            if not ignore_attitude and 'quaternion' in telemetry.get('telemetry', {}):
                quat = telemetry['telemetry']['quaternion']
                # Quaternion is stored as {x, y, z, w} in telemetry
                # We need (w, x, y, z) for our function
                quaternion = (quat['w'], quat['x'], quat['y'], quat['z'])
            # Fallback to Euler if quaternion not available
            elif not ignore_attitude and 'roll' in telemetry.get('telemetry', {}):
                roll = telemetry['telemetry']['roll']
                pitch = telemetry['telemetry']['pitch']
                yaw = telemetry['telemetry']['yaw']

        # Create drone attitude for this frame
        # Use quaternion directly if available (more accurate than Euler)
        attitude = None
        if not ignore_attitude:
            if quaternion is not None:
                # Use quaternion directly - no Euler conversion needed
                attitude = quaternion  # Will be passed as tuple (w,x,y,z)
            else:
                # Fallback to Euler
                attitude = DroneAttitude(roll=roll, pitch=pitch, yaw=yaw)

        # Convert detections to 3D positions BEFORE tracking
        dets_3d = []
        dets_3d_to_bbox = {}  # Map to store original bbox for each detection

        if frame_detections:
            for idx, det in enumerate(frame_detections):
                bbox = det['bbox']
                confidence = det['confidence']

                # Determine tracking point and homography parameters
                if tracking_point == 'bottom':
                    # Track feet at ground level (h=0)
                    # Extract exact foot pixel: center horizontally, bottom edge vertically
                    foot_x = (bbox[0] + bbox[2]) / 2
                    foot_y = bbox[3]  # Bottom edge of bbox

                    # Create small bbox centered on exact foot point
                    margin = 5  # pixels
                    bbox_for_tracking = [
                        foot_x - margin,
                        foot_y - margin,
                        foot_x + margin,
                        foot_y + margin
                    ]
                    target_height = 0.0  # Ground level

                    # Debug logging for foot tracking
                    if debug and frame_id % 50 == 0 and idx == 0:
                        print(f"  Frame {frame_id}: Foot pixel=({foot_x:.1f}, {foot_y:.1f}), "
                              f"bbox_orig=({bbox[0]:.1f},{bbox[1]:.1f},{bbox[2]:.1f},{bbox[3]:.1f})")
                else:
                    # Track body center (h=0.85m)
                    bbox_for_tracking = bbox
                    target_height = 0.85  # Center of mass height

                # Calculate 3D position using homography
                # Pass quaternion or attitude depending on what we have
                if isinstance(attitude, tuple):
                    # attitude is actually a quaternion (w,x,y,z)
                    result = calc.calculate_3d_position(
                        bbox_for_tracking,
                        drone_altitude_agl=drone_altitude,
                        quaternion=attitude,
                        target_height=target_height
                    )
                else:
                    # attitude is DroneAttitude or None
                    result = calc.calculate_3d_position(
                        bbox_for_tracking,
                        drone_altitude_agl=drone_altitude,
                        attitude=attitude,
                        target_height=target_height
                    )

                if result is not None:
                    # Validate 3D position to filter out bad conversions
                    # Convert attitude to rotation matrix for validation
                    R_wb_validate = None
                    if isinstance(attitude, tuple):
                        # attitude is quaternion (w, x, y, z)
                        qw, qx, qy, qz = attitude
                        R_wb_validate = calc.quaternion_to_rotation_matrix(qw, qx, qy, qz)
                    elif attitude is not None:
                        # attitude is DroneAttitude object
                        R_wb_validate = calc.euler_to_rotation_matrix(attitude.roll, attitude.pitch, attitude.yaw)

                    # Validate the 3D position
                    validation = calc.validate_3d_position(
                        result,
                        drone_altitude_agl=drone_altitude,
                        R_wb=R_wb_validate,
                        max_reprojection_error=30.0  # Allow up to 30px error for noisy detections
                    )

                    # Only accept detections with valid 3D positions
                    if validation['valid']:
                        # Debug logging for 3D conversion results
                        if debug and frame_id % 50 == 0 and idx == 0:
                            print(f"    → 3D position: ({result.x_east:.2f}, {result.y_north:.2f}), "
                                  f"dist={result.horizontal_distance:.2f}m, h={target_height}m")
                            if validation['warnings']:
                                print(f"      Warnings: {', '.join(validation['warnings'])}")

                        # Store 3D position [x_world, y_world, confidence]
                        dets_3d.append([result.x_east, result.y_north, confidence])
                        # Store mapping from detection index to original bbox and 3D result
                        dets_3d_to_bbox[len(dets_3d)-1] = {
                            'bbox': bbox,  # Original bbox (for visualization)
                            'result_3d': result
                        }
                    else:
                        # Invalid 3D position - skip this detection
                        if debug:
                            errors = ', '.join(validation['errors'])
                            print(f"    ✗ Frame {frame_id} det {idx}: Invalid 3D position - {errors}")

        # Track 3D conversion success
        stats_post_3d += len(dets_3d)

        # Convert to numpy array for tracker
        if dets_3d:
            dets_3d = np.array(dets_3d)
        else:
            dets_3d = np.empty((0, 3))

        # Update SORT 3D tracker with 3D positions
        trackers_3d = mot_tracker.update(dets_3d)

        # Debug logging
        if (frame_id % 100 == 0 or len(trackers_3d) > 0) and not debug:
            stats = mot_tracker.get_statistics()
            print(f"Frame {frame_id}: {len(frame_detections)} detections -> {len(trackers_3d)} tracks "
                  f"(active: {stats['active_tracks']}, total created: {stats['total_created']})")

        # Track statistics
        tracks_per_frame.append(len(trackers_3d))
        for trk in trackers_3d:
            unique_tracks.add(int(trk[2]))  # Track ID is now at index 2

        # Process tracked objects - trackers_3d contains [x_world, y_world, track_id]
        tracked_detections = []
        track_associations = []  # For debug visualization

        for trk in trackers_3d:
            x_world = trk[0]
            y_world = trk[1]
            track_id = int(trk[2])

            # Calculate horizontal distance
            horizontal_distance = np.sqrt(x_world**2 + y_world**2)

            # Default values (will be updated if matched to detection)
            z_up = 0.85 - drone_altitude  # Default: body center height (ENU frame)
            height_agl = 0.85

            # Try to find matching detection to get original bbox and height info
            min_dist = float('inf')
            best_det_idx = None

            for idx, det_info in dets_3d_to_bbox.items():
                det_result = det_info['result_3d']
                # Calculate distance between track and detection
                dist = np.sqrt((x_world - det_result.x_east)**2 + (y_world - det_result.y_north)**2)
                if dist < min_dist and dist < match_distance:  # Within match_distance (default 1.5m)
                    min_dist = dist
                    best_det_idx = idx

            # ALWAYS save tracks - either with matched detection or as prediction
            bbox = None
            confidence = 0.5
            is_prediction = True

            if best_det_idx is not None:
                # CASE 1: Track matched to YOLO detection - use actual bbox and height
                det_info = dets_3d_to_bbox[best_det_idx]
                bbox = det_info['bbox']
                det_result = det_info['result_3d']

                # Use height information from the matched detection
                z_up = det_result.z_up
                height_agl = det_result.height_agl

                # Find confidence from original detection
                for det in frame_detections:
                    if np.allclose(det['bbox'], bbox, atol=1.0):
                        confidence = det['confidence']
                        is_prediction = False
                        break

                stats_tracks_with_detection += 1

                # Record association for debug
                if debug_visual:
                    track_associations.append({
                        'track_id': track_id,
                        'detection_idx': best_det_idx,
                        'distance': float(min_dist)
                    })
            else:
                # CASE 2: Pure prediction - estimate bbox from 3D position
                # Project 3D world position back to image coordinates using proper camera model

                # Convert attitude to rotation matrix for reprojection
                R_wb = None
                if isinstance(attitude, tuple):
                    # attitude is quaternion (w, x, y, z)
                    qw, qx, qy, qz = attitude
                    R_wb = calc.quaternion_to_rotation_matrix(qw, qx, qy, qz)
                elif attitude is not None:
                    # attitude is DroneAttitude object
                    R_wb = calc.euler_to_rotation_matrix(attitude.roll, attitude.pitch, attitude.yaw)

                # Use proper reprojection method that accounts for camera mounting, attitude, and distortion
                try:
                    px_x, px_y = calc.reproject_3d_to_pixel(
                        x_world, y_world, z_up,
                        drone_altitude,
                        R_wb=R_wb,
                        apply_distortion=True
                    )

                    # Validate that pixel is within reasonable image bounds
                    # Allow small margin outside frame for edge cases
                    if (-50 <= px_x <= camera.width + 50 and
                        -50 <= px_y <= camera.height + 50 and
                        not (np.isnan(px_x) or np.isnan(px_y))):

                        # Estimate bbox size based on distance (closer = larger bbox)
                        # Typical person height ~1.7m, shoulder width ~0.5m
                        # At distance d, projected height ≈ (person_height * fy) / d
                        person_height_world = 1.7  # meters
                        if horizontal_distance > 0.5:
                            bbox_height = max(20, min(300, (person_height_world * camera.fy) / horizontal_distance))
                            bbox_width = bbox_height * 0.35  # Aspect ratio for person
                        else:
                            # Very close - use larger bbox
                            bbox_height = 200
                            bbox_width = 70

                        # Create estimated bbox, clamping to image bounds
                        bbox = [
                            max(0, px_x - bbox_width/2),
                            max(0, px_y - bbox_height/2),
                            min(camera.width, px_x + bbox_width/2),
                            min(camera.height, px_y + bbox_height/2)
                        ]

                        is_prediction = True
                        confidence = 0.3  # Lower confidence for predictions
                        stats_tracks_prediction_only += 1
                    else:
                        # Reprojection resulted in invalid pixel location
                        # Skip this track - don't create phantom bbox
                        bbox = None

                except Exception as e:
                    # Reprojection failed (e.g., point behind camera)
                    # Skip this track
                    if debug:
                        print(f"  Frame {frame_id}: Track {track_id} reprojection failed: {e}")
                    bbox = None

            # Only create detection entry if bbox is valid
            # This prevents phantom tracks with invalid reprojections
            if bbox is not None:
                detection_3d = {
                    'track_id': track_id,
                    'bbox': list(bbox) if isinstance(bbox, np.ndarray) else bbox,
                    'confidence': confidence,
                    'class': 'person',
                    'is_prediction': is_prediction,
                    'position_3d': {
                        'x': float(x_world),  # East
                        'y': float(y_world),  # North
                        'z': float(z_up),  # Up (negative = below drone, ENU frame)
                        'height_agl': float(height_agl),  # Height above ground (0.0 for feet, 0.85 for center)
                        'distance': float(horizontal_distance),
                        'method': 'sort_3d_tracking'
                    }
                }
                tracked_detections.append(detection_3d)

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
            'detections': tracked_detections,
            'num_active_tracks': len(trackers_3d),
            'num_raw_detections': len(frame_detections)
        }

        # Add debug visual data if enabled
        if debug_visual:
            # Create list of successful 3D conversions
            post_3d_positions = []
            for idx, det_info in dets_3d_to_bbox.items():
                result_3d = det_info['result_3d']
                post_3d_positions.append({
                    'x': float(result_3d.x_east),
                    'y': float(result_3d.y_north),
                    'bbox': det_info['bbox'],
                    'distance': float(result_3d.horizontal_distance)
                })

            frame_data['debug'] = {
                'raw_detections': frame_detections_raw,  # Before NMS
                'nms_detections': frame_detections,  # After NMS
                'post_3d_positions': post_3d_positions,  # Successful 3D conversions
                'track_associations': track_associations,  # Track-to-detection matching
                'tracking_point': tracking_point,  # Tracking mode: 'center' or 'bottom'
                'stats': {
                    'raw_count': len(frame_detections_raw),
                    'nms_count': len(frame_detections),
                    'post_3d_count': len(dets_3d),
                    'tracks_count': len(trackers_3d),
                    'tracks_with_detection': sum(1 for d in tracked_detections if not d['is_prediction']),
                    'tracks_prediction_only': sum(1 for d in tracked_detections if d['is_prediction'])
                }
            }

        processed_frames.append(frame_data)

    # Print statistics
    print(f"\n=== SORT Tracking Statistics ===")
    print(f"Total frames processed: {len(processed_frames)}")
    print(f"Total unique tracks: {len(unique_tracks)}")
    print(f"Total tracks created: {mot_tracker.total_tracks_created}")
    print(f"Total tracks deleted: {mot_tracker.total_tracks_deleted}")
    if tracks_per_frame:
        print(f"Average tracks per frame: {np.mean(tracks_per_frame):.2f}")
        print(f"Maximum simultaneous tracks: {max(tracks_per_frame)}")

    # Print filtering cascade statistics
    print(f"\n=== Detection Filtering Cascade ===")
    print(f"Raw YOLO detections:        {stats_raw_detections:6d} (100.0%)")
    if stats_raw_detections > 0:
        nms_percent = (stats_post_nms / stats_raw_detections) * 100
        print(f"After NMS filtering:        {stats_post_nms:6d} ({nms_percent:5.1f}%) - Lost {stats_raw_detections - stats_post_nms} to NMS")

        post_3d_percent = (stats_post_3d / stats_raw_detections) * 100
        print(f"After 3D conversion:        {stats_post_3d:6d} ({post_3d_percent:5.1f}%) - Lost {stats_post_nms - stats_post_3d} in 3D conversion")

        total_tracks = stats_tracks_with_detection + stats_tracks_prediction_only
        tracks_percent = (total_tracks / stats_raw_detections) * 100
        print(f"Total tracks output:        {total_tracks:6d} ({tracks_percent:5.1f}%)")
        print(f"  - With YOLO detection:    {stats_tracks_with_detection:6d}")
        print(f"  - Prediction only:        {stats_tracks_prediction_only:6d}")

        retention_rate = (total_tracks / stats_raw_detections) * 100
        print(f"\nOverall retention rate: {retention_rate:.1f}% (vs {100-retention_rate:.1f}% filtered out)")
        print(f"⚠️  Old implementation would have filtered out prediction-only tracks!")
        print(f"   New implementation saves {stats_tracks_prediction_only} extra tracks (+{(stats_tracks_prediction_only/stats_raw_detections)*100:.1f}%)")

    return processed_frames


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Process YOLO detections with SORT tracking')
    parser.add_argument('--labels', type=str,
                       default='output_correct_model/detections_correct/labels',
                       help='Directory with YOLO label files')
    parser.add_argument('--output', type=str,
                       default='output_rosbag_final/detections_sort_3d.json',
                       help='Output JSON file with tracked 3D positions')
    parser.add_argument('--altitude', type=float, default=25.0,
                       help='Default drone altitude AGL in meters')
    parser.add_argument('--telemetry', type=str,
                       default='output_rosbag_final/telemetry_sync.json',
                       help='Path to telemetry JSON file')
    parser.add_argument('--max-age', type=int, default=5,
                       help='SORT: Maximum frames without detection before deletion (default 5 = 0.25s at 20fps)')
    parser.add_argument('--min-hits', type=int, default=3,
                       help='SORT: Minimum detections before track confirmation (default 3 to reduce false positives)')
    parser.add_argument('--iou-threshold', type=float, default=0.01,
                       help='SORT: Minimum IoU for detection-track association')
    parser.add_argument('--nms-threshold', type=float, default=0.45,
                       help='NMS: Maximum IoU to consider detections as duplicates (default 0.45)')
    parser.add_argument('--match-distance', type=float, default=1.5,
                       help='Max distance (meters) to match track to YOLO detection (default 1.5m)')
    parser.add_argument('--tracking-point', type=str,
                       choices=['center', 'bottom'], default='center',
                       help='Point to track: center (bbox center) or bottom (feet/ground contact)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug output for NMS and tracking')
    parser.add_argument('--debug-visual', action='store_true',
                       help='Save extra debug data for visual debugging (raw detections, associations, etc)')
    parser.add_argument('--ignore-attitude', action='store_true',
                       help='Ignore drone attitude (assume level flight). Use this if orientation data is relative to starting frame.')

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

    # Process with SORT tracking
    print(f"\nProcessing detections with SORT tracking...")

    # Check if telemetry file exists
    telemetry_path = Path(args.telemetry) if args.telemetry else None

    if args.ignore_attitude:
        print(f"\n⚠️  IGNORING ATTITUDE (assuming level flight)")
        print("   This is recommended when orientation is relative to starting frame")
        print("   rather than absolute ENU/NED coordinates.\n")
    else:
        print(f"\n📍 USING ATTITUDE from telemetry")
        print("   Assumes drone started horizontal pointing north (yaw=0)")
        print("   If drone started in different orientation, results will be incorrect.")
        print("   Use --ignore-attitude flag if positions are unstable.\n")

    processed_frames = process_detections_with_sort(
        detections_by_frame,
        telemetry_file=str(telemetry_path) if telemetry_path and telemetry_path.exists() else None,
        default_altitude=args.altitude,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold,
        nms_threshold=args.nms_threshold,
        match_distance=args.match_distance,
        tracking_point=args.tracking_point,
        debug=args.debug,
        debug_visual=args.debug_visual,
        ignore_attitude=args.ignore_attitude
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
    print(f"Frames with tracks: {frames_with_detections}/{len(processed_frames)}")

    if total_detections > 0:
        all_distances = []
        all_track_ids = set()
        for frame in processed_frames:
            for det in frame['detections']:
                if 'position_3d' in det:
                    all_distances.append(det['position_3d']['distance'])
                if 'track_id' in det:
                    all_track_ids.add(det['track_id'])

        if all_distances:
            print(f"\nDistance statistics:")
            print(f"  Min: {min(all_distances):.2f}m")
            print(f"  Max: {max(all_distances):.2f}m")
            print(f"  Avg: {np.mean(all_distances):.2f}m")
            print(f"  Median: {np.median(all_distances):.2f}m")

        print(f"\nUnique track IDs: {len(all_track_ids)}")


if __name__ == "__main__":
    main()