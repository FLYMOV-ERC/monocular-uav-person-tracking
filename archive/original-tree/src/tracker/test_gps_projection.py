#!/usr/bin/env python3
"""
Test GPS Projection Script
Tests GPS projection onto video frames with visual validation
"""

import numpy as np
import cv2
import json
import argparse
from pathlib import Path
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(__file__))

from gps_projector import GPSProjector
from gps_processor import GPSProcessor
from ulg_parser import load_ulg_poses
from multi_target_tracking_ulg import (
    get_default_params,
    get_intrinsic_matrix,
    sync_frame_to_pose,
    compute_world2opt_transform,
    quaternion_to_rotation_matrix
)


def load_frame_timestamps(metadata_path):
    """Load frame timestamps from metadata.jsonl"""
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    return np.array(timestamps)


def test_gps_projection_on_frame(frame_idx=100, drone='blue', show_reference_points=False):
    """
    Test GPS projection on a specific frame

    Args:
        frame_idx: Frame index to test
        drone: Which drone ('blue' or 'white')
        show_reference_points: Whether to show tatami/table/window points
    """

    print("="*60)
    print(f"GPS PROJECTION TEST - Frame {frame_idx} - {drone.upper()} Drone")
    print("="*60)

    # Setup paths based on drone
    base_path = Path("data/multi-view-dataset")

    if drone == 'blue':
        ulg_path = base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
        video_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
        metadata_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"
        rotate_180 = True
    else:
        ulg_path = base_path / "data_white_drone/log_42_2025-12-17-15-34-42.ulg"
        video_path = base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/stream.mp4"
        metadata_path = base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/metadata.jsonl"
        rotate_180 = False

    # Load parameters
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Initialize GPS projector
    print("\n1. Initializing GPS projector...")
    projector = GPSProjector(params)

    # Load GPS data (only Leon has data)
    print("\n2. Loading GPS data...")
    if not projector.load_gps_track('leon'):
        print("❌ Failed to load GPS data")
        return

    # Load ULG poses
    print("\n3. Loading ULG poses...")
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path), use_enu=True, verbose=False
    )
    print(f"   ✓ Loaded {len(pose_timestamps)} poses")

    # Load frame timestamps
    print("\n4. Loading frame timestamps...")
    frame_timestamps = load_frame_timestamps(metadata_path)
    print(f"   ✓ Loaded {len(frame_timestamps)} timestamps")

    # Align timestamps
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # Open video and seek to frame
    print(f"\n5. Loading frame {frame_idx} from video...")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("❌ Failed to open video")
        return

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        print(f"❌ Failed to read frame {frame_idx}")
        cap.release()
        return

    # Apply rotation if needed
    if rotate_180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
        print("   ✓ Applied 180° rotation (blue drone)")

    # Get frame timestamp
    if frame_idx >= len(frame_timestamps):
        print(f"❌ Frame index {frame_idx} exceeds timestamp array")
        cap.release()
        return

    frame_timestamp = frame_timestamps[frame_idx]

    # Sync drone pose
    print("\n6. Computing drone pose and transformations...")
    drone_position, drone_rotation = sync_frame_to_pose(
        frame_timestamp, pose_timestamps, positions, quaternions
    )
    print(f"   Drone position: [{drone_position[0]:.2f}, {drone_position[1]:.2f}, {drone_position[2]:.2f}]")

    # Compute transformation
    R_world2opt, t_world2opt = compute_world2opt_transform(
        drone_position, drone_rotation
    )

    # Get GPS position at this frame
    print("\n7. Getting GPS position...")
    gps_pos = projector.get_gps_at_frame('leon', frame_timestamp)

    if gps_pos and not np.isnan(gps_pos['x']):
        print(f"   GPS position: [{gps_pos['x']:.2f}, {gps_pos['y']:.2f}] meters")
        print(f"   GPS accuracy: {gps_pos.get('h_accuracy', 'N/A')} meters")

        # Project GPS to pixel
        gps_local = [gps_pos['x'], gps_pos['y']]
        pixel = projector.project_gps_to_pixel(gps_local, R_world2opt, t_world2opt)

        if pixel:
            px, py = pixel
            print(f"   ✓ Projected to pixel: ({px}, {py})")

            # Draw GPS marker
            projector.draw_gps_marker(
                frame, px, py, "GPS Leon", (0, 255, 0),
                gps_pos.get('h_accuracy')
            )

            # Add frame info
            info_text = f"Frame {frame_idx} | Time: {(frame_timestamp - frame_timestamps[0])/1e9:.1f}s"
            cv2.putText(frame, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Add GPS info
            gps_text = f"GPS: ({gps_pos['x']:.1f}, {gps_pos['y']:.1f})m | Acc: {gps_pos.get('h_accuracy', 0):.1f}m"
            cv2.putText(frame, gps_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            print("   ✗ Failed to project GPS to pixel")
    else:
        print("   ✗ No GPS data available for this timestamp")
        info_text = f"Frame {frame_idx} | No GPS data"
        cv2.putText(frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # Optionally show reference points
    if show_reference_points:
        print("\n8. Adding reference points...")
        R_world2opt_vec, _ = cv2.Rodrigues(R_world2opt)

        # Tatami corners (blue)
        tatami_points = [
            [8.918, -1.396, params.ground_z],
            [8.629, 10.628, params.ground_z],
            [19.900, -1.127, params.ground_z],
            [19.585, 10.709, params.ground_z]
        ]

        for i, point in enumerate(tatami_points):
            projected, _ = cv2.projectPoints(
                np.array([point]), R_world2opt_vec, t_world2opt,
                K, params.dist_coeffs
            )
            px, py = int(projected[0][0][0]), int(projected[0][0][1])

            if 0 < px < frame.shape[1] and 0 < py < frame.shape[0]:
                cv2.circle(frame, (px, py), 5, (255, 0, 0), -1)
                cv2.putText(frame, f"T{i+1}", (px+10, py),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # Show result
    print("\n9. Displaying result...")
    cv2.imshow("GPS Projection Test", frame)
    print("   Press 'q' to quit, 's' to save image, any other key for next frame")

    key = cv2.waitKey(0) & 0xFF

    if key == ord('s'):
        output_path = f"output/gps_projection_frame_{frame_idx}.jpg"
        cv2.imwrite(output_path, frame)
        print(f"   ✓ Saved to {output_path}")
    elif key == ord('q'):
        cap.release()
        cv2.destroyAllWindows()
        return False

    cap.release()
    cv2.destroyAllWindows()
    return True


def test_gps_trail(start_frame=0, num_frames=100, drone='blue'):
    """
    Test GPS trail projection over multiple frames

    Args:
        start_frame: Starting frame index
        num_frames: Number of frames to process
        drone: Which drone
    """

    print("="*60)
    print(f"GPS TRAIL TEST - Frames {start_frame} to {start_frame+num_frames}")
    print("="*60)

    # Setup paths
    base_path = Path("data/multi-view-dataset")

    if drone == 'blue':
        ulg_path = base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
        video_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
        metadata_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"
        rotate_180 = True
    else:
        ulg_path = base_path / "data_white_drone/log_42_2025-12-17-15-34-42.ulg"
        video_path = base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/stream.mp4"
        metadata_path = base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/metadata.jsonl"
        rotate_180 = False

    # Initialize
    params = get_default_params()
    K = get_intrinsic_matrix(params)
    projector = GPSProjector(params)
    projector.load_gps_track('leon')

    # Load data
    pose_timestamps, positions, quaternions = load_ulg_poses(str(ulg_path), use_enu=True, verbose=False)
    frame_timestamps = load_frame_timestamps(metadata_path)
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Create output video
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('output/gps_trail_test.avi', fourcc, fps,
                          (int(cap.get(3)), int(cap.get(4))))

    # Trail storage
    gps_trail_pixels = []
    max_trail_length = 50

    # Process frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    for i in range(num_frames):
        frame_idx = start_frame + i
        ret, frame = cap.read()
        if not ret:
            break

        if rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        # Get transformations
        frame_timestamp = frame_timestamps[frame_idx]
        drone_position, drone_rotation = sync_frame_to_pose(
            frame_timestamp, pose_timestamps, positions, quaternions
        )
        R_world2opt, t_world2opt = compute_world2opt_transform(drone_position, drone_rotation)

        # Get GPS and project
        gps_pos = projector.get_gps_at_frame('leon', frame_timestamp)
        if gps_pos and not np.isnan(gps_pos['x']):
            gps_local = [gps_pos['x'], gps_pos['y']]
            pixel = projector.project_gps_to_pixel(gps_local, R_world2opt, t_world2opt)

            if pixel:
                gps_trail_pixels.append(pixel)
                if len(gps_trail_pixels) > max_trail_length:
                    gps_trail_pixels.pop(0)

                # Draw current position
                projector.draw_gps_marker(frame, pixel[0], pixel[1], "GPS", (0, 255, 0))

                # Draw trail
                projector.draw_gps_trail(frame, gps_trail_pixels, (0, 255, 0), 2)

        # Add info
        cv2.putText(frame, f"Frame {frame_idx} | Trail: {len(gps_trail_pixels)} points",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out.write(frame)

        if i % 10 == 0:
            print(f"Processed frame {frame_idx}")

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n✓ Trail video saved to output/gps_trail_test.avi")


def main():
    parser = argparse.ArgumentParser(description='Test GPS projection onto video frames')
    parser.add_argument('--frame', type=int, default=500,
                        help='Frame index to test')
    parser.add_argument('--drone', type=str, default='blue',
                        choices=['blue', 'white'],
                        help='Which drone to use')
    parser.add_argument('--show-reference-points', action='store_true',
                        help='Show tatami reference points')
    parser.add_argument('--test-trail', action='store_true',
                        help='Test GPS trail over multiple frames')
    parser.add_argument('--trail-start', type=int, default=0,
                        help='Starting frame for trail test')
    parser.add_argument('--trail-frames', type=int, default=100,
                        help='Number of frames for trail test')
    parser.add_argument('--interactive', action='store_true',
                        help='Interactive mode - step through frames')

    args = parser.parse_args()

    if args.test_trail:
        # Test GPS trail
        test_gps_trail(args.trail_start, args.trail_frames, args.drone)
    elif args.interactive:
        # Interactive mode
        frame_idx = args.frame
        while True:
            if not test_gps_projection_on_frame(frame_idx, args.drone, args.show_reference_points):
                break
            frame_idx += 10
    else:
        # Single frame test
        test_gps_projection_on_frame(args.frame, args.drone, args.show_reference_points)


if __name__ == "__main__":
    main()