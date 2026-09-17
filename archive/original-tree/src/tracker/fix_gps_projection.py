#!/usr/bin/env python3
"""
Fix GPS Projection - Correct coordinate system origin
Uses drone home position as reference instead of first GPS point
"""

import numpy as np
import cv2
import json
from pathlib import Path
import sys
import os
from pyulog import ULog

sys.path.append(os.path.dirname(__file__))

from gps_projector import GPSProjector
from gps_processor import GPSProcessor
from ulg_parser import load_ulg_poses
from multi_target_tracking_ulg import (
    get_default_params,
    get_intrinsic_matrix,
    sync_frame_to_pose,
    compute_world2opt_transform,
)


def get_drone_home_position(ulg_path):
    """
    Extract drone home GPS position from ULG file

    Returns:
        (lat, lon, alt) or None
    """
    ulog = ULog(ulg_path)

    # Try home_position first
    if 'home_position' in [d.name for d in ulog.data_list]:
        home_data = ulog.get_dataset('home_position')
        if len(home_data.data['lat']) > 0:
            lat = home_data.data['lat'][0]
            lon = home_data.data['lon'][0]
            # Check if it's valid (not 0,0)
            if lat != 0.0 and lon != 0.0:
                alt = home_data.data['alt'][0] if 'alt' in home_data.data else 0
                return lat, lon, alt

    # Fall back to first valid global position
    if 'vehicle_global_position' in [d.name for d in ulog.data_list]:
        global_pos = ulog.get_dataset('vehicle_global_position')
        if len(global_pos.data['lat']) > 0:
            # Find first valid position
            valid_idx = np.where(~np.isnan(global_pos.data['lat']))[0]
            if len(valid_idx) > 0:
                first_valid = valid_idx[0]
                lat = global_pos.data['lat'][first_valid]
                lon = global_pos.data['lon'][first_valid]
                alt = global_pos.data['alt'][first_valid] if 'alt' in global_pos.data else 0
                return lat, lon, alt

    return None


def load_frame_timestamps(metadata_path):
    """Load frame timestamps from metadata.jsonl"""
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    return np.array(timestamps)


def test_corrected_projection(frame_idx=500, drone='blue'):
    """
    Test GPS projection with corrected coordinate origin
    """

    print("="*60)
    print(f"CORRECTED GPS PROJECTION - Frame {frame_idx}")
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

    # Get drone home position
    print("\n1. Getting drone home GPS position...")
    drone_home = get_drone_home_position(str(ulg_path))
    if drone_home:
        drone_lat, drone_lon, drone_alt = drone_home
        print(f"   Drone home: Lat={drone_lat:.7f}°, Lon={drone_lon:.7f}°, Alt={drone_alt:.1f}m")
    else:
        print("   ❌ Failed to get drone home position")
        return

    # Load GPS with DRONE position as reference
    print("\n2. Loading GPS with drone home as reference...")
    gps_processor = GPSProcessor()
    gps_df = gps_processor.load_gps_track('leon')

    if gps_df is None:
        print("   ❌ Failed to load GPS")
        return

    # Convert to local coordinates using DRONE HOME as origin
    gps_df = gps_processor.convert_gps_to_local(
        gps_df,
        ref_lat=drone_lat,  # Use drone position!
        ref_lon=drone_lon   # Use drone position!
    )

    print(f"   ✓ GPS converted with drone home as origin (0,0)")

    # Show some GPS positions relative to drone
    print("\n   GPS positions relative to drone home:")
    for i in [0, 10, 20, 30]:
        if i < len(gps_df):
            x = gps_df['x_local'].iloc[i]
            y = gps_df['y_local'].iloc[i]
            if not np.isnan(x):
                dist = np.sqrt(x**2 + y**2)
                print(f"     Point {i}: ({x:.1f}, {y:.1f})m, distance: {dist:.1f}m")

    # Load ULG poses
    print("\n3. Loading drone poses...")
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path), use_enu=True, verbose=False
    )
    print(f"   ✓ Loaded {len(pose_timestamps)} poses")

    # Load frame timestamps
    frame_timestamps = load_frame_timestamps(metadata_path)
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()

    if not ret:
        print(f"   ❌ Failed to read frame {frame_idx}")
        cap.release()
        return

    if rotate_180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)

    # Get frame timestamp and drone pose
    frame_timestamp = frame_timestamps[frame_idx]
    drone_position, drone_rotation = sync_frame_to_pose(
        frame_timestamp, pose_timestamps, positions, quaternions
    )

    print(f"\n4. Drone position at frame {frame_idx}:")
    print(f"   Position: ({drone_position[0]:.2f}, {drone_position[1]:.2f}, {drone_position[2]:.2f})m")

    # Get GPS position at this time
    gps_start_utc = gps_processor.get_gps_start_time_utc('leon')
    gps_time = (frame_timestamp / 1e9) - gps_start_utc

    # Find nearest GPS point
    if 0 <= gps_time <= gps_df['Time_s'].max():
        idx = np.searchsorted(gps_df['Time_s'].values, gps_time)
        if idx < len(gps_df):
            gps_x = gps_df['x_local'].iloc[idx]
            gps_y = gps_df['y_local'].iloc[idx]

            if not np.isnan(gps_x):
                print(f"\n5. GPS position (relative to drone home):")
                print(f"   Position: ({gps_x:.2f}, {gps_y:.2f})m")

                # Calculate distance from drone to person
                dist_to_drone = np.sqrt(
                    (gps_x - drone_position[0])**2 +
                    (gps_y - drone_position[1])**2
                )
                print(f"   Distance from drone to person: {dist_to_drone:.1f}m")

                # Project GPS to pixel
                params = get_default_params()
                K = get_intrinsic_matrix(params)
                R_world2opt, t_world2opt = compute_world2opt_transform(
                    drone_position, drone_rotation
                )

                # Use cv2.projectPoints
                R_vec, _ = cv2.Rodrigues(R_world2opt)
                point_3d = np.array([[gps_x, gps_y, params.ground_z]])

                projected, _ = cv2.projectPoints(
                    point_3d, R_vec, t_world2opt,
                    K, params.dist_coeffs
                )

                px = int(projected[0][0][0])
                py = int(projected[0][0][1])

                print(f"\n6. Projection result:")
                print(f"   Pixel: ({px}, {py})")

                # Check if in frame
                h, w = frame.shape[:2]
                if 0 <= px < w and 0 <= py < h:
                    print(f"   ✓ In frame bounds (width={w}, height={h})")

                    # Draw on frame
                    cv2.drawMarker(frame, (px, py), (0, 255, 0),
                                  cv2.MARKER_CROSS, 30, 3)
                    cv2.putText(frame, "GPS", (px+15, py-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                    # Add info
                    info = f"Drone: ({drone_position[0]:.1f}, {drone_position[1]:.1f})m"
                    cv2.putText(frame, info, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    gps_info = f"GPS: ({gps_x:.1f}, {gps_y:.1f})m | Dist: {dist_to_drone:.1f}m"
                    cv2.putText(frame, gps_info, (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                else:
                    print(f"   ❌ Outside frame bounds")

                    # Still show info
                    cv2.putText(frame, f"GPS outside: ({px}, {py})", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Show frame
                cv2.imshow("Corrected GPS Projection", frame)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

                # Save
                output_path = f"output/corrected_gps_frame_{frame_idx}.jpg"
                cv2.imwrite(output_path, frame)
                print(f"\n   ✓ Saved to {output_path}")

    cap.release()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Test corrected GPS projection')
    parser.add_argument('--frame', type=int, default=500,
                        help='Frame index to test')
    parser.add_argument('--drone', type=str, default='blue',
                        choices=['blue', 'white'],
                        help='Which drone to use')

    args = parser.parse_args()
    test_corrected_projection(args.frame, args.drone)