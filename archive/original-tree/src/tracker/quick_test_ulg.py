#!/usr/bin/env python3
"""
Quick test of ULG tracking with YOLO detection
Processes only first 50 frames for validation
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import numpy as np
import cv2
import json
from pathlib import Path
from ultralytics import YOLO
import torch

# Import our modules
from ulg_parser import load_ulg_poses
from multi_target_tracking_ulg import (
    get_default_params,
    get_intrinsic_matrix,
    sync_frame_to_pose,
    compute_world2opt_transform,
    pixel_to_world_3d,
    detect_objects,
    quaternion_to_rotation_matrix,
    undistort_points
)
from sort_multi_tracker_implementation import Sort

def quick_test():
    """Quick test processing first 50 frames"""

    # Configuration
    TEST_FRAMES = 50
    base_path = Path("data/multi-view-dataset/data_blue_drone")
    ulg_path = base_path / "log_35_2025-12-17-15-40-50.ulg"
    video_path = base_path / "camera_stream_blue/session_20251217_142847/stream.mp4"
    metadata_path = base_path / "camera_stream_blue/session_20251217_142847/metadata.jsonl"
    model_path = "data/models/model_- 28 october 2025 11_48.pt"

    print("="*60)
    print(f"Quick ULG Tracking Test - Processing {TEST_FRAMES} frames")
    print("="*60)

    # Load parameters
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Load ULG poses
    print("\n1. Loading ULG poses...")
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path),
        use_enu=True,
        verbose=False
    )
    print(f"   ✓ Loaded {len(pose_timestamps)} poses")

    # Load frame timestamps
    print("\n2. Loading frame timestamps...")
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    frame_timestamps = np.array(timestamps)
    print(f"   ✓ Loaded {len(frame_timestamps)} timestamps")

    # Align timestamps
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset
    print(f"   ✓ Timestamp alignment offset: {time_offset/1e9:.2f} seconds")

    # Load YOLO model
    print("\n3. Loading YOLO model...")
    model = YOLO(model_path)
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    model.to(device)
    print(f"   ✓ Model loaded on {device}")

    # Initialize SORT tracker
    print("\n4. Initializing SORT tracker...")
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    sort_tracker = Sort(
        max_age=30,
        min_hits=3,
        distance_threshold=4.0,
        dt=1.0/fps,
        sigma_acc=2.5,
        sigma_pos=0.8
    )
    print(f"   ✓ SORT initialized (FPS: {fps:.2f})")

    # Initialize output video
    output_path = "output/quick_test_blue_drone.mp4"
    os.makedirs("output", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (640, 480))

    # Process frames
    print(f"\n5. Processing {TEST_FRAMES} frames...")
    all_tracks = {}
    track_colors = {}

    for frame_idx in range(TEST_FRAMES):
        ret, frame = cap.read()
        if not ret:
            print(f"   ✗ Failed to read frame {frame_idx}")
            break

        # Rotate frame 180 degrees for blue drone
        frame = cv2.rotate(frame, cv2.ROTATE_180)

        # Get frame timestamp
        frame_timestamp = frame_timestamps[frame_idx]

        # Sync drone pose
        drone_position, drone_rotation = sync_frame_to_pose(
            frame_timestamp, pose_timestamps, positions, quaternions, latency_ms=50
        )

        # Compute transformation
        R_world2opt, t_world2opt = compute_world2opt_transform(
            drone_position, drone_rotation
        )

        # Detect objects
        detections = detect_objects(model, frame, device)

        # Convert to 3D
        detections_3d = []
        detection_bboxes = []
        for center, bbox in detections:
            u, v = center
            X_world = pixel_to_world_3d(
                u, v, K, params.dist_coeffs,
                R_world2opt, t_world2opt,
                params.object_z_world, params
            )
            if X_world is not None:
                detections_3d.append([X_world[0], X_world[1], 0.9])
                detection_bboxes.append(bbox)

        # Update tracker
        detections_array = np.array(detections_3d) if len(detections_3d) > 0 else np.empty((0, 3))
        tracks = sort_tracker.update(detections_array)

        # Visualize
        for track in tracks:
            # Track format is [x, y, track_id]
            x_world, y_world = track[0], track[1]
            track_id = int(track[2])

            # Store track
            if track_id not in all_tracks:
                all_tracks[track_id] = []
                np.random.seed(track_id)
                track_colors[track_id] = tuple(map(int, np.random.randint(0, 255, 3).tolist()))

            all_tracks[track_id].append([x_world, y_world, params.object_z_world])

            # Draw on frame
            for det_3d, bbox in zip(detections_3d, detection_bboxes):
                if abs(det_3d[0] - x_world) < 0.5 and abs(det_3d[1] - y_world) < 0.5:
                    x1, y1, x2, y2 = map(int, bbox)
                    color = track_colors[track_id]

                    # Draw bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Draw ID
                    label = f"ID:{track_id}"
                    cv2.putText(frame, label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Draw position
                    pos_label = f"({x_world:.1f}, {y_world:.1f})m"
                    cv2.putText(frame, pos_label, (x1, y2+20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    break

        # Add frame info
        info_text = f"Frame: {frame_idx}/{TEST_FRAMES} | Detections: {len(detections)} | Tracks: {len(tracks)}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Add drone position
        drone_text = f"Drone: ({drone_position[0]:.1f}, {drone_position[1]:.1f}, {drone_position[2]:.1f})m"
        cv2.putText(frame, drone_text, (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # Write frame
        out.write(frame)

        # Progress
        if (frame_idx + 1) % 10 == 0:
            print(f"   Frame {frame_idx+1}: {len(detections)} detections, {len(tracks)} tracks")

    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Results
    print(f"\n✓ Test complete!")
    print(f"✓ Output saved to {output_path}")
    print(f"✓ Total unique tracks: {len(all_tracks)}")

    if len(all_tracks) > 0:
        for track_id, positions in all_tracks.items():
            print(f"   Track {track_id}: {len(positions)} positions")

if __name__ == "__main__":
    quick_test()