#!/usr/bin/env python3
"""
Multi-target tracking with ULG support for multi-view dataset
Supports both single and dual drone configurations
"""

import numpy as np
import cv2
import sys
import os
import json
import argparse
from pathlib import Path
from ultralytics import YOLO
import torch

# Import ULG parser and SORT modules
from ulg_parser import load_ulg_poses
from sort_multi_tracker_implementation import Sort

class Params:
    pass

def get_default_params():
    params = Params()
    params.sigma_acc = 3.0
    params.sigma_cam = 3.0

    # Object height and ENU frame origin offset
    params.object_height = 0.0
    params.origin_height_above_ground = 0.56
    params.ground_z = -params.origin_height_above_ground
    params.object_z_world = params.ground_z + params.object_height

    # Camera calibration parameters (picam_gs)
    # Corrected for 640x480 resolution (scaled from original 1280x960)
    params.image_width = 640
    params.image_height = 480
    params.fx = 796.128518  # scaled by 640/1280
    params.fy = 756.610962  # scaled by 480/960
    params.cx = 320.225675  # scaled by 640/1280
    params.cy = 217.063713  # scaled by 480/960

    # Distortion coefficients (k1, k2, p1, p2, k3)
    params.dist_coeffs = np.array([-0.494101, 0.262606, 0.000923, -0.002056, 0.000000])

    return params

def construct_transform(R, t):
    t = t.reshape(3, 1)
    T = np.vstack([np.hstack([R, t]), np.array([[0, 0, 0, 1]])])
    return T

# Camera transformation matrices
R_opt2cam = np.array([
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0]
])
t_opt2cam = np.array([0, 0, 0])

deg = np.pi / 180.0
alpha = -10.0 * deg  # 10 degrees pitch down

R_cam2body = np.array([
    [np.cos(alpha),  0,  np.sin(alpha)],
    [0,              1,  0            ],
    [-np.sin(alpha), 0,  np.cos(alpha)]
])
t_cam2body = np.array([0.135, 0.0, 0.09])  # in meters, in body frame

def get_transform_body2optical():
    T_cam2body = construct_transform(R_cam2body, t_cam2body)
    T_opt2cam = construct_transform(R_opt2cam, t_opt2cam)
    T_opt2body = T_cam2body @ T_opt2cam
    T_body2opt = np.linalg.inv(T_opt2body)
    return T_body2opt

def get_intrinsic_matrix(transform_params):
    t = transform_params
    K = np.array([[t.fx, 0.0, t.cx],
                  [0.0, t.fy, t.cy],
                  [0.0, 0.0, 1.0]])
    return K

def undistort_points(points, K_original, dist_coeffs):
    """Remove lens distortion from pixel coordinates"""
    if len(points) == 0:
        return points

    points = np.array(points).reshape(-1, 1, 2).astype(np.float32)
    points_undistorted = cv2.undistortPoints(points, K_original, dist_coeffs, P=K_original)
    return points_undistorted.reshape(-1, 2)

def quaternion_to_rotation_matrix(q):
    """Convert quaternion [w, x, y, z] to rotation matrix"""
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ])
    return R

def slerp(q0, q1, t):
    """Spherical Linear Interpolation between two quaternions"""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)

    dot = np.dot(q0, q1)
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)

    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * t

    q2 = q1 - q0 * dot
    q2 = q2 / np.linalg.norm(q2)

    result = q0 * np.cos(theta) + q2 * np.sin(theta)
    return result / np.linalg.norm(result)

def load_frame_timestamps(metadata_path):
    """Load frame timestamps from metadata.jsonl file"""
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    return np.array(timestamps)

def sync_frame_to_pose(frame_timestamp, pose_timestamps, positions, quaternions, latency_ms=50):
    """
    Interpolate drone pose for a given frame timestamp
    Args:
        frame_timestamp: timestamp in nanoseconds
        pose_timestamps: array of pose timestamps in nanoseconds
        positions: array of positions
        quaternions: array of quaternions
        latency_ms: camera latency compensation in milliseconds
    Returns:
        position (3,), rotation matrix (3x3)
    """
    # Apply latency compensation (convert ms to ns)
    adjusted_timestamp = frame_timestamp - (latency_ms * 1_000_000)

    # Edge case: timestamp before the first pose
    if adjusted_timestamp <= pose_timestamps[0]:
        position = positions[0]
        quaternion = quaternions[0]
        rotation_matrix = quaternion_to_rotation_matrix(quaternion)
        return position, rotation_matrix

    # Edge case: timestamp after the last pose
    if adjusted_timestamp >= pose_timestamps[-1]:
        position = positions[-1]
        quaternion = quaternions[-1]
        rotation_matrix = quaternion_to_rotation_matrix(quaternion)
        return position, rotation_matrix

    # Find adjacent indices
    idx_after = np.searchsorted(pose_timestamps, adjusted_timestamp)
    idx_before = idx_after - 1

    # Get adjacent timestamps and data
    t0 = pose_timestamps[idx_before]
    t1 = pose_timestamps[idx_after]
    p0 = positions[idx_before]
    p1 = positions[idx_after]
    q0 = quaternions[idx_before]
    q1 = quaternions[idx_after]

    # Calculate interpolation factor
    alpha = (adjusted_timestamp - t0) / (t1 - t0)

    # Interpolate position (linear)
    position = p0 + alpha * (p1 - p0)

    # Interpolate quaternion (SLERP)
    quaternion = slerp(q0, q1, alpha)

    # Convert to rotation matrix
    rotation_matrix = quaternion_to_rotation_matrix(quaternion)

    return position, rotation_matrix

def load_yolo_model(model_path):
    """Load YOLO model and move to GPU if available"""
    model = YOLO(model_path)

    if torch.backends.mps.is_available():
        device = "mps"
        print(f"Using Mac GPU (MPS) for inference")
    elif torch.cuda.is_available():
        device = "cuda"
        print(f"Using CUDA GPU for inference")
    else:
        device = "cpu"
        print(f"Using CPU for inference")

    model.to(device)
    return model, device

def detect_objects(model, frame, device, confidence_threshold=0.5):
    """Detect objects in frame using YOLO"""
    results = model(frame,
                   device=device,
                   verbose=False,
                   iou=0.25,
                   conf=0.5,
                   max_det=50)
    detections = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf >= confidence_threshold:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                u = (x1 + x2) / 2.0
                v = y2
                center = np.array([u, v])
                bbox = np.array([x1, y1, x2, y2])
                detections.append((center, bbox))

    return detections

def compute_world2opt_transform(drone_position, drone_rotation_matrix):
    """Compute transformation from world (ENU) to optical frame"""
    T_body2opt = get_transform_body2optical()

    T_world2body = np.eye(4)
    T_world2body[:3, :3] = drone_rotation_matrix.T
    T_world2body[:3, 3] = -drone_rotation_matrix.T @ drone_position

    T_world2opt = T_body2opt @ T_world2body

    R_world2opt = T_world2opt[:3, :3]
    t_world2opt = T_world2opt[:3, 3]

    return R_world2opt, t_world2opt

def pixel_to_world_3d(u, v, K, dist_coeffs, R_world2opt, t_world2opt, Z_world, params):
    """Convert pixel coordinates to 3D world position"""
    # Undistort the point
    points = np.array([[u, v]])
    points_undistorted = undistort_points(points, K, dist_coeffs)
    u_undist, v_undist = points_undistorted[0]

    # Convert to normalized optical coordinates
    d_opt = np.array([(u_undist - K[0, 2]) / K[0, 0],
                      (v_undist - K[1, 2]) / K[1, 1],
                      1.0])

    # Transform to world frame
    R_opt2world = R_world2opt.T
    C_world = -R_opt2world @ t_world2opt
    ray_world = R_opt2world @ d_opt

    # Ray-plane intersection at Z = Z_world
    if abs(ray_world[2]) < 1e-6:
        return None

    lambda_val = (Z_world - C_world[2]) / ray_world[2]

    if lambda_val < 0:
        return None

    X_world = C_world + lambda_val * ray_world

    return X_world

def draw_dashed_rectangle(img, pt1, pt2, color, thickness=1, dash_length=10):
    """Draw a dashed rectangle on the image"""
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])

    def draw_dashed_line(img, start, end, color, thickness, dash_length):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dist = np.sqrt(dx*dx + dy*dy)
        if dist == 0:
            return
        dx, dy = dx / dist, dy / dist

        x, y = start
        drawn = True
        while True:
            next_x = x + dx * dash_length
            next_y = y + dy * dash_length

            if (dx > 0 and next_x > end[0]) or (dx < 0 and next_x < end[0]) or \
               (dy > 0 and next_y > end[1]) or (dy < 0 and next_y < end[1]) or \
               (dx == 0 and dy == 0):
                if drawn:
                    cv2.line(img, (int(x), int(y)), (int(end[0]), int(end[1])), color, thickness)
                break

            if drawn:
                cv2.line(img, (int(x), int(y)), (int(next_x), int(next_y)), color, thickness)

            x, y = next_x, next_y
            drawn = not drawn

    draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_length)  # Top
    draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_length)  # Right
    draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_length)  # Bottom
    draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_length)  # Left

def process_drone(args, drone_config):
    """
    Process a single drone's data

    Args:
        args: command line arguments
        drone_config: dictionary with drone-specific configuration
            - name: drone identifier (e.g., 'blue', 'white')
            - ulg_path: path to ULG file
            - video_path: path to video file
            - metadata_path: path to metadata.jsonl
            - rotate_180: whether to rotate frames 180 degrees

    Returns:
        tracking results
    """
    print(f"\n{'='*60}")
    print(f"Processing {drone_config['name']} drone")
    print(f"{'='*60}")

    # Load parameters
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Load ULG poses
    print(f"\nLoading ULG poses...")
    pose_timestamps, positions, quaternions = load_ulg_poses(
        drone_config['ulg_path'],
        use_enu=True,
        verbose=True
    )

    if len(pose_timestamps) == 0:
        print(f"Error: Could not load poses from ULG file")
        return None

    # Load frame timestamps
    print(f"\nLoading frame timestamps...")
    frame_timestamps = load_frame_timestamps(drone_config['metadata_path'])
    print(f"Loaded {len(frame_timestamps)} frame timestamps")

    # Filter ULG data to match video time range
    # ULG timestamps are in nanoseconds from boot, frame timestamps are UTC
    # We need to align them properly

    # Convert ULG timestamps to match scale (both should be in nanoseconds)
    # Find offset by matching first frames approximately
    time_offset = frame_timestamps[0] - pose_timestamps[0]

    # Adjust pose timestamps to match frame timestamp scale
    pose_timestamps_adjusted = pose_timestamps + time_offset

    # Find valid range
    valid_start_idx = np.searchsorted(pose_timestamps_adjusted, frame_timestamps[0] - 1e9)  # 1 second buffer
    valid_end_idx = np.searchsorted(pose_timestamps_adjusted, frame_timestamps[-1] + 1e9)

    pose_timestamps = pose_timestamps_adjusted[valid_start_idx:valid_end_idx]
    positions = positions[valid_start_idx:valid_end_idx]
    quaternions = quaternions[valid_start_idx:valid_end_idx]

    print(f"Filtered poses to video time range: {len(pose_timestamps)} poses")

    # Load YOLO model if not skipping detection
    if not args.skip_detection:
        print(f"\nLoading YOLO model...")
        model, device = load_yolo_model(args.model_path)

    # Open video
    cap = cv2.VideoCapture(drone_config['video_path'])
    if not cap.isOpened():
        print(f"Error: Could not open video file")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\nVideo: {total_frames} frames at {fps:.2f} FPS")

    # Initialize SORT tracker
    sort_tracker = Sort(
        max_age=30,
        min_hits=3,
        distance_threshold=4.0,
        dt=1.0/fps,
        sigma_acc=2.5,
        sigma_pos=0.8
    )

    # Initialize video writer
    output_path = f"output/tracking_{drone_config['name']}_drone.avi"
    os.makedirs("output", exist_ok=True)
    # Use XVID codec which is more reliable
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    # Get actual video dimensions from first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, test_frame = cap.read()
    if drone_config.get('rotate_180', False) and ret:
        test_frame = cv2.rotate(test_frame, cv2.ROTATE_180)
    frame_height, frame_width = test_frame.shape[:2] if ret else (params.image_height, params.image_width)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to start

    out = cv2.VideoWriter(output_path, fourcc, fps,
                          (frame_width, frame_height))

    # Storage for all tracks
    all_tracks = {}
    track_colors = {}

    # Process frames
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Rotate frame if needed (for blue drone)
        if drone_config.get('rotate_180', False):
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        # Get frame timestamp
        if frame_idx >= len(frame_timestamps):
            print(f"Warning: Frame index {frame_idx} exceeds timestamp array")
            break

        frame_timestamp = frame_timestamps[frame_idx]

        # Sync drone pose to frame
        drone_position, drone_rotation = sync_frame_to_pose(
            frame_timestamp, pose_timestamps, positions, quaternions
        )

        # Compute transformation matrices
        R_world2opt, t_world2opt = compute_world2opt_transform(
            drone_position, drone_rotation
        )

        # Detect objects
        if not args.skip_detection:
            detections = detect_objects(model, frame, device)
        else:
            detections = []  # Load from file if needed

        # Convert detections to 3D world positions
        detections_3d = []
        detection_bboxes = []  # Keep bboxes separate
        for center, bbox in detections:
            u, v = center
            X_world = pixel_to_world_3d(
                u, v, K, params.dist_coeffs,
                R_world2opt, t_world2opt,
                params.object_z_world, params
            )
            if X_world is not None:
                # Store only [x, y, confidence] for tracking
                detections_3d.append([X_world[0], X_world[1], 0.9])
                detection_bboxes.append(bbox)

        # Update SORT tracker
        detections_array = np.array(detections_3d) if len(detections_3d) > 0 else np.empty((0, 3))
        tracks = sort_tracker.update(detections_array)

        # Visualize
        for track in tracks:
            # Track format is [x, y, track_id]
            x_world, y_world = track[0], track[1]
            track_id = int(track[2])

            # Store track history
            if track_id not in all_tracks:
                all_tracks[track_id] = []
                # Generate color for this track
                np.random.seed(track_id)
                track_colors[track_id] = tuple(map(int, np.random.randint(0, 255, 3).tolist()))

            all_tracks[track_id].append([x_world, y_world, params.object_z_world])

            # Find corresponding detection bbox
            for det_3d, bbox in zip(detections_3d, detection_bboxes):
                if abs(det_3d[0] - x_world) < 0.5 and abs(det_3d[1] - y_world) < 0.5:
                    x1, y1, x2, y2 = map(int, bbox)
                    color = track_colors[track_id]

                    # Draw bounding box
                    draw_dashed_rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Draw track ID and info
                    label = f"ID:{track_id}"
                    cv2.putText(frame, label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Draw world position
                    pos_label = f"({x_world:.1f}, {y_world:.1f})m"
                    cv2.putText(frame, pos_label, (x1, y2+20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    break

        # Add frame info
        info_text = f"Frame: {frame_idx}/{total_frames} | Tracks: {len(tracks)}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Write frame
        out.write(frame)

        # Display progress
        if frame_idx % 100 == 0:
            print(f"Processed frame {frame_idx}/{total_frames}")

        frame_idx += 1

    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n✓ Tracking complete for {drone_config['name']} drone")
    print(f"✓ Output saved to {output_path}")
    print(f"✓ Total tracks: {len(all_tracks)}")

    return all_tracks

def main():
    parser = argparse.ArgumentParser(description='Multi-target tracking with ULG support')
    parser.add_argument('--drone', type=str, default='both',
                        choices=['blue', 'white', 'both'],
                        help='Which drone to process')
    parser.add_argument('--skip-detection', action='store_true',
                        help='Skip YOLO detection and use cached detections')
    parser.add_argument('--model-path', type=str,
                        default='data/models/model_- 28 october 2025 11_48.pt',
                        help='Path to YOLO model')

    args = parser.parse_args()

    # Base path for the multi-view dataset
    base_path = Path("data/multi-view-dataset")

    # Configure drones
    drone_configs = []

    if args.drone in ['blue', 'both']:
        blue_config = {
            'name': 'blue',
            'ulg_path': str(base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"),
            'video_path': str(base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"),
            'metadata_path': str(base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"),
            'rotate_180': True  # Blue drone camera is upside down
        }
        drone_configs.append(blue_config)

    if args.drone in ['white', 'both']:
        white_config = {
            'name': 'white',
            'ulg_path': str(base_path / "data_white_drone/log_42_2025-12-17-15-34-42.ulg"),
            'video_path': str(base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/stream.mp4"),
            'metadata_path': str(base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/metadata.jsonl"),
            'rotate_180': False
        }
        drone_configs.append(white_config)

    # Process each drone
    results = {}
    for drone_config in drone_configs:
        tracks = process_drone(args, drone_config)
        if tracks is not None:
            results[drone_config['name']] = tracks

    # Save combined results
    if len(results) > 0:
        output_file = "output/tracking_results_multi_view.npz"
        np.savez(output_file, **results)
        print(f"\n✓ Combined results saved to {output_file}")

    print("\n" + "="*60)
    print("Multi-view tracking complete!")
    print("="*60)

if __name__ == "__main__":
    main()