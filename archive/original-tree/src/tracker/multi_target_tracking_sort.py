import numpy as np
import cv2
import sys
import os
import json
import struct
import sqlite3
from pathlib import Path
import argparse
from ultralytics import YOLO
import torch

# Import SORT modules from current directory
from sort_multi_tracker_implementation import Sort

class Params:
    pass

def get_default_params():
    params = Params()
    params.sigma_acc = 3.0 # Accelerometer noise standard deviation (permite mudanças rápidas)
    params.sigma_cam = 3.0 # Pixel noise standard deviation (confia mais nas medições)

    # Object height and ENU frame origin offset
    params.object_height = 0.0  # Height above ground in meters
    params.origin_height_above_ground = 0.56  # ENU origin is 0.56m above ground
    params.ground_z = -params.origin_height_above_ground  # Ground plane Z in ENU frame = -0.56
    params.object_z_world = params.ground_z + params.object_height  # Object Z in ENU = -0.56 + 0.85 = 0.29

    # Camera calibration parameters (picam_gs)
    params.image_width = 1280
    params.image_height = 960
    params.fx = 1592.257037
    params.fy = 1513.221924
    params.cx = 640.451350
    params.cy = 434.127426

    # Distortion coefficients (k1, k2, p1, p2, k3)
    params.dist_coeffs = np.array([-0.494101, 0.262606, 0.000923, -0.002056, 0.000000])

    return params

def construct_transform(R, t):
    t = t.reshape(3, 1)
    T = np.vstack([np.hstack([R, t]), np.array([[0, 0, 0, 1]])])
    return T

# Camera transformation matrices (provided by user)
R_opt2cam = np.array([
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0]
])
t_opt2cam = np.array([0, 0, 0])

deg = np.pi / 180.0
alpha = -10.0 * deg  # 10 degrees

R_cam2body = np.array([
    [np.cos(alpha),  0,  np.sin(alpha)],
    [0,              1,  0            ],
    [-np.sin(alpha), 0,  np.cos(alpha)]
])
t_cam2body = np.array([0.135, 0.0, 0.09])  # in meters, in body frame

def get_transform_body2optical():
    T_cam2body = construct_transform(R_cam2body, t_cam2body)
    T_opt2cam = construct_transform(R_opt2cam, t_opt2cam)

    T_opt2body = T_cam2body @ T_opt2cam  # opt -> body
    T_body2opt = np.linalg.inv(T_opt2body)
    return T_body2opt

def get_intrinsic_matrix(transform_params):
    t = transform_params
    K = np.array([[t.fx, 0.0, t.cx],
                  [0.0, t.fy, t.cy],
                  [0.0, 0.0, 1.0]])
    return K

def undistort_points(points, K_original, dist_coeffs):
    """
    Remove lens distortion from pixel coordinates
    Args:
        points: Nx2 array of pixel coordinates
        K_original: 3x3 camera matrix
        dist_coeffs: distortion coefficients
    Returns:
        undistorted points in normalized coordinates then reprojected
    """
    if len(points) == 0:
        return points

    # Reshape for cv2.undistortPoints
    points = np.array(points).reshape(-1, 1, 2).astype(np.float32)

    # Undistort points (returns normalized coordinates)
    points_undistorted = cv2.undistortPoints(points, K_original, dist_coeffs, P=K_original)

    # Reshape back
    return points_undistorted.reshape(-1, 2)

def quaternion_to_rotation_matrix(q):
    """
    Convert quaternion [w, x, y, z] to rotation matrix
    """
    w, x, y, z = q

    R = np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ])

    return R

def slerp(q0, q1, t):
    """
    Spherical Linear Interpolation between two quaternions
    Args:
        q0: initial quaternion [w, x, y, z]
        q1: final quaternion [w, x, y, z]
        t: interpolation factor [0, 1]
    Returns:
        interpolated quaternion
    """
    # Normalize quaternions
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)

    # Calculate dot product
    dot = np.dot(q0, q1)

    # If dot product is negative, negate q1 to take the shorter path
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    # If quaternions are very close, use linear interpolation
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)

    # Calculate angle between quaternions
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * t

    # Calculate interpolated quaternion
    q2 = q1 - q0 * dot
    q2 = q2 / np.linalg.norm(q2)

    result = q0 * np.cos(theta) + q2 * np.sin(theta)
    return result / np.linalg.norm(result)  # Renormalize to ensure unit quaternion

def load_frame_timestamps(metadata_path):
    """Load frame timestamps from metadata.jsonl file

    Args:
        metadata_path: path to metadata.jsonl file (JSONL format, one JSON per line)

    Returns:
        numpy array of timestamps in nanoseconds (server_capture_utc_ns)
    """
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    return np.array(timestamps)

def load_rosbag_poses(rosbag_path):
    """
    Load drone poses directly from rosbag file using manual CDR parsing
    Returns: timestamps, positions, quaternions (already in ENU frame)
    """
    timestamps = []
    positions = []
    quaternions = []

    # Open the SQLite database
    db_path = Path(rosbag_path) / "rosbag_corrected_0.db3"
    print(f"✓ Loading from rosbag: {db_path}")

    if not db_path.exists():
        print(f"✗ Error: Database file not found: {db_path}")
        return np.array([]), np.array([]), np.array([])

    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Get topic ID
    cursor.execute("SELECT id FROM topics WHERE name='/kiss/aspnpvt'")
    result = cursor.fetchone()
    if not result:
        print("✗ Error: /kiss/aspnpvt topic not found in rosbag")
        conn.close()
        return np.array([]), np.array([]), np.array([])

    topic_id = result[0]
    print(f"✓ Found /kiss/aspnpvt topic (id={topic_id})")

    # Read all messages
    cursor.execute("SELECT timestamp, data FROM messages WHERE topic_id = ?", (topic_id,))
    messages = cursor.fetchall()
    print(f"✓ Found {len(messages)} messages")

    # Manual CDR parsing with correct offsets
    # After analysis, the offsets are:
    # - Position (p1, p2, p3): offset 60 (3x float64)
    # - Velocity (v1, v2, v3): offset 84 (3x float64)
    # - Quaternion (w, x, y, z): offset 108 (4x float64)

    POSITION_OFFSET = 60
    QUATERNION_OFFSET = 108

    for i, (timestamp, data) in enumerate(messages):
        try:
            # Extract timestamp from CDR header section
            sec, nanosec = struct.unpack_from('<II', data, 4)
            msg_timestamp = sec * 1_000_000_000 + nanosec

            # Extract position (ENU coordinates)
            p1, p2, p3 = struct.unpack_from('<ddd', data, POSITION_OFFSET)

            # Extract quaternion [w, x, y, z]
            qw, qx, qy, qz = struct.unpack_from('<dddd', data, QUATERNION_OFFSET)

            timestamps.append(msg_timestamp)
            positions.append(np.array([p1, p2, p3]))
            quaternions.append(np.array([qw, qx, qy, qz]))

            if i == 0:
                print(f"\n✓ First message parsed:")
                print(f"  Position: [{p1:.3f}, {p2:.3f}, {p3:.3f}]")
                print(f"  Quaternion: [{qw:.3f}, {qx:.3f}, {qy:.3f}, {qz:.3f}]")
                print(f"  Quaternion norm: {np.linalg.norm([qw, qx, qy, qz]):.4f}")

        except Exception as e:
            print(f"✗ Error parsing message {i}: {e}")
            continue

    conn.close()

    print(f"\n✓ Loaded {len(timestamps)} poses from rosbag")
    print(f"✓ Data already in ENU frame (no transformation needed)")
    if len(timestamps) > 0:
        print(f"  First position: {positions[0]}")
        print(f"  Last position: {positions[-1]}")

    return np.array(timestamps), np.array(positions), np.array(quaternions)

def sync_frame_to_pose(frame_timestamp, pose_timestamps, positions, quaternions):
    """
    Interpolate drone pose for a given frame timestamp
    Uses linear interpolation for position and SLERP for quaternion
    Returns: position (3,), rotation matrix (3x3) - already in ENU frame
    """
    # Edge case: timestamp before the first pose
    if frame_timestamp <= pose_timestamps[0]:
        position = positions[0]
        quaternion = quaternions[0]
        rotation_matrix = quaternion_to_rotation_matrix(quaternion)
        return position, rotation_matrix

    # Edge case: timestamp after the last pose
    if frame_timestamp >= pose_timestamps[-1]:
        position = positions[-1]
        quaternion = quaternions[-1]
        rotation_matrix = quaternion_to_rotation_matrix(quaternion)
        return position, rotation_matrix

    # Find adjacent indices
    idx_after = np.searchsorted(pose_timestamps, frame_timestamp)
    idx_before = idx_after - 1

    # Get adjacent timestamps and data
    t0 = pose_timestamps[idx_before]
    t1 = pose_timestamps[idx_after]
    p0 = positions[idx_before]
    p1 = positions[idx_after]
    q0 = quaternions[idx_before]
    q1 = quaternions[idx_after]

    # Calculate interpolation factor
    alpha = (frame_timestamp - t0) / (t1 - t0)

    # Interpolate position (linear)
    position = p0 + alpha * (p1 - p0)

    # Interpolate quaternion (SLERP)
    quaternion = slerp(q0, q1, alpha)

    # Convert to rotation matrix
    rotation_matrix = quaternion_to_rotation_matrix(quaternion)

    # Data already in ENU frame - no transformation needed
    return position, rotation_matrix

def load_yolo_model(model_path):
    """Load YOLO model and move to GPU"""
    model = YOLO(model_path)

    # Use MPS (Metal Performance Shaders) for Mac GPU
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

def draw_dashed_rectangle(img, pt1, pt2, color, thickness=1, dash_length=10):
    """
    Draw a dashed rectangle on the image.

    Args:
        img: Image to draw on
        pt1: Top-left corner (x1, y1)
        pt2: Bottom-right corner (x2, y2)
        color: BGR color tuple
        thickness: Line thickness
        dash_length: Length of each dash segment
    """
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])

    def draw_dashed_line(img, start, end, color, thickness, dash_length):
        """Draw a dashed line from start to end"""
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

            # Check if we've passed the end point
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

    # Draw the four sides of the rectangle
    draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_length)  # Top
    draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_length)  # Right
    draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_length)  # Bottom
    draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_length)  # Left


def detect_objects(model, frame, device, confidence_threshold=0.5):
    """
    Detect objects in frame using YOLO with aggressive NMS to avoid duplicate detections
    Returns: list of tuples (center, bbox) where center is [u, v] and bbox is [x1, y1, x2, y2]
    """
    # Use more aggressive NMS parameters to avoid nested/duplicate boxes
    results = model(frame,
                   device=device,
                   verbose=False,
                   iou=0.25,      # More aggressive than default 0.45 - removes boxes with IoU > 25%
                   conf=0.5,      # Higher confidence threshold (default 0.25) - filters weak detections
                   max_det=50)    # Limit maximum detections per frame
    detections = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf >= confidence_threshold:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                # Calculate center
                u = (x1 + x2) / 2.0
                v = y2
                center = np.array([u, v])
                bbox = np.array([x1, y1, x2, y2])
                detections.append((center, bbox))

    return detections

def compute_world2opt_transform(drone_position, drone_rotation_matrix):
    """
    Compute transformation from world frame to optical frame
    p_opt = R_world2opt * p_world + t_world2opt
    """

    # 1) body -> world (PX4 normalmente dá quaternion de body->world)
    R_body2world = drone_rotation_matrix
    t_body2world = drone_position
    T_body2world = construct_transform(R_body2world, t_body2world)

    # 2) cam -> body
    T_cam2body = construct_transform(R_cam2body, t_cam2body)

    # 3) opt -> cam
    T_opt2cam = construct_transform(R_opt2cam, t_opt2cam)

    # 4) opt -> world
    T_opt2world = T_body2world @ T_cam2body @ T_opt2cam

    # 5) world -> opt = inversa
    T_world2opt = np.linalg.inv(T_opt2world)

    R_world2opt = T_world2opt[:3, :3]
    t_world2opt = T_world2opt[:3, 3]

    return T_world2opt, R_world2opt, t_world2opt


def compute_extrinsics_jacobian(K, R, t, Xw):
    pc = R @ Xw + t
    Xc, Yc, Zc = pc
    fx, fy = K[0,0], K[1,1]

    # 2x3 projection Jacobian wrt (Xc, Yc, Zc)
    J_proj = np.array([
        [fx/Zc, 0.0,   -fx*Xc/(Zc**2)],
        [0.0,   fy/Zc, -fy*Yc/(Zc**2)]
    ])

    # Skew-symmetric of pc
    S = np.array([
        [0.0,  -Zc,   Yc],
        [Zc,    0.0, -Xc],
        [-Yc,   Xc,   0.0]
    ])

    J_rot = - J_proj @ S      # 2x3 wrt delta_theta
    J_trans = J_proj          # 2x3 wrt delta_t
    J = np.hstack([J_rot, J_trans])  # 2x6

    # Also return the projected pixel if useful
    u = fx * Xc / Zc + K[0,2]
    v = fy * Yc / Zc + K[1,2]
    return J, J_proj, np.array([u, v])

def pixel_to_world_3d(pixel_coords, K, R_world2opt, t_world2opt, object_z_world):
    """
    Convert pixel coordinates to 3D world position using ray-plane intersection

    Args:
        pixel_coords: [u, v] pixel coordinates (undistorted)
        K: 3x3 camera intrinsic matrix
        R_world2opt: 3x3 rotation matrix from world to optical frame
        t_world2opt: 3x1 translation vector from world to optical frame
        object_z_world: Z coordinate of object plane in world frame (meters)

    Returns:
        [x_world, y_world] position in world coordinates (East-North), or None if invalid
    """
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    u, v = pixel_coords[0], pixel_coords[1]

    # 1. Convert pixel to ray direction in optical frame
    d_opt = np.array([
        (u - cx) / fx,
        (v - cy) / fy,
        1.0
    ])

    # 2. Transform to world frame
    R_opt2world = R_world2opt.T
    C_world = -R_opt2world @ t_world2opt  # Camera center in world frame
    ray_world = R_opt2world @ d_opt  # Ray direction in world frame

    # 3. Intersect ray with plane Z = object_z_world
    if np.abs(ray_world[2]) < 1e-6:
        # Ray nearly parallel to ground plane
        return None

    # Compute intersection parameter
    lambda_ = (object_z_world - C_world[2]) / ray_world[2]

    # Validate intersection is in front of camera
    if lambda_ <= 0:
        return None

    # Valid intersection
    Xw = C_world + lambda_ * ray_world
    return Xw[:2]  # Return only [x, y] in world coordinates

class EKFTracker:
    def __init__(self, params: Params):
        self.params = params
        self.state = np.zeros(4)
        self.covariance = np.diag([500.0, 500.0, 100.0, 100.0])  # Alta incerteza inicial para convergência rápida
        self.Rcam = params.sigma_cam * np.eye(2)
        self.Qacc = params.sigma_acc * np.eye(2)
        self.K = get_intrinsic_matrix(params)

    def reset(self, y, R, t):
        """
        Initialize tracker state from pixel observation using ray-plane intersection.

        Args:
            y: Pixel coordinates [u, v] (undistorted)
            R: Rotation matrix R_world2opt (world to optical frame)
            t: Translation vector t_world2opt
        """
        fx, fy = self.K[0,0], self.K[1,1]
        cx, cy = self.K[0,2], self.K[1,2]
        u, v = y[0], y[1]

        # 1. Convert pixel to ray direction in optical frame (normalized coordinates)
        d_opt = np.array([
            (u - cx) / fx,
            (v - cy) / fy,
            1.0
        ])

        # 2. Transform to world frame
        # R, t define world→opt: p_opt = R @ p_world + t
        # Inverse: p_world = R.T @ (p_opt - t)
        R_opt2world = R.T
        C_world = -R_opt2world @ t  # Camera center in world frame
        ray_world = R_opt2world @ d_opt  # Ray direction in world frame

        # 3. Intersect ray with plane Z = Z_obj in world frame (ENU)
        Z_obj_world = self.params.object_z_world  # = ground_z + object_height = -0.56 + 0.85 = 0.29

        # Check for degenerate cases
        if np.abs(ray_world[2]) < 1e-6:
            # Ray nearly parallel to ground plane
            print(f"Warning: Ray nearly parallel to target plane (ray_world[2] = {ray_world[2]:.6f})")
            print(f"  Using fallback initialization at camera XY projection")
            # Fallback: project camera center onto ground plane
            self.state[:2] = C_world[:2]
        else:
            # Compute intersection parameter
            lambda_ = (Z_obj_world - C_world[2]) / ray_world[2]

            # Validate intersection is in front of camera
            if lambda_ <= 0:
                print(f"Warning: Intersection behind camera (lambda = {lambda_:.3f})")
                print(f"  C_world[2] = {C_world[2]:.3f}, Z_obj_world = {Z_obj_world:.3f}, ray_world[2] = {ray_world[2]:.3f}")
                print(f"  Using fallback initialization at camera XY projection")
                # Fallback: project camera center onto ground plane
                self.state[:2] = C_world[:2]
            else:
                # Valid intersection
                Xw = C_world + lambda_ * ray_world
                self.state[:2] = Xw[:2]

                # Optional: validate reasonable distance
                if lambda_ > 100.0:  # More than 100 units along ray
                    print(f"Warning: Very large intersection distance (lambda = {lambda_:.3f})")

        # Initialize velocity to zero
        self.state[2:] = 0.0

        # Reset covariance - alta incerteza inicial para convergência muito rápida
        self.covariance = np.diag([500.0, 500.0, 100.0, 100.0])  # Alta incerteza em posição e velocidade

    def predict(self, dt):
        F = np.array([[1.0, 0.0, dt, 0.0],
                      [0.0, 1.0, 0.0, dt],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]])
        G = np.array([[dt * dt / 2.0, 0.0],
                      [0.0, dt * dt / 2.0],
                      [dt, 0.0],
                      [0.0, dt]])
        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + G @ self.Qacc @ G.T

    def update(self, y, Rot, t, Sigma, debug=False):
        # Update this to use UKF
        Xw = np.array([self.state[0], self.state[1], self.params.object_z_world])
        J_ext, J_proj, y_pred = compute_extrinsics_jacobian(self.K, Rot, t, Xw)
        H = J_proj @ Rot[:, :2] @ np.array([[1.0, 0.0, 0.0, 0.0],
                                            [0.0, 1.0, 0.0, 0.0]])
        error = y - y_pred

        # Componentes da inovação
        S_state = H @ self.covariance @ H.T
        S_ext = J_ext @ Sigma @ J_ext.T
        S = S_state + S_ext + self.Rcam

        K_kalman = self.covariance @ H.T @ np.linalg.inv(S)

        if debug:
            print(f"\n=== UPDATE DEBUG ===")
            print(f"Error (pixels): {error}")
            print(f"Error norm: {np.linalg.norm(error):.2f}")
            print(f"S_state (covariance contrib): \n{S_state}")
            print(f"S_ext (pose uncertainty contrib): \n{S_ext}")
            print(f"Rcam (measurement noise): \n{self.Rcam}")
            print(f"S total: \n{S}")
            print(f"Kalman gain K: \n{K_kalman}")
            print(f"State correction: {K_kalman @ error}")

        self.state = self.state + K_kalman @ error
        I = np.eye(4)
        self.covariance = (I - K_kalman @ H) @ self.covariance


def save_detections(detections_dict, output_path):
    """
    Save detections to file
    Args:
        detections_dict: dict mapping frame_idx -> {'centers': [...], 'bboxes': [...]}
        output_path: path to save detections
    """
    # Convert to arrays for saving
    frame_indices = []
    all_detections = []
    all_bboxes = []
    detection_counts = []

    for frame_idx in sorted(detections_dict.keys()):
        data = detections_dict[frame_idx]
        centers = data['centers']
        bboxes = data['bboxes']
        frame_indices.append(frame_idx)
        detection_counts.append(len(centers))
        all_detections.extend(centers)
        all_bboxes.extend(bboxes)

    np.savez(output_path,
             frame_indices=np.array(frame_indices),
             detection_counts=np.array(detection_counts),
             detections=np.array(all_detections) if len(all_detections) > 0 else np.array([]),
             bboxes=np.array(all_bboxes) if len(all_bboxes) > 0 else np.array([]))
    print(f"✓ Saved detections to {output_path}")

def load_detections(detections_path):
    """
    Load detections from file
    Returns:
        dict mapping frame_idx -> {'centers': [...], 'bboxes': [...]}
    """
    data = np.load(detections_path)
    frame_indices = data['frame_indices']
    detection_counts = data['detection_counts']
    all_detections = data['detections']
    all_bboxes = data['bboxes']

    detections_dict = {}
    det_idx = 0
    for frame_idx, count in zip(frame_indices, detection_counts):
        if count > 0:
            centers = all_detections[det_idx:det_idx + count]
            bboxes = all_bboxes[det_idx:det_idx + count]
            detections_dict[int(frame_idx)] = {
                'centers': [c for c in centers],
                'bboxes': [b for b in bboxes]
            }
            det_idx += count
        else:
            detections_dict[int(frame_idx)] = {'centers': [], 'bboxes': []}

    print(f"✓ Loaded detections from {detections_path}")
    print(f"  Total frames with detections: {len([k for k, v in detections_dict.items() if len(v['centers']) > 0])}")
    return detections_dict

def main():
    """Main tracking loop integrating YOLO detections with EKF tracker"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Multi-target tracking with YOLO and EKF')
    parser.add_argument('--skip-detection', action='store_true',
                       help='Skip YOLO detection and load pre-computed detections')
    parser.add_argument('--detections-file', type=str, default='detections.npz',
                       help='Path to detections file (for loading or saving)')
    args = parser.parse_args()

    # Configuration
    # Now that the script is in src/tracker/, adjust the path to data/ (go up 2 levels)
    BASE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data/Sportcomplex_hallcd_71125/flying_1")
    VIDEO_PATH = os.path.join(BASE_PATH, "recording/stream.mp4")
    ROSBAG_PATH = os.path.join(BASE_PATH, "rosbag_corrected")
    TIMESTAMPS_PATH = os.path.join(BASE_PATH, "recording/metadata.jsonl")
    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data/models/model_- 28 october 2025 11_48.pt")

    # Create output directory based on video/dataset name
    dataset_name = os.path.basename(BASE_PATH)  # e.g., "flying_1"
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output", dataset_name)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")

    print("Loading data...")

    # Resolve detections file path (use OUTPUT_DIR if not absolute path)
    if os.path.isabs(args.detections_file):
        detections_file_path = args.detections_file
    else:
        detections_file_path = os.path.join(OUTPUT_DIR, args.detections_file)

    # Load or prepare for detections
    if args.skip_detection:
        print(f"Skipping YOLO detection, loading from {detections_file_path}...")
        saved_detections = load_detections(detections_file_path)
        yolo_model = None
        device = None
    else:
        print("Loading YOLO model...")
        yolo_model, device = load_yolo_model(MODEL_PATH)
        saved_detections = None

    # Load frame timestamps
    print("Loading frame timestamps...")
    frame_timestamps = load_frame_timestamps(TIMESTAMPS_PATH)
    print(f"Loaded {len(frame_timestamps)} frame timestamps")

    # Load telemetry from rosbag
    print("\nLoading telemetry from rosbag...")
    pose_timestamps, positions, quaternions = load_rosbag_poses(ROSBAG_PATH)

    if len(pose_timestamps) == 0:
        print("ERROR: No poses loaded from rosbag!")
        return

    # Initialize parameters
    params = get_default_params()

    # Get original camera matrix for undistorting points
    K_original = get_intrinsic_matrix(params)

    # Open video first to get FPS
    print("Opening video...")
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {total_frames} frames @ {fps} fps, {width}x{height}")

    # Initialize SORT multi-object tracker
    # Parameters tuned for tracking people in gym environment with fast movements
    sort_tracker = Sort(
        max_age=30,           # Keep tracks for 30 frames without detection
        min_hits=3,           # Require 3 detections to confirm track
        distance_threshold=4.0,  # Maximum 4 meters for association (increased for fast movements)
        dt=1.0/fps,          # Use actual frame rate
        sigma_acc=2.5,       # Acceleration noise (m/s^2) - increased to allow rapid changes
        sigma_pos=0.8,       # Position measurement noise (m) - increased for better responsiveness
        outlier_threshold=8.0  # Outlier rejection threshold - increased to accept rapid movements
    )

    # Create output video writer
    output_video_path = os.path.join(OUTPUT_DIR, "tracking_output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    print(f"Output video: {output_video_path}")

    # Tracking state for multiple objects
    Sigma = 0.1 * np.eye(6)  # Uncertainty in drone pose
    tracks_history = {}  # Dictionary to store history per track ID
    trajectories_3d = {}  # Dictionary to store 3D trajectories per track ID
    track_colors = {}  # Dictionary to store colors per track ID
    frame_idx = 0
    prev_timestamp = None
    next_color_idx = 0  # For assigning unique colors to tracks

    # Define color palette for tracks (BGR format)
    color_palette = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (128, 255, 0),  # Light Green
        (255, 128, 0),  # Light Blue
        (128, 0, 255),  # Purple
        (0, 128, 255)   # Orange
    ]

    # Camera latency: frame timestamp represents when frame arrived at system,
    # but image was captured 0.1s earlier (capture + processing + transfer)
    CAMERA_LATENCY = 0.05e9  # 0.1 seconds in nanoseconds

    # Storage for detections (if running YOLO, save for later use)
    detections_to_save = {} if not args.skip_detection else None

    print("Starting tracking loop...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Get frame timestamp
        if frame_idx >= len(frame_timestamps):
            break
        frame_timestamp = frame_timestamps[frame_idx]

        # Compute dt
        if prev_timestamp is not None:
            dt = (frame_timestamp - prev_timestamp) / 1e9  # Convert ns to seconds
        else:
            dt = 1.0 / fps  # Use nominal fps for first frame

        # Compensate for camera latency: frame was actually captured 0.1s before timestamp
        actual_capture_time = frame_timestamp - CAMERA_LATENCY

        # Get drone pose for the actual capture time (not arrival time)
        drone_position, drone_rotation = sync_frame_to_pose(
            actual_capture_time, pose_timestamps, positions, quaternions
        )

        # Compute world to optical transformation
        T_world2opt, R_world2opt, t_world2opt = compute_world2opt_transform(
            drone_position, drone_rotation
        )

        # Flip image horizontally to correct mirroring
        frame_flipped = cv2.flip(frame, 1)  # 1 = horizontal flip

        # Get detections: either run YOLO or load from saved file
        if args.skip_detection:
            # Use pre-computed detections
            saved_data = saved_detections.get(frame_idx, {'centers': [], 'bboxes': []})
            detections = saved_data['centers']
            bboxes_distorted = saved_data['bboxes']
            if frame_idx % 10 == 0:
                print(f"Frame {frame_idx}/{total_frames}: Loaded {len(detections)} detections")
        else:
            # Detect objects in flipped frame (with distortion)
            if frame_idx % 10 == 0:
                print(f"Frame {frame_idx}/{total_frames}: Running YOLO detection...")
            yolo_results = detect_objects(yolo_model, frame_flipped, device, confidence_threshold=0.5)

            # Separate centers and bboxes
            detections_distorted = [r[0] for r in yolo_results]  # centers
            bboxes_distorted = [r[1] for r in yolo_results]  # bounding boxes

            # Undistort detection coordinates (only centers)
            if len(detections_distorted) > 0:
                detections = undistort_points(detections_distorted, K_original, params.dist_coeffs)
            else:
                detections = []

            # Save detections for later use (centers undistorted + bboxes distorted)
            detections_to_save[frame_idx] = {
                'centers': detections,
                'bboxes': bboxes_distorted
            }

        # Create visualization frame (use flipped frame)
        vis_frame = frame_flipped.copy()

        # Draw bounding boxes BEFORE undistort (bbox coords are in distorted space)
        if len(bboxes_distorted) > 0:
            for bbox in bboxes_distorted:
                # Draw dashed bounding box in red
                draw_dashed_rectangle(vis_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                                     color=(0, 0, 255), thickness=2, dash_length=8)

        vis_frame = cv2.undistort(vis_frame, K_original, params.dist_coeffs)

        R_world2opt_vec, _ = cv2.Rodrigues(R_world2opt)

        # Define reference points in ENU coordinates (already account for origin offset)
        # Tatami corners (blue)
        tatami_points = [
            [8.918, -1.396, -0.489],   # closest
            [8.629, 10.628, -0.477],   # closest to window and mirror
            [19.900, -1.127, -0.650],  # distant from window and mirror
            [19.585, 10.709, -0.566]   # distant from door and mirror
        ]

        # Window points (yellow)
        window_points = [
            [-1.783, 11.847, 0.756],  # bottom left
            [1.219, 11.999, 0.623],   # bottom right
            [1.157, 11.979, 3.215]    # top right
        ]

        table_points = [
            [16.370, -4.410, 0.375],  # bottom left
            [22.258, -4.158, 0.351],   # bottom right
        ]

        # Project and draw tatami corners in blue
        for i, point in enumerate(tatami_points):
            projected, _ = cv2.projectPoints(np.array([point]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)
            px, py = int(projected[0][0][0]), int(projected[0][0][1])

            if 0 < px < width and 0 < py < height:
                cv2.circle(vis_frame, (px, py), 8, (255, 0, 0), 2)  # Blue for tatami
                cv2.putText(vis_frame, f"T{i+1}", (px+10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        # Project and draw table corners in blue
        for i, point in enumerate(table_points):
            projected, _ = cv2.projectPoints(np.array([point]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)
            px, py = int(projected[0][0][0]), int(projected[0][0][1])

            if 0 < px < width and 0 < py < height:
                cv2.circle(vis_frame, (px, py), 8, (255, 0, 0), 2)  # Blue for tatami
                cv2.putText(vis_frame, f"T{i+1}", (px+10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # Project and draw window points in yellow
        for i, point in enumerate(window_points):
            projected, _ = cv2.projectPoints(np.array([point]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)
            px, py = int(projected[0][0][0]), int(projected[0][0][1])

            if 0 < px < width and 0 < py < height:
                cv2.circle(vis_frame, (px, py), 8, (0, 255, 255), 2)  # Yellow for window
                cv2.putText(vis_frame, f"W{i+1}", (px+10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Original test point (green)
        projected_points, _ = cv2.projectPoints(np.array([[22.2, -4.7, params.object_z_world]]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)

        if((int(projected_points[0][0][0]) > 0 and int(projected_points[0][0][0]) < width) and (int(projected_points[0][0][1]) > 0 and int(projected_points[0][0][1]) < height)):
            cv2.circle(vis_frame, (int(projected_points[0][0][0]), int(projected_points[0][0][1])), 8, (0, 255, 0), 2)



        # Convert all detections to 3D world positions for SORT
        detections_3d = []
        K = get_intrinsic_matrix(params)

        for i, detection_2d in enumerate(detections):
            # Convert pixel to 3D world position
            world_pos = pixel_to_world_3d(
                detection_2d, K, R_world2opt, t_world2opt, params.object_z_world
            )
            if world_pos is not None:
                # Add confidence score (use 1.0 for now, could use YOLO confidence)
                confidence = 1.0
                detections_3d.append([world_pos[0], world_pos[1], confidence])

        # Convert to numpy array for SORT
        if len(detections_3d) > 0:
            detections_3d = np.array(detections_3d)
        else:
            detections_3d = np.empty((0, 3))

        # Update SORT tracker with 3D detections
        tracks = sort_tracker.update(detections_3d, dt=dt)

        # Process and visualize active tracks
        for track in tracks:
            track_id = int(track[2])
            x_world, y_world = track[0], track[1]

            # Assign color to new tracks
            if track_id not in track_colors:
                track_colors[track_id] = color_palette[next_color_idx % len(color_palette)]
                next_color_idx += 1
                trajectories_3d[track_id] = []
                print(f"New track started: ID {track_id}")

            # Store 3D position in trajectory
            pos_3d = np.array([x_world, y_world, params.object_z_world])
            trajectories_3d[track_id].append(pos_3d)

            # Project 3D position back to 2D for visualization
            Pc = R_world2opt @ pos_3d + t_world2opt
            uv = K @ Pc
            uv = uv[:2] / uv[2]
            u_vis, v_vis = int(uv[0]), int(uv[1])

            # Get track color
            color = track_colors[track_id]

            # Draw tracked position
            if 0 <= u_vis < width and 0 <= v_vis < height:
                # Draw circle for current position
                cv2.circle(vis_frame, (u_vis, v_vis), 8, color, 2)

                # Get velocity from tracker state
                tracker = sort_tracker.get_tracker_by_id(track_id)
                if tracker is not None:
                    vx, vy = tracker.kf.x[2, 0], tracker.kf.x[3, 0]  # velocity in m/s
                    speed = np.sqrt(vx**2 + vy**2)

                    # Draw compact info box
                    box_x = u_vis + 12
                    box_y = v_vis - 8
                    box_w = 110
                    box_h = 40

                    # Draw semi-transparent box
                    overlay = vis_frame.copy()
                    cv2.rectangle(overlay, (box_x, box_y-box_h), (box_x+box_w, box_y), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.3, vis_frame, 0.7, 0, vis_frame)

                    # Draw text in box
                    cv2.putText(vis_frame, f"ID:{track_id}", (box_x+3, box_y-26),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(vis_frame, f"P:({x_world:.1f},{y_world:.1f})m", (box_x+3, box_y-14),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)
                    cv2.putText(vis_frame, f"V:{speed:.1f}m/s", (box_x+3, box_y-2),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)
                else:
                    # Fallback to simple display if tracker not found
                    cv2.putText(vis_frame, f"ID:{track_id}", (u_vis+10, v_vis-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.putText(vis_frame, f"({x_world:.1f},{y_world:.1f})m",
                               (u_vis+10, v_vis+10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # Draw trajectory for this track
            if len(trajectories_3d[track_id]) > 1:
                # Get last 50 points for this track
                recent_points = trajectories_3d[track_id][-50:]

                # Reproject trajectory points to 2D
                traj_2d = []
                for pt_3d in recent_points:
                    pc = R_world2opt @ pt_3d + t_world2opt
                    uv_traj = K @ pc
                    uv_traj = uv_traj[:2] / uv_traj[2]
                    traj_2d.append((int(uv_traj[0]), int(uv_traj[1])))

                # Draw trajectory lines
                for i in range(len(traj_2d)-1):
                    # Check if both points are within frame bounds
                    if (0 <= traj_2d[i][0] < width and 0 <= traj_2d[i][1] < height and
                        0 <= traj_2d[i+1][0] < width and 0 <= traj_2d[i+1][1] < height):
                        cv2.line(vis_frame, traj_2d[i], traj_2d[i+1], color, 2)

        # Print progress
        if frame_idx % 10 == 0:
            active_tracks = len(tracks)
            print(f"Frame {frame_idx}/{total_frames}: {len(detections)} detections, {active_tracks} active tracks")

        # Draw info text
        cv2.putText(vis_frame, f"Frame: {frame_idx}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis_frame, f"Active Tracks: {len(tracks)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis_frame, f"Total Tracks Created: {sort_tracker.total_tracks_created}",
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Write frame to output video
        out_video.write(vis_frame)

        frame_idx += 1
        prev_timestamp = frame_timestamp

    cap.release()
    out_video.release()

    print(f"\nTracking completed! Processed {frame_idx} frames")
    print(f"Total tracks created: {sort_tracker.total_tracks_created}")
    print(f"Active tracks at end: {len(sort_tracker.trackers)}")

    # Save detections if we ran YOLO
    if detections_to_save is not None:
        save_detections(detections_to_save, detections_file_path)

    # Save tracking results (multi-track format)
    output_path = os.path.join(OUTPUT_DIR, "tracking_results_multi.npz")

    # Convert trajectories dictionary to saveable format
    all_track_ids = []
    all_positions = []
    all_trajectory_lengths = []

    for track_id, trajectory in trajectories_3d.items():
        if len(trajectory) > 0:
            all_track_ids.append(track_id)
            all_positions.extend(trajectory)
            all_trajectory_lengths.append(len(trajectory))

    if len(all_track_ids) > 0:
        np.savez(output_path,
                 track_ids=np.array(all_track_ids),
                 trajectory_lengths=np.array(all_trajectory_lengths),
                 positions=np.array(all_positions))
        print(f"Multi-track results saved to {output_path}")
        print(f"Output video saved to {output_video_path}")
    else:
        print("No tracks found, no results to save")

    return trajectories_3d


if __name__ == "__main__":
    main()