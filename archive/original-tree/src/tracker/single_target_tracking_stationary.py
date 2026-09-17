import numpy as np
import cv2
import os
import json
import struct
import sqlite3
from pathlib import Path
from ultralytics import YOLO
import torch

class Params:
    pass

def get_default_params():
    params = Params()
    params.sigma_acc = 3.0 # Accelerometer noise standard deviation (permite mudanças rápidas)
    params.sigma_cam = 3.0 # Pixel noise standard deviation (confia mais nas medições)

    # Object height and ENU frame origin offset
    params.object_height = 0  # Height above ground in meters
    params.origin_height_above_ground = 0  # ENU origin is 0.56m above ground
    params.ground_z = -params.origin_height_above_ground  # Ground plane Z in ENU frame = -0.56
    params.object_z_world = params.ground_z + params.object_height  # Object Z in ENU = -0.56 + 0.85 = 0.29
    # Camera calibration parameters (picam_gs)
    params.image_width = 1280
    params.image_height = 960
    params.fx = 1571.2501208007673
    params.fy = 1566.7908008501124
    params.cx = 640.9587014103266
    params.cy = 447.9265827099266

    # Distortion coefficients (k1, k2, p1, p2, k3)
    params.dist_coeffs = np.array([-0.477897, 0.254800, -0.001522, 0.000176, 0.000000])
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
    [np.cos(alpha), 0, np.sin(alpha)],
    [0,             1,  0            ],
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

def load_frame_timestamps(json_path):
    """Load frame timestamps from JSON file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return np.array(data['timestamps'])

def load_frame_timestamps_from_jsonl(jsonl_path):
    """Load frame timestamps from JSONL metadata file"""
    timestamps = []
    frame_filenames = []

    with open(jsonl_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            timestamps.append(data['server_capture_utc_ns'])
            frame_filenames.append(data['frame_filename'])

    return np.array(timestamps), frame_filenames

def load_rosbag_poses(rosbag_path):
    """
    Load drone poses from rosbag file
    Returns: timestamps, positions, quaternions
    """
    timestamps = []
    positions = []
    quaternions = []

    # Open the SQLite database directly
    db_path = Path(rosbag_path) / "rosbag_20251107_135705_0.db3"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Get topic IDs
    cursor.execute("SELECT id, name FROM topics")
    topics = {name: topic_id for topic_id, name in cursor.fetchall()}

    local_pos_topic_id = topics.get('/fmu/out/vehicle_local_position')
    attitude_topic_id = topics.get('/fmu/out/vehicle_attitude')

    # Read vehicle_local_position messages
    pos_timestamps = []
    pos_data = []
    if local_pos_topic_id:
        cursor.execute("SELECT timestamp, data FROM messages WHERE topic_id = ?", (local_pos_topic_id,))
        for timestamp, data in cursor.fetchall():
            # Parse CDR data for VehicleLocalPosition
            # Skip CDR header (4 bytes)
            offset = 4
            # uint64 timestamp
            msg_timestamp = struct.unpack_from('<Q', data, offset)[0]
            offset += 8
            # Skip timestamp_sample (uint64)
            offset += 8
            # bool xy_valid, z_valid, v_xy_valid, v_z_valid
            offset += 4
            # float x, y, z
            x, y, z = struct.unpack_from('<fff', data, offset)
            pos_timestamps.append(msg_timestamp)
            pos_data.append(np.array([x, y, z]))

    pos_timestamps = np.array(pos_timestamps)
    pos_data = np.array(pos_data)

    # Read vehicle_attitude messages
    att_timestamps = []
    att_data = []
    if attitude_topic_id:
        cursor.execute("SELECT timestamp, data FROM messages WHERE topic_id = ?", (attitude_topic_id,))
        for timestamp, data in cursor.fetchall():
            # Parse CDR data for VehicleAttitude
            # Skip CDR header (4 bytes)
            offset = 4
            # uint64 timestamp
            msg_timestamp = struct.unpack_from('<Q', data, offset)[0]
            offset += 8
            # Skip timestamp_sample (uint64)
            offset += 8
            # float[4] q (quaternion [w, x, y, z])
            qw, qx, qy, qz = struct.unpack_from('<ffff', data, offset)
            att_timestamps.append(msg_timestamp)
            att_data.append(np.array([qw, qx, qy, qz]))

    att_timestamps = np.array(att_timestamps)
    att_data = np.array(att_data)

    conn.close()

    # Synchronize by finding closest position for each attitude
    for i, att_ts in enumerate(att_timestamps):
        idx = np.argmin(np.abs(pos_timestamps - att_ts))
        timestamps.append(att_ts)
        positions.append(pos_data[idx])
        quaternions.append(att_data[i])

    print(f"Loaded {len(pos_timestamps)} position messages, {len(att_timestamps)} attitude messages")
    print(f"Synchronized {len(timestamps)} pose measurements")

    return np.array(timestamps), np.array(positions), np.array(quaternions)

def sync_frame_to_pose(frame_timestamp, pose_timestamps, positions, quaternions):
    """
    Find the closest pose to a given frame timestamp
    Returns: position (3,), rotation matrix (3x3)
    """
    idx = np.argmin(np.abs(pose_timestamps - frame_timestamp))
    position = positions[idx]
    quaternion = quaternions[idx]
    rotation_matrix = quaternion_to_rotation_matrix(quaternion)
    return position, rotation_matrix

def get_static_drone_pose():
    """
    Generate static drone pose for stationary camera scenario.

    Configuration:
    - Position: x=0, y=0, z=1 (in ENU world frame)
    - X forward (body) aligned with X east (world)
    - Z down (body) opposite to Z up (world)

    Body frame: FRD (Forward-Right-Down)
    World frame: ENU (East-North-Up)

    Returns:
        position: np.array([0, 0, 1])
        rotation_matrix: 3x3 rotation matrix from body to world
    """
    # Position in world frame (ENU)
    position = np.array([0.0, 0.0, 1.0])

    # Rotation matrix: body to world
    R_body2world = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0]
    ])

    return position, R_body2world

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

def detect_objects(model, frame, device, confidence_threshold=0.5):
    """
    Detect objects in frame using YOLO
    Returns: list of bounding box centers [(u, v), ...]
    """
    results = model(frame, device=device, verbose=False)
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
                detections.append(np.array([u, v]))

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

        print(f"u: {u}, v: {v}")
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


def main(scene="22_2m"):
    """Main tracking loop integrating YOLO detections with EKF tracker.

    Args:
        scene: "11_4m" or "22_2m" (which stationary scenario to run)
    """
    # Configuration
    # Now that the script is in src/tracker/, adjust the path to data/ (go up 2 levels)
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    BASE_PATH = os.path.join(PROJECT_ROOT, f"data/Sportcomplex_hallcd_71125/stationary/stationary_1person_{scene}")
    FRAMES_DIR = os.path.join(BASE_PATH, "frames")
    METADATA_PATH = os.path.join(BASE_PATH, "metadata.jsonl")
    MODEL_PATH = os.path.join(PROJECT_ROOT, "data/models/model_- 28 october 2025 11_48.pt")

    print("Loading data...")

    # Load YOLO model
    print("Loading YOLO model...")
    yolo_model, device = load_yolo_model(MODEL_PATH)

    # Load frame timestamps from metadata
    print("Loading frame timestamps from metadata...")
    frame_timestamps, frame_filenames = load_frame_timestamps_from_jsonl(METADATA_PATH)
    print(f"  Loaded {len(frame_timestamps)} frames")

    # Use static drone pose instead of loading from rosbag
    print("Using static drone pose...")
    drone_position, drone_rotation = get_static_drone_pose()

    # Initialize parameters and tracker
    params = get_default_params()

    # Get original camera matrix for undistorting points
    K_original = get_intrinsic_matrix(params)

    tracker = EKFTracker(params)

    # Get video properties from first frame
    print("Reading first frame to get dimensions...")
    first_frame_path = os.path.join(FRAMES_DIR, frame_filenames[0])
    first_frame = cv2.imread(first_frame_path)
    if first_frame is None:
        print(f"Error: Cannot read first frame {first_frame_path}")
        return

    height, width = first_frame.shape[:2]
    total_frames = len(frame_filenames)
    fps = 20.0  # Approximate fps from metadata (50ms between frames)
    print(f"Frames: {total_frames} frames @ ~{fps} fps, {width}x{height}")

    # Create output video writer
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "e1", scene)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_video_path = os.path.join(OUTPUT_DIR, "tracking_output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    print(f"Output video: {output_video_path}")

    # Tracking state
    tracker_initialized = False
    # Câmera estacionária = pose fixa = incerteza muito baixa
    Sigma = 0.001 * np.eye(6)  # Uncertainty in drone pose (baixa para convergência rápida)
    estimate_history = []
    trajectory_points = []  # Store trajectory for visualization
    prev_timestamp = None

    print("Starting tracking loop...")

    for frame_idx in range(total_frames):
        # Read frame from file
        frame_path = os.path.join(FRAMES_DIR, frame_filenames[frame_idx])
        frame = cv2.imread(frame_path)
        if frame is None:
            print(f"Warning: Cannot read frame {frame_path}")
            continue

        # Get frame timestamp
        frame_timestamp = frame_timestamps[frame_idx]

        # Compute dt
        if prev_timestamp is not None:
            dt = (frame_timestamp - prev_timestamp) / 1e9  # Convert ns to seconds
        else:
            dt = 1.0 / fps  # Use nominal fps for first frame

        # Use static drone pose (no need to sync with rosbag)
        # drone_position and drone_rotation are already set from get_static_drone_pose()

        # Compute world to optical transformation
        T_world2opt, R_world2opt, t_world2opt = compute_world2opt_transform(
            drone_position, drone_rotation
        )

        # Flip image horizontally to correct mirroring
        frame_flipped = cv2.flip(frame, 1)  # 1 = horizontal flip

        # Detect objects in flipped frame (with distortion)
        if frame_idx % 10 == 0:
            print(f"Frame {frame_idx}/{total_frames}: Running YOLO detection...")
        detections_distorted = detect_objects(yolo_model, frame_flipped, device, confidence_threshold=0.5)

        # Undistort detection coordinates (now working on flipped frame coordinates)
        if len(detections_distorted) > 0:
            detections = undistort_points(detections_distorted, K_original, params.dist_coeffs)
        else:
            detections = []

        # Create visualization frame (use flipped frame)
        vis_frame = frame_flipped.copy()

        R_world2opt_vec, _ = cv2.Rodrigues(R_world2opt)

        # Define reference points in ENU coordinates (already account for origin offset)
        # Tatami corners (blue)
        tatami_points = [
            [8.918, -1.396, 0],   # closest
            [8.629, 10.628, 0],   # closest to window and mirror
            [19.900, -1.127, 0],  # distant from window and mirror
            [19.585, 10.709, 0]   # distant from door and mirror
        ]

        # Window points (yellow)
        window_points = [
            [-1.783, 11.847, 0.756],  # bottom left
            [1.219, 11.999, 0.623],   # bottom right
            [1.157, 11.979, 3.215]    # top right
        ]

        table_points = [
            [16.370, -4.410, 0.95],  # bottom left
            [22.258, -4.158, 0.92],   # bottom right
        ]

        # Project and draw tatami corners in blue
        for i, point in enumerate(tatami_points):
            print(f"Tatami point: {point}")
            projected, _ = cv2.projectPoints(np.array([point]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)
            px, py = int(projected[0][0][0]), int(projected[0][0][1])

            if 0 < px < width and 0 < py < height:
                cv2.circle(vis_frame, (px, py), 8, (255, 0, 0), 2)  # Blue for tatami
                cv2.putText(vis_frame, f"T{i+1}", (px+10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        # Project and draw table corners in blue
        for i, point in enumerate(table_points):
            print(f"Table point: {point}")
            projected, _ = cv2.projectPoints(np.array([point]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)
            px, py = int(projected[0][0][0]), int(projected[0][0][1])

            if 0 < px < width and 0 < py < height:
                cv2.circle(vis_frame, (px, py), 8, (0, 255, 255), 2)  # Blue for tatami
                cv2.putText(vis_frame, f"T{i+1}", (px+10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Project and draw window points in yellow
        for i, point in enumerate(window_points):
            projected, _ = cv2.projectPoints(np.array([point]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)
            px, py = int(projected[0][0][0]), int(projected[0][0][1])

            if 0 < px < width and 0 < py < height:
                cv2.circle(vis_frame, (px, py), 8, (0, 255, 255), 2)  # Yellow for window
                cv2.putText(vis_frame, f"W{i+1}", (px+10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        projected_points, _ = cv2.projectPoints(np.array([[22.2, -5.7, 0]]), R_world2opt_vec, t_world2opt, K_original, params.dist_coeffs)

        cv2.circle(vis_frame, (int(projected_points[0][0][0]), int(projected_points[0][0][1])), 8, (0, 255, 0), 2)

        # Draw all DISTORTED detections in red (raw YOLO output)
        for det in detections_distorted:
            cv2.circle(vis_frame, (int(det[0]), int(det[1])), 8, (0, 0, 255), 2)

            cv2.putText(vis_frame, "DET", (int(det[0])+10, int(det[1])),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        if len(detections) > 0:
            # Use first detection (can be extended to multiple trackers)
            detection = detections[0]

            if not tracker_initialized:
                # Initialize tracker with first detection
                print(f"Initializing tracker at frame {frame_idx} with detection {detection}")
                tracker.reset(detection, R_world2opt, t_world2opt)
                tracker_initialized = True
            else:
                # Predict and update
                tracker.predict(dt)
                # Debug primeiras 3 atualizações
                debug_mode = (len(estimate_history) < 3)
                tracker.update(detection, R_world2opt, t_world2opt, Sigma, debug=debug_mode)

            # Store estimate
            estimate_history.append({
                'frame_idx': frame_idx,
                'timestamp': frame_timestamp,
                'state': tracker.state.copy(),
                'covariance': tracker.covariance.copy(),
                'detection': detection
            })

            # Project estimated position back to image for visualization
            # Use original camera parameters (tracker uses undistorted coords internally)
            K = get_intrinsic_matrix(params)
            Xw_est = np.array([tracker.state[0], tracker.state[1], params.object_z_world])
            Pc_est = R_world2opt @ Xw_est + t_world2opt
            uv_est_undistorted = K @ Pc_est
            uv_est_undistorted = uv_est_undistorted[:2] / uv_est_undistorted[2]

            # Apply distortion to the estimated point for visualization on distorted frame
            projected_points, _ = cv2.projectPoints(
                np.array([[Xw_est[0], Xw_est[1], Xw_est[2]]]),
                cv2.Rodrigues(R_world2opt)[0],
                t_world2opt,
                K_original,
                params.dist_coeffs
            )
            uv_est_distorted = projected_points.reshape(-1, 2)[0]  # Get [u, v] as 1D array

            # Validate and draw only if values are valid
            if (np.isfinite(uv_est_undistorted).all() and
                np.isfinite(uv_est_distorted).all()):

                # Convert to Python native ints (OpenCV requires pure Python int, not numpy types)
                # Undistorted position
                uv_undist = np.asarray(uv_est_undistorted).reshape(-1)[:2]
                u_undist, v_undist = np.round(uv_undist).astype(int).tolist()

                # Distorted position
                uv_dist = np.asarray(uv_est_distorted).reshape(-1)[:2]
                u_dist, v_dist = np.round(uv_dist).astype(int).tolist()

                # Draw undistorted estimated position in blue (where tracker thinks it is)
                cv2.circle(vis_frame, (u_undist, v_undist), 6, (255, 0, 0), 2)
                cv2.putText(vis_frame, "UNDIST", (u_undist + 10, v_undist),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

                # Draw distorted estimated position in green (projected back to image)
                cv2.circle(vis_frame, (u_dist, v_dist), 8, (0, 255, 0), 2)
                cv2.putText(vis_frame, "EST", (u_dist + 10, v_dist),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Store distorted for trajectory (to match frame)
                trajectory_points.append((u_dist, v_dist))
            else:
                if frame_idx % 10 == 0:
                    print(f"  Warning: Invalid projection values at frame {frame_idx}")

            # Draw trajectory (last 50 points)
            if len(trajectory_points) > 1:
                pts = trajectory_points[-50:]
                for i in range(len(pts)-1):
                    cv2.line(vis_frame, pts[i], pts[i+1], (255, 255, 0), 2)

            # Print progress
            if frame_idx % 10 == 0:
                print(f"  -> {len(detections)} detections, State = [{tracker.state[0]:.2f}, {tracker.state[1]:.2f}]")
        else:
            if frame_idx % 10 == 0:
                print(f"  -> No detections")

        # Draw info text
        cv2.putText(vis_frame, f"Frame: {frame_idx}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if tracker_initialized:
            cv2.putText(vis_frame, f"Pos: ({tracker.state[0]:.2f}, {tracker.state[1]:.2f}) m",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis_frame, f"Vel: ({tracker.state[2]:.2f}, {tracker.state[3]:.2f}) m/s",
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Write frame to output video
        out_video.write(vis_frame)

        prev_timestamp = frame_timestamp

    out_video.release()

    print(f"\nTracking completed! Processed {total_frames} frames")
    print(f"Total estimates: {len(estimate_history)}")

    # Save results
    output_path = os.path.join(OUTPUT_DIR, "tracking_results.npz")
    if len(estimate_history) > 0:
        frame_indices = [e['frame_idx'] for e in estimate_history]
        timestamps = [e['timestamp'] for e in estimate_history]
        states = np.array([e['state'] for e in estimate_history])
        detections = np.array([e['detection'] for e in estimate_history])

        np.savez(output_path,
                 frame_indices=frame_indices,
                 timestamps=timestamps,
                 states=states,
                 detections=detections)
        print(f"Results saved to {output_path}")
        print(f"Output video saved to {output_video_path}")
    else:
        print("No detections found, no results to save")

    return estimate_history


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Stationary single-target tracking (E1 benchmark)")
    parser.add_argument("--scene", choices=["11_4m", "22_2m"], default="22_2m",
                        help="Which stationary scenario to run")
    args = parser.parse_args()
    main(scene=args.scene)