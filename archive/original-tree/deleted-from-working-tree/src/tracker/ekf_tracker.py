#!/usr/bin/env python3
"""
Extended Kalman Filter tracker for object tracking in drone footage
Based on homography projection model with calibrated camera parameters
"""

import numpy as np
from math import sin, cos, sqrt
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class EKFParams:
    """Parameters for EKF tracker"""
    sigma_acc: float = 0.5  # Acceleration noise standard deviation (m/s^2)
    sigma_pixel: float = 5.0  # Pixel measurement noise standard deviation
    object_height: float = 0.85  # Object height above ground (m) - person center
    initial_position_sigma: float = 2.0  # Initial position uncertainty (m)
    initial_velocity_sigma: float = 1.0  # Initial velocity uncertainty (m/s)


@dataclass
class DroneAttitude:
    """Drone attitude angles in radians"""
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


def rotation_matrix_x(angle: float) -> np.ndarray:
    """Rotation matrix around X axis"""
    R = np.array([[1, 0, 0],
                  [0, cos(angle), -sin(angle)],
                  [0, sin(angle), cos(angle)]])
    return R


def rotation_matrix_y(angle: float) -> np.ndarray:
    """Rotation matrix around Y axis"""
    R = np.array([[cos(angle), 0, sin(angle)],
                  [0, 1, 0],
                  [-sin(angle), 0, cos(angle)]])
    return R


def rotation_matrix_z(angle: float) -> np.ndarray:
    """Rotation matrix around Z axis"""
    R = np.array([[cos(angle), -sin(angle), 0],
                  [sin(angle), cos(angle), 0],
                  [0, 0, 1]])
    return R


def rotation_matrix_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Rotation matrix in aeronautics sequence (Z-Y-X)
    Args:
        roll: Roll angle (rotation around X)
        pitch: Pitch angle (rotation around Y)
        yaw: Yaw angle (rotation around Z)
    Returns:
        3x3 rotation matrix
    """
    Rx = rotation_matrix_x(roll)
    Ry = rotation_matrix_y(pitch)
    Rz = rotation_matrix_z(yaw)
    R = Rz @ Ry @ Rx
    return R


def construct_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Construct 4x4 homogeneous transformation matrix"""
    t = t.reshape(3, 1)
    T = np.vstack([np.hstack([R, t]), np.array([[0, 0, 0, 1]])])
    return T


def get_camera_to_body_transform() -> np.ndarray:
    """Get transformation from camera to drone body frame"""
    # Camera mounted 21cm below drone body, pointing down
    R_cam2body = np.array([[0.0, 0.0, -1.0],
                           [0.0, 1.0, 0.0],
                           [1.0, 0.0, 0.0]])
    t_cam2body = np.array([-0.21, 0.0, 0.0])
    return construct_transform(R_cam2body, t_cam2body)


def get_optical_to_camera_transform() -> np.ndarray:
    """Get transformation from optical to camera frame"""
    R_opt2cam = np.array([[0.0, -1.0, 0.0],
                          [0.0, 0.0, -1.0],
                          [1.0, 0.0, 0.0]])
    t_opt2cam = np.zeros(3)
    return construct_transform(R_opt2cam, t_opt2cam)


def compute_extrinsics_jacobian(K: np.ndarray, R: np.ndarray, t: np.ndarray,
                               Xw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Jacobian of projection with respect to extrinsics

    Args:
        K: 3x3 camera intrinsic matrix
        R: 3x3 rotation matrix (world to camera)
        t: 3x1 translation vector (world to camera)
        Xw: 3x1 world point

    Returns:
        J: 2x6 Jacobian matrix [rotation | translation]
        J_proj: 2x3 projection Jacobian
        uv: 2x1 projected pixel coordinates
    """
    # Transform point to camera frame
    pc = R @ Xw + t
    Xc, Yc, Zc = pc
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # 2x3 projection Jacobian wrt (Xc, Yc, Zc)
    J_proj = np.array([
        [fx/Zc, 0.0,   -fx*Xc/(Zc**2)],
        [0.0,   fy/Zc, -fy*Yc/(Zc**2)]
    ])

    # Skew-symmetric matrix of pc
    S = np.array([
        [0.0,  -Zc,   Yc],
        [Zc,    0.0, -Xc],
        [-Yc,   Xc,   0.0]
    ])

    J_rot = -J_proj @ S      # 2x3 wrt delta_theta
    J_trans = J_proj          # 2x3 wrt delta_t
    J = np.hstack([J_rot, J_trans])  # 2x6

    # Projected pixel coordinates
    u = fx * Xc / Zc + cx
    v = fy * Yc / Zc + cy

    return J, J_proj, np.array([u, v])


class EKFTracker:
    """
    Extended Kalman Filter for tracking objects in drone footage
    State vector: [x, y, vx, vy] - position and velocity in world frame
    """

    def __init__(self, params: EKFParams, camera_K: np.ndarray, track_id: int = 0):
        """
        Initialize EKF tracker

        Args:
            params: EKF parameters
            camera_K: 3x3 camera intrinsic matrix
            track_id: Unique identifier for this track
        """
        self.params = params
        self.K = camera_K
        self.track_id = track_id

        # State vector: [x_world, y_world, vx, vy]
        self.state = np.zeros(4)

        # Covariance matrix
        self.covariance = np.diag([
            params.initial_position_sigma**2,
            params.initial_position_sigma**2,
            params.initial_velocity_sigma**2,
            params.initial_velocity_sigma**2
        ])

        # Measurement noise covariance
        self.R_meas = (params.sigma_pixel ** 2) * np.eye(2)

        # Process noise covariance (acceleration)
        self.Q_acc = (params.sigma_acc ** 2) * np.eye(2)

        # Track statistics
        self.age = 0
        self.hits = 0
        self.time_since_update = 0
        self.confidence = 0.0

    def initialize_from_detection(self, pixel_obs: np.ndarray,
                                drone_altitude: float,
                                attitude: Optional[DroneAttitude] = None):
        """
        Initialize track from first detection

        Args:
            pixel_obs: [u, v] pixel coordinates
            drone_altitude: Drone altitude above ground (m)
            attitude: Drone attitude (roll, pitch, yaw)
        """
        # Get world to camera transformation
        if attitude is None:
            attitude = DroneAttitude()

        R_body = rotation_matrix_zyx(attitude.roll, attitude.pitch, attitude.yaw)
        t_body = np.array([0, 0, drone_altitude])  # Drone position in world

        # For simplified model: camera points straight down
        # World to camera is approximately identity with translation
        R_world2cam = R_body.T
        t_world2cam = -R_body.T @ t_body

        # Back-project pixel to world assuming known object height
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        # Assuming object is at ground level (Z=0 in world)
        # Using simplified model for initialization
        Z_cam = drone_altitude - self.params.object_height
        X_cam = (pixel_obs[0] - cx) * Z_cam / fx
        Y_cam = (pixel_obs[1] - cy) * Z_cam / fy

        # Transform to world coordinates
        p_cam = np.array([X_cam, Y_cam, Z_cam])
        p_world = R_body @ p_cam + t_body

        # Initialize state (position only, velocity starts at zero)
        self.state[0] = p_world[0]
        self.state[1] = p_world[1]
        self.state[2:] = 0.0  # Zero initial velocity

        self.hits = 1
        self.time_since_update = 0

    def predict(self, dt: float):
        """
        Predict step of EKF

        Args:
            dt: Time step in seconds
        """
        # State transition matrix (constant velocity model)
        F = np.array([[1.0, 0.0, dt, 0.0],
                     [0.0, 1.0, 0.0, dt],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]])

        # Process noise matrix (acceleration noise)
        G = np.array([[dt**2/2, 0.0],
                     [0.0, dt**2/2],
                     [dt, 0.0],
                     [0.0, dt]])

        # Predict state
        self.state = F @ self.state

        # Predict covariance
        self.covariance = F @ self.covariance @ F.T + G @ self.Q_acc @ G.T

        # Update track statistics
        self.age += 1
        self.time_since_update += 1

    def update(self, pixel_obs: np.ndarray,
              drone_altitude: float,
              attitude: Optional[DroneAttitude] = None,
              extrinsic_uncertainty: Optional[np.ndarray] = None):
        """
        Update step of EKF with pixel observation

        Args:
            pixel_obs: [u, v] pixel coordinates
            drone_altitude: Drone altitude above ground (m)
            attitude: Drone attitude (roll, pitch, yaw)
            extrinsic_uncertainty: 6x6 covariance of drone pose (optional)
        """
        if attitude is None:
            attitude = DroneAttitude()

        # Get world to camera transformation
        R_body = rotation_matrix_zyx(attitude.roll, attitude.pitch, attitude.yaw)
        t_body = np.array([0, 0, drone_altitude])

        # World to camera transformation
        R_world2cam = R_body.T
        t_world2cam = -R_body.T @ t_body

        # Current estimated 3D position
        Xw = np.array([self.state[0], self.state[1], self.params.object_height])

        # Compute Jacobian and predicted measurement
        J_ext, J_proj, y_pred = compute_extrinsics_jacobian(
            self.K, R_world2cam, t_world2cam, Xw
        )

        # Measurement Jacobian wrt state (only position affects measurement)
        # J_proj is 2x3 for (Xc, Yc, Zc), need to map to world coordinates
        # Simplified: assuming small angles, J_state ≈ J_proj @ R_world2cam[:, :2]
        H = np.zeros((2, 4))
        H[:, :2] = J_proj @ R_world2cam[:, :2]

        # Innovation
        innovation = pixel_obs - y_pred

        # Innovation covariance
        S = H @ self.covariance @ H.T + self.R_meas

        # Add extrinsic uncertainty if provided
        if extrinsic_uncertainty is not None:
            S += J_ext @ extrinsic_uncertainty @ J_ext.T

        # Kalman gain
        K_gain = self.covariance @ H.T @ np.linalg.inv(S)

        # Update state
        self.state = self.state + K_gain @ innovation

        # Update covariance
        I = np.eye(4)
        self.covariance = (I - K_gain @ H) @ self.covariance

        # Update track statistics
        self.hits += 1
        self.time_since_update = 0
        self.confidence = min(1.0, self.hits / 10.0)  # Simple confidence metric

    def get_state_dict(self) -> dict:
        """Get current state as dictionary"""
        return {
            'track_id': self.track_id,
            'position': {
                'x': float(self.state[0]),
                'y': float(self.state[1]),
                'z': -float(self.params.object_height)  # NED frame
            },
            'velocity': {
                'vx': float(self.state[2]),
                'vy': float(self.state[3])
            },
            'covariance': {
                'position_x': float(sqrt(self.covariance[0, 0])),
                'position_y': float(sqrt(self.covariance[1, 1])),
                'velocity_x': float(sqrt(self.covariance[2, 2])),
                'velocity_y': float(sqrt(self.covariance[3, 3]))
            },
            'age': self.age,
            'hits': self.hits,
            'time_since_update': self.time_since_update,
            'confidence': self.confidence
        }

    def project_to_image(self, drone_altitude: float,
                        attitude: Optional[DroneAttitude] = None) -> np.ndarray:
        """
        Project current state to image coordinates

        Args:
            drone_altitude: Drone altitude above ground (m)
            attitude: Drone attitude (roll, pitch, yaw)

        Returns:
            [u, v] pixel coordinates
        """
        if attitude is None:
            attitude = DroneAttitude()

        # Get world to camera transformation
        R_body = rotation_matrix_zyx(attitude.roll, attitude.pitch, attitude.yaw)
        t_body = np.array([0, 0, drone_altitude])

        # World to camera transformation
        R_world2cam = R_body.T
        t_world2cam = -R_body.T @ t_body

        # Current 3D position
        Xw = np.array([self.state[0], self.state[1], self.params.object_height])

        # Transform to camera frame
        pc = R_world2cam @ Xw + t_world2cam

        # Project to image
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        u = fx * pc[0] / pc[2] + cx
        v = fy * pc[1] / pc[2] + cy

        return np.array([u, v])