#!/usr/bin/env python3
"""
SORT 3D Tracker - Modified to track 3D world positions
Tracks objects in world coordinates [x_east, y_north] instead of 2D image pixels
Based on EKF-style approach with constant velocity model
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from math import sqrt


class KalmanBoxTracker:
    """
    Kalman filter tracker for 3D world positions
    State vector: [x_world, y_world, vx, vy]
    where:
        x_world, y_world: position in East-North coordinates (meters)
        vx, vy: velocities in meters/second

    This tracker operates in world coordinates, making it invariant to camera motion.
    """

    count = 0  # Global track ID counter

    def __init__(self, position_3d, confidence=1.0, dt=0.05,
                 sigma_acc=0.5, sigma_pos=0.3, outlier_threshold=3.0):
        """
        Initialize a tracker using initial 3D position

        Args:
            position_3d: numpy array [x_world, y_world] in meters (East-North)
            confidence: detection confidence score (0-1)
            dt: time step in seconds (default 0.05 = 20fps)
            sigma_acc: acceleration noise std dev in m/s^2 (default 0.5)
            sigma_pos: position measurement noise std dev in meters (default 0.3)
            outlier_threshold: threshold for outlier rejection in sigmas (default 3.0)
        """
        # Initialize Kalman filter
        # State dimension: 4 (x_world, y_world, vx, vy)
        # Measurement dimension: 2 (x_world, y_world)
        self.kf = KalmanFilter(dim_x=4, dim_z=2)

        # Store dt and parameters
        self.dt = dt
        self.sigma_acc = sigma_acc
        self.sigma_pos = sigma_pos
        self.outlier_threshold = outlier_threshold

        # State transition matrix (constant velocity model)
        # Will be updated with actual dt in predict()
        self.update_transition_matrix(dt)

        # Measurement matrix - we observe position only
        self.kf.H = np.array([
            [1, 0, 0, 0],  # Observe x
            [0, 1, 0, 0]   # Observe y
        ])

        # Measurement uncertainty/noise (in meters)
        # Adjust based on confidence: lower confidence = higher noise
        adaptive_noise = sigma_pos / max(0.3, confidence)
        self.kf.R = adaptive_noise**2 * np.eye(2)

        # Initial covariance (uncertainty about initial state)
        self.kf.P = np.diag([
            2.0**2,  # x position uncertainty (m)
            2.0**2,  # y position uncertainty (m)
            1.0**2,  # vx velocity uncertainty (m/s)
            1.0**2   # vy velocity uncertainty (m/s)
        ])

        # Process noise will be computed in predict() based on dt
        self.update_process_noise(dt)

        # Initialize state with measurement
        self.kf.x[:2] = position_3d.reshape(2, 1)
        self.kf.x[2:] = 0  # Zero initial velocity

        # Track management
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.confidence = confidence

        # For outlier detection
        self.last_prediction = self.kf.x[:2].copy()
        self.rejected_updates = 0

    def update_transition_matrix(self, dt):
        """Update state transition matrix with time step"""
        self.kf.F = np.array([
            [1, 0, dt, 0],   # x = x + vx*dt
            [0, 1, 0, dt],   # y = y + vy*dt
            [0, 0, 1,  0],   # vx = vx (constant)
            [0, 0, 0,  1]    # vy = vy (constant)
        ])

    def update_process_noise(self, dt):
        """
        Update process noise covariance based on time step
        Models acceleration as random walk
        """
        # Process noise matrix (acceleration noise)
        # G maps acceleration to state
        G = np.array([
            [dt**2/2, 0],
            [0, dt**2/2],
            [dt, 0],
            [0, dt]
        ])

        # Q_acc is acceleration noise covariance
        Q_acc = self.sigma_acc**2 * np.eye(2)

        # Full process noise
        self.kf.Q = G @ Q_acc @ G.T

    def update(self, position_3d, confidence=1.0, dt=None):
        """
        Update the state with observed 3D position
        Includes outlier rejection based on innovation

        Args:
            position_3d: numpy array [x_world, y_world] in meters
            confidence: detection confidence score (0-1)
            dt: optional time step override
        """
        # Convert to measurement format
        z = position_3d.reshape(2, 1)

        # Predicted measurement
        z_pred = self.kf.H @ self.kf.x

        # Innovation (measurement residual)
        innovation = z - z_pred

        # Innovation covariance
        S = self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R

        # Mahalanobis distance for outlier detection
        mahal_dist = sqrt(float(innovation.T @ np.linalg.inv(S) @ innovation))

        # Check if measurement is an outlier
        if mahal_dist > self.outlier_threshold:
            # Reject this update - too far from prediction
            self.rejected_updates += 1
            # Only print if it's a severe outlier (>10 sigma) to avoid spam
            if mahal_dist > 10.0:
                print(f"Track {self.id}: Rejected severe outlier (Mahalanobis distance: {mahal_dist:.2f} > {self.outlier_threshold:.2f})")
            # Don't update, just mark that we tried
            # Still increment time_since_update below would be wrong, so we reset it
            # Actually, we should NOT reset it since we rejected the measurement
            # The track will remain at prediction
            return

        # Valid measurement - update normally
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.confidence = max(self.confidence, confidence)  # Keep highest confidence
        self.rejected_updates = 0  # Reset rejection counter

        # Adapt measurement noise based on confidence
        adaptive_noise = self.sigma_pos / max(0.3, confidence)
        self.kf.R = adaptive_noise**2 * np.eye(2)

        # Update state with measurement
        self.kf.update(z)

        # Store last prediction for debugging
        self.last_prediction = self.kf.x[:2].copy()

    def predict(self, dt=None):
        """
        Advance state by one time step and return predicted 3D position

        Args:
            dt: optional time step override (seconds)

        Returns:
            position: numpy array [x_world, y_world] in meters
        """
        # Use provided dt or default
        if dt is not None and dt != self.dt:
            self.dt = dt
            self.update_transition_matrix(dt)
            self.update_process_noise(dt)

        # Predict next state
        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1

        # Get predicted position
        pos = self.kf.x[:2].flatten()
        self.history.append(pos.copy())
        self.last_prediction = pos.copy()

        return pos

    def get_state(self):
        """
        Get current 3D position estimate

        Returns:
            position: numpy array [x_world, y_world] in meters
        """
        return self.kf.x[:2].flatten()

    def get_velocity(self):
        """
        Get current velocity estimate

        Returns:
            velocity: numpy array [vx, vy] in m/s
        """
        return self.kf.x[2:].flatten()

    def get_state_dict(self):
        """
        Get full state information as dictionary

        Returns:
            dict with position, velocity, covariance, and statistics
        """
        pos = self.get_state()
        vel = self.get_velocity()

        return {
            'track_id': self.id,
            'position': {
                'x': float(pos[0]),
                'y': float(pos[1])
            },
            'velocity': {
                'vx': float(vel[0]),
                'vy': float(vel[1])
            },
            'covariance': {
                'position_x': float(sqrt(self.kf.P[0, 0])),
                'position_y': float(sqrt(self.kf.P[1, 1])),
                'velocity_x': float(sqrt(self.kf.P[2, 2])),
                'velocity_y': float(sqrt(self.kf.P[3, 3]))
            },
            'age': self.age,
            'hits': self.hits,
            'time_since_update': self.time_since_update,
            'confidence': float(self.confidence),
            'rejected_updates': self.rejected_updates
        }