#!/usr/bin/env python3
"""
Multi-object tracker using EKF for tracking multiple people in drone footage
Handles data association, track lifecycle, and maintains multiple EKF trackers
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from scipy.optimize import linear_sum_assignment

from ekf_tracker import EKFTracker, EKFParams, DroneAttitude


@dataclass
class TrackingParams:
    """Parameters for multi-object tracking"""
    max_association_distance: float = 200.0  # Max pixel distance for association
    min_hits_to_confirm: int = 2  # Minimum hits to confirm a track
    max_age_to_delete: int = 10  # Maximum frames without update before deletion
    min_confidence_to_report: float = 0.1  # Minimum confidence to report track
    iou_threshold: float = 0.3  # Minimum IOU for bbox association
    ekf_params: Optional[EKFParams] = None


class MultiObjectTracker:
    """
    Multi-object tracker managing multiple EKF trackers
    """

    def __init__(self, params: TrackingParams, camera_params: 'CameraParams'):
        """
        Initialize multi-object tracker

        Args:
            params: Tracking parameters
            camera_params: Camera calibration parameters
        """
        self.params = params
        self.camera_params = camera_params

        # Camera intrinsic matrix
        self.K = np.array([
            [camera_params.fx, 0, camera_params.cx],
            [0, camera_params.fy, camera_params.cy],
            [0, 0, 1]
        ])

        # EKF parameters
        if params.ekf_params is None:
            self.ekf_params = EKFParams()
        else:
            self.ekf_params = params.ekf_params

        # Active tracks
        self.tracks: List[EKFTracker] = []
        self.next_track_id = 0

        # Track statistics
        self.total_tracks_created = 0
        self.total_tracks_deleted = 0

    def update(self,
              detections: List[List[float]],
              confidences: List[float],
              drone_altitude: float,
              dt: float = 0.05,
              attitude: Optional[DroneAttitude] = None) -> List[Dict]:
        """
        Update tracker with new detections

        Args:
            detections: List of bboxes [x1, y1, x2, y2]
            confidences: Detection confidences
            drone_altitude: Drone altitude above ground (m)
            dt: Time step since last update (seconds)
            attitude: Drone attitude

        Returns:
            List of active track states
        """
        # Convert detections to pixel observations (bbox centers)
        observations = []
        for bbox in detections:
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            observations.append(np.array([center_x, center_y]))

        # Predict all tracks
        for track in self.tracks:
            track.predict(dt)

        # Data association
        if len(observations) > 0 and len(self.tracks) > 0:
            matched, unmatched_dets, unmatched_trks = self._associate_detections(
                observations, detections, drone_altitude, attitude
            )

            # Update matched tracks
            for det_idx, trk_idx in matched:
                self.tracks[trk_idx].update(
                    observations[det_idx],
                    drone_altitude,
                    attitude
                )

        else:
            unmatched_dets = list(range(len(observations)))
            unmatched_trks = list(range(len(self.tracks)))

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            if confidences[det_idx] > 0.1:  # Only create tracks for confident detections
                self._create_track(
                    observations[det_idx],
                    detections[det_idx],
                    confidences[det_idx],
                    drone_altitude,
                    attitude
                )

        # Get track states and remove dead tracks
        track_states = []
        tracks_to_keep = []

        for track in self.tracks:
            # Check if track should be deleted
            if track.time_since_update > self.params.max_age_to_delete:
                self.total_tracks_deleted += 1
                continue

            # Check if track should be reported
            if (track.hits >= self.params.min_hits_to_confirm and
                track.confidence >= self.params.min_confidence_to_report):
                track_states.append(track.get_state_dict())

            tracks_to_keep.append(track)

        self.tracks = tracks_to_keep

        return track_states

    def _associate_detections(self,
                            observations: List[np.ndarray],
                            bboxes: List[List[float]],
                            drone_altitude: float,
                            attitude: Optional[DroneAttitude]) -> Tuple:
        """
        Associate detections to existing tracks using Hungarian algorithm

        Args:
            observations: List of pixel observations [u, v]
            bboxes: List of detection bounding boxes
            drone_altitude: Drone altitude
            attitude: Drone attitude

        Returns:
            matched: List of (detection_idx, track_idx) pairs
            unmatched_dets: List of unmatched detection indices
            unmatched_trks: List of unmatched track indices
        """
        n_dets = len(observations)
        n_trks = len(self.tracks)

        # Create cost matrix based on pixel distance
        cost_matrix = np.zeros((n_dets, n_trks))

        for d, obs in enumerate(observations):
            for t, track in enumerate(self.tracks):
                # Project track to image
                predicted_pos = track.project_to_image(drone_altitude, attitude)

                # Compute distance
                dist = np.linalg.norm(obs - predicted_pos)

                # Also consider IOU if bboxes available
                if bboxes is not None:
                    # Simple bbox prediction (use last known size)
                    # This is simplified - could be improved
                    iou = self._compute_iou_center(bboxes[d], predicted_pos)
                    # Combine distance and IOU
                    cost = dist * (1.0 - iou * 0.5)
                else:
                    cost = dist

                cost_matrix[d, t] = cost

        # Apply threshold
        cost_matrix[cost_matrix > self.params.max_association_distance] = 1e9

        # Hungarian algorithm
        if n_dets > 0 and n_trks > 0:
            det_indices, trk_indices = linear_sum_assignment(cost_matrix)

            # Filter out associations with too high cost
            matched = []
            for d, t in zip(det_indices, trk_indices):
                if cost_matrix[d, t] < self.params.max_association_distance:
                    matched.append((d, t))

            unmatched_dets = [d for d in range(n_dets)
                             if d not in [m[0] for m in matched]]
            unmatched_trks = [t for t in range(n_trks)
                             if t not in [m[1] for m in matched]]
        else:
            matched = []
            unmatched_dets = list(range(n_dets))
            unmatched_trks = list(range(n_trks))

        return matched, unmatched_dets, unmatched_trks

    def _create_track(self,
                     observation: np.ndarray,
                     bbox: List[float],
                     confidence: float,
                     drone_altitude: float,
                     attitude: Optional[DroneAttitude]):
        """
        Create a new track

        Args:
            observation: Pixel observation [u, v]
            bbox: Detection bounding box
            confidence: Detection confidence
            drone_altitude: Drone altitude
            attitude: Drone attitude
        """
        # Create new EKF tracker
        track = EKFTracker(
            params=self.ekf_params,
            camera_K=self.K,
            track_id=self.next_track_id
        )

        # Initialize from detection
        track.initialize_from_detection(observation, drone_altitude, attitude)
        track.confidence = confidence

        # Add to tracks
        self.tracks.append(track)
        self.next_track_id += 1
        self.total_tracks_created += 1

    def _compute_iou_center(self, bbox: List[float], center: np.ndarray) -> float:
        """
        Compute pseudo-IOU based on distance from bbox center
        This is a simplified metric - returns higher value if center is inside bbox

        Args:
            bbox: [x1, y1, x2, y2]
            center: [u, v] pixel coordinates

        Returns:
            Pseudo-IOU score (0-1)
        """
        # Check if center is inside bbox
        if (bbox[0] <= center[0] <= bbox[2] and
            bbox[1] <= center[1] <= bbox[3]):
            # Compute distance from bbox center
            bbox_center = np.array([(bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2])
            dist = np.linalg.norm(center - bbox_center)
            bbox_size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            # Normalize distance
            return max(0, 1.0 - dist / bbox_size)
        else:
            return 0.0

    def get_statistics(self) -> Dict:
        """Get tracker statistics"""
        return {
            'active_tracks': len(self.tracks),
            'total_created': self.total_tracks_created,
            'total_deleted': self.total_tracks_deleted,
            'confirmed_tracks': sum(1 for t in self.tracks
                                  if t.hits >= self.params.min_hits_to_confirm)
        }