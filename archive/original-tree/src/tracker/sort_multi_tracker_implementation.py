#!/usr/bin/env python3
"""
SORT 3D Multi-object tracker
Manages multiple KalmanBoxTracker instances with distance-based data association
Modified to work with 3D world positions instead of 2D image bboxes
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sort_tracker_implementation import KalmanBoxTracker


def euclidean_distance_batch(positions_a, positions_b):
    """
    Compute Euclidean distance between two sets of 3D positions

    Args:
        positions_a: numpy array of shape (n, 2) with positions [x, y]
        positions_b: numpy array of shape (m, 2) with positions [x, y]

    Returns:
        distances: numpy array of shape (n, m) with Euclidean distances in meters
    """
    # Expand dimensions for broadcasting
    positions_a = np.expand_dims(positions_a, 1)  # (n, 1, 2)
    positions_b = np.expand_dims(positions_b, 0)  # (1, m, 2)

    # Compute squared differences
    diff = positions_a - positions_b  # (n, m, 2)

    # Compute Euclidean distance
    distances = np.sqrt(np.sum(diff**2, axis=2))  # (n, m)

    return distances


def associate_detections_to_trackers_3d(detections, trackers, distance_threshold=2.0):
    """
    Assign detections to tracked objects using Euclidean distance and Hungarian algorithm

    Args:
        detections: numpy array of detections (N, 3) [x_world, y_world, confidence]
        trackers: numpy array of predicted tracker positions (M, 2) [x_world, y_world]
        distance_threshold: maximum distance in meters for valid assignment (default 2.0m)

    Returns:
        matched: array of matched indices (K, 2)
        unmatched_detections: array of unmatched detection indices
        unmatched_trackers: array of unmatched tracker indices
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)

    if len(detections) == 0:
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int), np.arange(len(trackers))

    # Compute distance matrix
    distance_matrix = euclidean_distance_batch(detections[:, :2], trackers)

    # Handle edge cases
    if min(distance_matrix.shape) == 0:
        matched = np.empty((0, 2), dtype=int)
    else:
        # Use Hungarian algorithm to find optimal assignment
        # Distance is already a cost (lower is better)
        row_indices, col_indices = linear_sum_assignment(distance_matrix)
        matched = np.column_stack((row_indices, col_indices))

    # Find unmatched detections and trackers
    unmatched_detections = []
    for d in range(len(detections)):
        if d not in matched[:, 0]:
            unmatched_detections.append(d)

    unmatched_trackers = []
    for t in range(len(trackers)):
        if t not in matched[:, 1]:
            unmatched_trackers.append(t)

    # Filter out matches with distance too large
    matches_to_remove = []
    for m in range(len(matched)):
        if distance_matrix[matched[m, 0], matched[m, 1]] > distance_threshold:
            unmatched_detections.append(matched[m, 0])
            unmatched_trackers.append(matched[m, 1])
            matches_to_remove.append(m)

    matched = np.delete(matched, matches_to_remove, axis=0)

    return matched, np.array(unmatched_detections), np.array(unmatched_trackers)


class Sort:
    """
    SORT 3D Multi-object tracker

    Parameters:
        max_age: Maximum number of frames to keep alive a track without detections
        min_hits: Minimum number of associated detections before track is confirmed
        distance_threshold: Maximum distance in meters for detection-track association
        dt: Time step in seconds (default 0.05 = 20fps)
        sigma_acc: Acceleration noise std dev (m/s^2)
        sigma_pos: Position measurement noise std dev (m)
    """

    def __init__(self, max_age=1, min_hits=3, distance_threshold=2.0,
                 dt=0.05, sigma_acc=0.5, sigma_pos=0.3, outlier_threshold=3.0):
        """
        Initialize SORT 3D tracker

        Args:
            max_age: Maximum frames to keep track without detections
            min_hits: Minimum hits to confirm track
            distance_threshold: Maximum distance (meters) for association
            dt: Time step in seconds
            sigma_acc: Acceleration noise (m/s^2)
            sigma_pos: Position measurement noise (m)
            outlier_threshold: Outlier rejection threshold (sigmas)
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.distance_threshold = distance_threshold
        self.dt = dt
        self.sigma_acc = sigma_acc
        self.sigma_pos = sigma_pos
        self.outlier_threshold = outlier_threshold
        self.trackers = []
        self.frame_count = 0

        # Statistics
        self.total_tracks_created = 0
        self.total_tracks_deleted = 0

    def update(self, dets_3d=np.empty((0, 3)), dt=None):
        """
        Update tracker with 3D detections for current frame

        Args:
            dets_3d: numpy array of 3D detections (N, 3) format [x_world, y_world, confidence]
            dt: optional time step override (seconds)

        Returns:
            numpy array of active tracks (M, 3) format [x_world, y_world, track_id]
        """
        self.frame_count += 1

        # Use provided dt or default
        if dt is None:
            dt = self.dt

        # Ensure proper format
        if dets_3d.shape[0] > 0 and dets_3d.shape[1] == 2:
            # Add dummy confidence if not provided
            confidences = np.ones((dets_3d.shape[0], 1))
            dets_3d = np.hstack([dets_3d, confidences])

        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 2))
        to_del = []

        for t, trk in enumerate(self.trackers):
            pos = trk.predict(dt=dt)
            trks[t, :] = pos

            # Mark invalid predictions for deletion
            if np.any(np.isnan(pos)):
                to_del.append(t)

        # Remove invalid trackers
        for t in reversed(to_del):
            self.trackers.pop(t)
            self.total_tracks_deleted += 1

        trks = np.delete(trks, to_del, axis=0)

        # Associate detections to trackers using 3D distance
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers_3d(
            dets_3d, trks, self.distance_threshold
        )

        # Update matched trackers with assigned detections
        for m in matched:
            self.trackers[m[1]].update(
                dets_3d[m[0], :2],
                confidence=dets_3d[m[0], 2],
                dt=dt
            )

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(
                dets_3d[i, :2],
                confidence=dets_3d[i, 2],
                dt=dt,
                sigma_acc=self.sigma_acc,
                sigma_pos=self.sigma_pos,
                outlier_threshold=self.outlier_threshold
            )
            self.trackers.append(trk)
            self.total_tracks_created += 1

        # Prepare output - only return confirmed tracks
        ret = []
        for trk in self.trackers:
            d = trk.get_state()

            # Report tracks that are either:
            # 1. Confirmed (hit_streak >= min_hits) and recently updated, OR
            # 2. Still being predicted (time_since_update <= max_age) after confirmation
            # This ensures predictions remain visible during occlusions
            if ((trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits) and
                trk.time_since_update == 0) or \
               (trk.hits >= self.min_hits and trk.time_since_update <= self.max_age):
                ret.append(np.concatenate([d, [trk.id]]))

            # Remove dead tracks
            if trk.time_since_update > self.max_age:
                self.trackers.remove(trk)
                self.total_tracks_deleted += 1

        if len(ret) > 0:
            return np.array(ret)
        return np.empty((0, 3))

    def get_tracker_by_id(self, track_id):
        """Get a specific tracker by its ID"""
        for tracker in self.trackers:
            if tracker.id == track_id:
                return tracker
        return None

    def get_statistics(self):
        """Get tracker statistics"""
        return {
            'active_tracks': len(self.trackers),
            'total_created': self.total_tracks_created,
            'total_deleted': self.total_tracks_deleted,
            'confirmed_tracks': sum(1 for t in self.trackers
                                  if t.hit_streak >= self.min_hits)
        }