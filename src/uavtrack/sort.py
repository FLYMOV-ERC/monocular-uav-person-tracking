"""SORT-style data association around the ground-plane EKF.

Extracted from what used to be a single 1,665-line script
(``multi_target_tracker_moving.py``) so that the tracker scripts, the tests and
the simulators all share one implementation.  Roughly 500 lines of copy-paste
between the "stationary" and "moving" variants of that script disappeared with
it.

The association stage is the classic SORT recipe of Bewley et al. (2016):
predict each track forward, score detections against predicted boxes by IoU, and
solve the assignment with the Hungarian algorithm.  What differs from stock SORT
is what sits behind each track: not a box-space Kalman filter but the
ground-plane EKF of :mod:`uavtrack.ekf`, whose measurement is the foot pixel and
whose innovation covariance carries the platform-pose uncertainty (Eq. 6.10).
Multi-target operation is therefore exactly "one per-target filter per confirmed
track", as Section 6.3.1 puts it.

Track lifetime and the open-loop horizon
----------------------------------------
``max_age`` is the number of consecutive frames a track may coast on prediction
alone before it is deleted.  It is the discrete form of the hold time
``tau_gap`` of Section 6.2.3: once it expires the stale velocity is discarded,
and the next detection starts a fresh track initialised by ray/plane
intersection rather than being fused into an extrapolated state.  Section 6.3.2
records why this matters -- propagating a constant-velocity model unchecked
across the long detection gaps left by the platform's yaw sweeps was what
produced the superseded 4.3 m median error.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .ekf import EKFConfig, EKFTracker
from .geometry import CameraIntrinsics, Extrinsics, project_point

logger = logging.getLogger(__name__)

BBox = Tuple[float, float, float, float]


@dataclass
class Detection:
    """One person detection, already lifted to the ground plane if possible."""

    bbox: BBox
    foot_pixel: Tuple[float, float]
    confidence: float = 1.0
    #: Ground-plane position [X, Y, z_ground] in world coordinates, or ``None``
    #: when the ray/plane intersection failed or was rejected.
    position_3d: Optional[np.ndarray] = None
    #: Distance from the camera centre to ``position_3d``, metres.
    distance: Optional[float] = None
    #: Whether the lift succeeded and passed the sanity checks.
    valid: bool = False

    def __post_init__(self) -> None:
        self.bbox = tuple(float(v) for v in self.bbox)  # type: ignore[assignment]
        self.foot_pixel = (float(self.foot_pixel[0]), float(self.foot_pixel[1]))
        if self.position_3d is not None:
            self.position_3d = np.asarray(self.position_3d, dtype=float).reshape(3)


def compute_iou(bbox1: Sequence[float], bbox2: Sequence[float]) -> float:
    """Intersection over union of two ``[x1, y1, x2, y2]`` boxes."""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2

    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0

    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)


class Track:
    """One tracked person: an EKF plus the bookkeeping SORT needs."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    DELETED = "deleted"

    def __init__(
        self,
        track_id: int,
        detection: Detection,
        intrinsics: CameraIntrinsics,
        ekf_config: EKFConfig,
        extrinsics: Extrinsics,
        min_hits: int = 3,
    ):
        self.track_id = int(track_id)
        self.intrinsics = intrinsics
        self.min_hits = int(min_hits)
        self.ekf = EKFTracker(intrinsics, ekf_config)

        if detection.position_3d is not None:
            # Already lifted by the caller: adopt it directly.
            self.ekf.state = np.array(
                [detection.position_3d[0], detection.position_3d[1], 0.0, 0.0],
                dtype=float,
            )
            pos_var = ekf_config.sigma_init_pos**2
            vel_var = ekf_config.sigma_init_vel**2
            self.ekf.covariance = np.diag([pos_var, pos_var, vel_var, vel_var])
            self.ekf.initialized = True
        else:
            self.ekf.reset(detection.foot_pixel, extrinsics)

        self.state = self.TENTATIVE
        self.hits = 1
        self.consecutive_hits = 1
        self.time_since_update = 0
        self.age = 1

        self.bbox_history: List[BBox] = [detection.bbox]
        self.position_history: List[Optional[np.ndarray]] = [detection.position_3d]

        self.last_detection: Optional[Detection] = detection
        self.predicted_bbox: BBox = detection.bbox
        self.last_extrinsics = extrinsics

    # ------------------------------------------------------------------ SORT

    def predict(self, dt: float) -> None:
        self.ekf.predict(dt)
        self.age += 1
        self.time_since_update += 1
        self.predicted_bbox = self._state_to_bbox()

    def update(self, detection: Detection, extrinsics: Extrinsics) -> None:
        self.ekf.update(detection.foot_pixel, extrinsics)
        self.hits += 1
        self.consecutive_hits += 1
        self.time_since_update = 0
        self.last_detection = detection
        self.predicted_bbox = detection.bbox
        self.last_extrinsics = extrinsics

        if self.state == self.TENTATIVE and self.consecutive_hits >= self.min_hits:
            self.state = self.CONFIRMED

        self.bbox_history.append(detection.bbox)
        self.position_history.append(detection.position_3d)

    def mark_missed(self, max_age: int) -> None:
        """Count a frame without an association; delete past the open-loop horizon."""
        self.consecutive_hits = 0
        if self.time_since_update > max_age:
            self.state = self.DELETED

    # ----------------------------------------------------------------- state

    def get_state(self) -> np.ndarray:
        """Copy of the EKF state ``[X, Y, Vx, Vy]``."""
        return self.ekf.state.copy()

    def get_position_3d(self) -> np.ndarray:
        """Estimate on the ground plane, ``[X, Y, z_ground]``."""
        return self.ekf.position_3d()

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.ekf.state[2:4]))

    def _state_to_bbox(self) -> BBox:
        """Reproject the estimate and hang the last box's size off the foot point.

        SORT associates in image space, so a coasting track still needs a
        predicted box.  Falls back to the previous box when the reprojection
        fails (target behind the camera, no extrinsics yet).
        """
        if self.last_detection is None or self.last_extrinsics is None:
            return self.predicted_bbox
        proj = project_point(
            self.get_position_3d(), self.intrinsics, self.last_extrinsics
        )
        if proj is None:
            return self.predicted_bbox
        u, v, _ = proj
        if not (np.isfinite(u) and np.isfinite(v)):
            return self.predicted_bbox
        x1, y1, x2, y2 = self.last_detection.bbox
        width = x2 - x1
        height = y2 - y1
        return (u - width / 2.0, v - height, u + width / 2.0, v)


class SORTTracker:
    """Multi-target manager: IoU association plus one ground-plane EKF per track."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        ekf_config: EKFConfig,
        max_age: int = 5,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        """
        Parameters
        ----------
        max_age:
            Open-loop horizon in frames (``tau_gap``); see the module docstring.
        min_hits:
            Consecutive associations required before a track is reported.
        iou_threshold:
            Minimum IoU for an assignment to be accepted.
        """
        self.intrinsics = intrinsics
        self.ekf_config = ekf_config
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.iou_threshold = float(iou_threshold)

        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_count = 0

    def update(
        self,
        detections: Sequence[Detection],
        dt: float,
        extrinsics: Extrinsics,
    ) -> List[Track]:
        """Advance every track by ``dt``, associate, and return confirmed tracks."""
        self.frame_count += 1

        for track in self.tracks:
            track.predict(dt)

        matched, unmatched_dets, unmatched_trks = self.associate(
            detections, self.tracks
        )

        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(detections[det_idx], extrinsics)

        for trk_idx in unmatched_trks:
            self.tracks[trk_idx].mark_missed(self.max_age)

        for det_idx in unmatched_dets:
            detection = detections[det_idx]
            if not detection.valid:
                continue
            self.tracks.append(
                Track(
                    track_id=self.next_id,
                    detection=detection,
                    intrinsics=self.intrinsics,
                    ekf_config=self.ekf_config,
                    extrinsics=extrinsics,
                    min_hits=self.min_hits,
                )
            )
            self.next_id += 1

        self.tracks = [t for t in self.tracks if t.state != Track.DELETED]
        return [t for t in self.tracks if t.state == Track.CONFIRMED]

    def associate(
        self,
        detections: Sequence[Detection],
        tracks: Sequence[Track],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Hungarian assignment on ``1 - IoU``, gated by ``iou_threshold``."""
        if len(tracks) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(tracks)))

        iou_matrix = np.zeros((len(detections), len(tracks)))
        for d, det in enumerate(detections):
            for t, trk in enumerate(tracks):
                iou_matrix[d, t] = compute_iou(det.bbox, trk.predicted_bbox)

        det_indices, trk_indices = linear_sum_assignment(1.0 - iou_matrix)

        matched: List[Tuple[int, int]] = []
        unmatched_dets = set(range(len(detections)))
        unmatched_trks = set(range(len(tracks)))
        for d, t in zip(det_indices, trk_indices):
            if iou_matrix[d, t] >= self.iou_threshold:
                matched.append((int(d), int(t)))
                unmatched_dets.discard(int(d))
                unmatched_trks.discard(int(t))

        return matched, sorted(unmatched_dets), sorted(unmatched_trks)


#: Distinct BGR colours for drawing track IDs.
TRACK_COLORS = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (128, 255, 0),
    (255, 128, 0),
]


def track_color(track_id: int) -> Tuple[int, int, int]:
    """Stable BGR colour for a track ID."""
    return TRACK_COLORS[(int(track_id) - 1) % len(TRACK_COLORS)]
