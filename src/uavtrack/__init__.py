"""uavtrack -- monocular person tracking from a moving UAV.

The reference implementation of Chapter 6 of Eric E. Y. de Lima's master's
dissertation at ITA: a ground-constrained extended Kalman filter that tracks a
walking person from a single calibrated camera on a freely manoeuvring
quadrotor, with the platform's own pose uncertainty propagated into the
innovation covariance.

Module map
----------
``geometry``          pinhole projection, viewing rays, ray/ground intersection
``frames``            ENU / FLU / optical frames and the camera mount
``ekf``               the ground-plane EKF and the extrinsic Jacobian
``detector``          YOLO front end and the foot-pixel measurement
``sort``              IoU + Hungarian association around one EKF per track
``telemetry``         per-frame camera pose from the synchronised telemetry
``static_extrinsics`` fixed camera pose from a surveyed ``position.txt``
``pipeline``          single-target end-to-end runner
"""

from .detector import (
    Measurement,
    MetadataMeasurementProvider,
    YOLODetector,
    bbox_bottom_center,
)
from .ekf import EKFConfig, EKFTracker, compute_extrinsics_jacobian, isotropic_pose_covariance
from .frames import (
    R_BODY_TO_OPTICAL_LEVEL,
    CameraMount,
    camera_extrinsics,
    camera_extrinsics_from_telemetry,
    quaternion_to_rotation_matrix,
    slerp,
    static_camera_extrinsics,
    world_to_optical,
)
from .geometry import (
    CameraIntrinsics,
    Extrinsics,
    build_world_to_camera,
    pixel_ray_direction,
    project_point,
    ray_ground_intersection,
    undistort_pixels,
)
from .sort import Detection, SORTTracker, Track, compute_iou, track_color
from .static_extrinsics import PositionTxtParser, StaticExtrinsicsProvider
from .telemetry import TelemetryPoseProvider

__version__ = "0.1.0"

__all__ = [
    # geometry
    "CameraIntrinsics",
    "Extrinsics",
    "build_world_to_camera",
    "project_point",
    "pixel_ray_direction",
    "ray_ground_intersection",
    "undistort_pixels",
    # frames
    "CameraMount",
    "R_BODY_TO_OPTICAL_LEVEL",
    "camera_extrinsics",
    "camera_extrinsics_from_telemetry",
    "static_camera_extrinsics",
    "world_to_optical",
    "quaternion_to_rotation_matrix",
    "slerp",
    # ekf
    "EKFConfig",
    "EKFTracker",
    "compute_extrinsics_jacobian",
    "isotropic_pose_covariance",
    # detection
    "Measurement",
    "MetadataMeasurementProvider",
    "YOLODetector",
    "bbox_bottom_center",
    # association
    "Detection",
    "SORTTracker",
    "Track",
    "compute_iou",
    "track_color",
    # pose providers
    "TelemetryPoseProvider",
    "StaticExtrinsicsProvider",
    "PositionTxtParser",
    "__version__",
]
