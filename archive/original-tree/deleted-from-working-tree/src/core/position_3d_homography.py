#!/usr/bin/env python3
"""
3D Position Calculator using Homography or Ray-Plane Intersection
Based on pinhole camera model with lens distortion correction

============================================================================
COORDINATE SYSTEMS
============================================================================

- World frame: ENU (East-North-Up) by default, matching telemetry from /kiss/aspnpvt
  * X: East (right)
  * Y: North (forward)
  * Z: Up (positive altitude)

  IMPORTANT: The ENU origin may be offset from ground level. Check your
  telemetry to confirm if drone_altitude_agl already accounts for this.
  Some setups have origin at 0.56m above ground - if so, adjust Z_plane accordingly.

- Body frame: FLD (Forward-Left-Down) - common drone convention
  * X: Forward (in direction of flight)
  * Y: Left (port side)
  * Z: Down (toward ground)

- Camera frame: Standard computer vision convention
  * X: Right (in image)
  * Y: Down (in image)
  * Z: Forward (into scene, depth)

============================================================================
PHYSICAL SETUP
============================================================================

Camera mounting:
- Facing forward with 10° downward tilt (pitch = -10°)
- Offset: 21cm below body frame origin (Z_body = +0.21m)
- No forward/lateral offset from body center

Calibration (RpiCam Global Shutter imx296, 6mm lens):
- fx = 1592.257037, fy = 1513.221924
- cx = 640.451350, cy = 434.127426
- Distortion (plumb_bob): k1=-0.494101, k2=0.262606, p1=0.000923, p2=-0.002056, k3=0

NOTE: The strong radial distortion (k1=-0.494) makes undistortion CRITICAL.
Without undistortion, expect 0.5-2m position errors, especially at image edges.

============================================================================
HEIGHT REFERENCES
============================================================================

For person detection, two common reference planes:
- Feet (ground contact): Z_plane = 0.0m (ground level)
- Body center (center of mass): Z_plane = 0.85m (typical human CoM height)

Use 'bottom' tracking point for feet, 'center' for body center.

============================================================================
METHODS AVAILABLE
============================================================================

1. Homography method (default, use_ray_plane=False):
   - Classic H(Z) plane-to-plane mapping
   - Fast, works well for calibrated cameras in level flight
   - Less robust with large attitude angles or strong distortion
   - NOW INCLUDES UNDISTORTION (critical improvement)

2. Ray-plane intersection (recommended, use_ray_plane=True):
   - Direct 3D ray from camera through pixel, intersected with Z=Z_plane
   - More robust with distortion, attitude variations, and terrain
   - Slightly slower but more accurate
   - Recommended in technical documentation

Both methods now support lens undistortion (enabled by default).

============================================================================
VALIDATION & SANITY CHECKS
============================================================================

After calculating 3D position, validate results:
- Check that v_w[z] < 0 for downward-facing camera
- Verify t > 0 (ray intersects plane in front of camera)
- Reproject 3D point back to image and compare with detection
- Typical reprojection error should be < 10 pixels for good calibration

============================================================================
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, List
import math

@dataclass
class CameraParams:
    """Camera intrinsic parameters - CALIBRATED VALUES"""
    width: int = 1280
    height: int = 960

    # From calibration data (RpiCam Global Shutter imx296, 6mm lens)
    fx: float = 1592.257037  # Focal length in pixels (x)
    fy: float = 1513.221924  # Focal length in pixels (y)
    cx: float = 640.451350  # Principal point x
    cy: float = 434.127426  # Principal point y

    # Distortion coefficients [k1, k2, p1, p2, k3]
    distortion: tuple = (-0.494101, 0.262606, 0.000923, -0.002056, 0.0)

    @property
    def K(self) -> np.ndarray:
        """Camera intrinsic matrix"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)

@dataclass
class DroneAttitude:
    """Drone attitude (orientation) in radians"""
    roll: float = 0.0   # Rotation around X axis
    pitch: float = 0.0  # Rotation around Y axis
    yaw: float = 0.0    # Rotation around Z axis

@dataclass
class CameraMount:
    """Camera mounting parameters relative to body frame

    Body frame: X=forward, Y=left, Z=down
    """
    # Camera is mounted 21cm below body frame origin
    offset_x: float = 0.0  # meters forward (body frame X)
    offset_y: float = 0.0  # meters left (body frame Y)
    offset_z: float = 0.21  # meters down (body frame Z)

    # Camera mounting angle: 10° down from horizontal
    pitch_angle: float = -0.174533  # -10 degrees in radians (negative = down)

    # Camera to body rotation
    # Camera points forward with 10° downward tilt
    def get_R_bc(self) -> np.ndarray:
        """Get rotation matrix from camera to body frame

        Transforms camera frame (x-right, y-down, z-forward) to
        body frame (x-forward, y-left, z-down).

        Camera physical mounting: facing forward with 10° downward tilt
        """
        # Base rotation: camera facing forward
        # cam_x (right in image) -> -body_y (right = -left)
        # cam_y (down in image)  -> body_z (down)
        # cam_z (forward/depth)  -> body_x (forward)
        R_base = np.array([
            [0,  0, 1],   # body_x = cam_z (forward from depth)
            [-1, 0, 0],   # body_y = -cam_x (left from -right)
            [0,  1, 0]    # body_z = cam_y (down from down)
        ], dtype=np.float64)

        # Pitch rotation (around body Y-axis) for 10° downward tilt
        # Applied in body frame to tilt the camera down
        cos_pitch = np.cos(self.pitch_angle)
        sin_pitch = np.sin(self.pitch_angle)
        R_pitch = np.array([
            [cos_pitch, 0, sin_pitch],   # Rotation around Y
            [0, 1, 0],
            [-sin_pitch, 0, cos_pitch]
        ], dtype=np.float64)

        # Combined rotation: apply pitch in body frame after base rotation
        return R_pitch @ R_base

@dataclass
class Person3D:
    """3D position of detected person in ENU frame

    ENU frame (East-North-Up) matches the telemetry coordinate system.
    Position is relative to drone's current position.
    """
    # Position in ENU (East-North-Up) frame relative to drone
    x_east: float      # East from drone (meters, positive = east)
    y_north: float     # North from drone (meters, positive = north)
    z_up: float        # Up from drone (meters, positive = up, negative = down)

    # Altitude above ground level (positive up)
    height_agl: float

    # Distance metrics
    horizontal_distance: float

    # Original detection info
    bbox_2d: Tuple[float, float, float, float]
    confidence: float = 0.0

    # Global coordinates (if available)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude_msl: Optional[float] = None

class HomographyCalculator:
    """
    Calculate 3D positions using homography method or ray-plane intersection

    Two methods available:
    1. Homography (default): Classic H(Z) mapping for planar scenes
    2. Ray-plane (recommended): More robust with distortion and attitude variations

    Maps pixels to world points on fixed Z planes
    """

    HUMAN_HEIGHT = 1.7  # Average human height in meters
    HUMAN_CENTER_HEIGHT = 0.85  # Center of mass height

    def __init__(self, camera_params: Optional[CameraParams] = None,
                 camera_mount: Optional[CameraMount] = None,
                 use_ray_plane: bool = False):
        self.camera = camera_params or CameraParams()
        self.mount = camera_mount or CameraMount()
        self.use_ray_plane = use_ray_plane

        # Get camera to body rotation
        self.R_bc = self.mount.get_R_bc()

    def undistort_plumb_bob(self, xd: float, yd: float, max_iterations: int = 5) -> Tuple[float, float]:
        """
        Remove plumb_bob distortion from normalized image coordinates

        Uses iterative fixed-point method to solve for undistorted coordinates:
        r² = xu² + yu²
        xd = xu(1 + k1*r² + k2*r⁴ + k3*r⁶) + 2*p1*xu*yu + p2(r² + 2*xu²)
        yd = yu(1 + k1*r² + k2*r⁴ + k3*r⁶) + p1(r² + 2*yu²) + 2*p2*xu*yu

        Args:
            xd, yd: Distorted normalized coordinates
            max_iterations: Number of iterations (default 5)

        Returns:
            (xu, yu): Undistorted normalized coordinates
        """
        k1, k2, p1, p2, k3 = self.camera.distortion

        # Initial guess: undistorted = distorted
        xu, yu = xd, yd

        # Iterative refinement
        for _ in range(max_iterations):
            r2 = xu*xu + yu*yu
            r4 = r2 * r2
            r6 = r4 * r2

            # Radial distortion factor
            radial = 1.0 + k1*r2 + k2*r4 + k3*r6

            # Tangential distortion components
            x_tang = 2.0*p1*xu*yu + p2*(r2 + 2.0*xu*xu)
            y_tang = p1*(r2 + 2.0*yu*yu) + 2.0*p2*xu*yu

            # Solve for undistorted coordinates
            if abs(radial) > 1e-8:
                xu = (xd - x_tang) / radial
                yu = (yd - y_tang) / radial

        return xu, yu

    def pixel_to_normalized(self, u: float, v: float, undistort: bool = True) -> Tuple[float, float, float]:
        """
        Convert pixel coordinates to normalized camera coordinates

        Args:
            u, v: Pixel coordinates
            undistort: If True, apply undistortion (recommended)

        Returns:
            (x, y, z): Normalized camera ray direction [x, y, 1.0]
        """
        # Convert to normalized distorted coordinates
        xd = (u - self.camera.cx) / self.camera.fx
        yd = (v - self.camera.cy) / self.camera.fy

        if undistort:
            # Remove distortion
            xu, yu = self.undistort_plumb_bob(xd, yd)
            return xu, yu, 1.0
        else:
            return xd, yd, 1.0

    def quaternion_to_rotation_matrix(self, qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
        """
        Convert quaternion to rotation matrix (body to world/ENU)

        ASSUMPTION: The quaternion represents body-to-ENU rotation, assuming:
        - Starting orientation: drone horizontal (roll=0, pitch=0) pointing north (yaw=0)
        - Body frame: FLD (x-forward, y-left, z-down)
        - World frame: ENU (x-east, y-north, z-up)

        If the drone started in a different orientation, this will be incorrect!

        Args:
            qw, qx, qy, qz: Quaternion components (w, x, y, z)

        Returns:
            3x3 rotation matrix R_wb (body to world)
        """
        # Direct quaternion to rotation matrix conversion (standard formula)
        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)]
        ])
        return R

    def euler_to_rotation_matrix(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        """
        Convert Euler angles to rotation matrix (body to world)
        Using ZYX (yaw-pitch-roll) order

        Args:
            roll, pitch, yaw: Euler angles in radians

        Returns:
            3x3 rotation matrix R_wb (body to world)
        """
        # Roll (rotation around X)
        cr, sr = np.cos(roll), np.sin(roll)
        Rx = np.array([
            [1, 0, 0],
            [0, cr, -sr],
            [0, sr, cr]
        ])

        # Pitch (rotation around Y)
        cp, sp = np.cos(pitch), np.sin(pitch)
        Ry = np.array([
            [cp, 0, sp],
            [0, 1, 0],
            [-sp, 0, cp]
        ])

        # Yaw (rotation around Z)
        cy, sy = np.cos(yaw), np.sin(yaw)
        Rz = np.array([
            [cy, -sy, 0],
            [sy, cy, 0],
            [0, 0, 1]
        ])

        # Combined rotation (yaw, then pitch, then roll)
        R_wb = Rz @ Ry @ Rx
        return R_wb

    def ray_plane_intersection(self, u: float, v: float, Z_plane: float,
                               drone_altitude_agl: float,
                               R_wb: Optional[np.ndarray] = None,
                               undistort: bool = True) -> Optional[Tuple[float, float]]:
        """
        Calculate 3D position using ray-plane intersection method (RECOMMENDED)

        This is the method recommended in the technical report. More robust than
        homography when dealing with lens distortion and attitude variations.

        Steps:
        1. Convert pixel to normalized coordinates (with undistort)
        2. Transform ray to world frame: v_w = R_wb @ R_bc @ v_cam
        3. Intersect ray with horizontal plane at Z=Z_plane
        4. Return (X_east, Y_north) position

        Args:
            u, v: Pixel coordinates
            Z_plane: Height of horizontal plane in ENU frame (0 for ground, 0.85 for center)
            drone_altitude_agl: Drone altitude above ground level (meters)
            R_wb: Body to world (ENU) rotation matrix (if None, assume level flight)
            undistort: Apply lens undistortion (highly recommended)

        Returns:
            (X_east, Y_north) if successful, None if ray is parallel to plane
        """
        # 1. Convert pixel to normalized camera coordinates (with undistort)
        xu, yu, _ = self.pixel_to_normalized(u, v, undistort=undistort)

        # 2. Ray direction in camera frame
        v_cam = np.array([xu, yu, 1.0])

        # 3. Get rotation matrices
        if R_wb is None:
            R_wb = np.eye(3)  # Level flight

        # Camera to world: R_wc = R_wb @ R_bc
        R_cw = R_wb @ self.R_bc

        # 4. Transform ray to world frame
        v_w = R_cw @ v_cam

        # 5. Camera center position in world (ENU frame)
        # Drone position
        body_pos = np.array([0.0, 0.0, drone_altitude_agl])

        # Camera offset from body (transformed to world frame)
        camera_offset_body = np.array([
            self.mount.offset_x,
            self.mount.offset_y,
            self.mount.offset_z
        ])
        camera_offset_world = R_wb @ camera_offset_body
        C_w = body_pos + camera_offset_world

        # 6. Ray-plane intersection
        # Ray: P(t) = C_w + t * v_w
        # Plane: Z = Z_plane
        # Solve: C_w[2] + t * v_w[2] = Z_plane
        #        t = (Z_plane - C_w[2]) / v_w[2]

        eps = 1e-6
        if abs(v_w[2]) < eps:
            # Ray is nearly parallel to plane
            return None

        t = (Z_plane - C_w[2]) / v_w[2]

        # Sanity check: t should be positive for ray going forward
        if t <= 0:
            # Ray intersects plane behind camera (invalid)
            return None

        # 7. Calculate intersection point
        P_world = C_w + t * v_w

        X_east = P_world[0]
        Y_north = P_world[1]

        return float(X_east), float(Y_north)

    def compute_homography(self, Z0: float, drone_altitude_agl: float,
                          R_wb: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute homography matrix H(Z0) that maps pixels to world plane at height Z0

        Following the formula:
        H(Z0) = K * [r1 r2 t_wc + r3*Z0]

        Where r1, r2, r3 are columns of R_wc (world->camera rotation)

        Args:
            Z0: Height of the plane in ENU world frame (0 for ground, positive up)
            drone_altitude_agl: Drone height above ground level (positive)
            R_wb: Body to world (ENU) rotation matrix (if None, assume level flight)

        Returns:
            3x3 homography matrix
        """
        # Get body to world rotation (body to ENU)
        if R_wb is None:
            R_wb = np.eye(3)

        # Camera to world: R_wc = R_wb @ R_bc (camera to ENU)
        R_cw = R_wb @ self.R_bc  # Camera to world (ENU)

        # World to camera is the transpose
        R_wc = R_cw.T

        # Camera center position in world (ENU frame)
        # Drone is at (0, 0, +altitude_agl) in ENU (z up, positive for height)
        # Camera is offset from drone body
        body_pos = np.array([0, 0, drone_altitude_agl])
        camera_offset_body = np.array([self.mount.offset_x,
                                      self.mount.offset_y,
                                      self.mount.offset_z])
        # Note: offset_z is "down" in body frame, so negative in ENU
        camera_offset_world = R_wb @ camera_offset_body
        C = body_pos + camera_offset_world

        # Translation: t_wc = -R_wc * C
        t_wc = -R_wc @ C

        # Extract columns of R_wc
        r1 = R_wc[:, 0:1]  # Keep as column vector
        r2 = R_wc[:, 1:2]
        r3 = R_wc[:, 2:3]

        # In ENU, Z is up, so ground is at Z=0, person at Z=+Z0 (positive for up)
        # Z0 is already in ENU convention (positive up)

        # Build homography: H = K * [r1 r2 t_wc + r3*Z0]
        H_content = np.hstack([r1, r2, t_wc.reshape(3,1) + r3 * Z0])
        H = self.camera.K @ H_content

        return H

    def pixel_to_world(self, u: float, v: float, H: np.ndarray, undistort: bool = True) -> Tuple[float, float]:
        """
        Map pixel to world coordinates using homography

        IMPORTANT: This function now supports undistortion. It is HIGHLY recommended
        to use undistort=True (default) to correct for lens distortion before applying
        homography. Without undistortion, errors of 0.5-2m are common, especially at
        image edges.

        Args:
            u, v: Pixel coordinates
            H: Homography matrix
            undistort: Apply lens undistortion (highly recommended, default True)

        Returns:
            (X, Y) world coordinates in ENU frame (East, North)
        """
        if undistort:
            # Convert to undistorted normalized coordinates, then back to pixels
            # This ensures homography works with corrected geometry
            xu, yu, _ = self.pixel_to_normalized(u, v, undistort=True)

            # Convert back to pixel coordinates (undistorted principal point)
            u_undist = xu * self.camera.fx + self.camera.cx
            v_undist = yu * self.camera.fy + self.camera.cy

            # Use undistorted pixel coordinates
            pixel_homo = np.array([u_undist, v_undist, 1.0])
        else:
            # Use raw pixel coordinates (not recommended)
            pixel_homo = np.array([u, v, 1.0])

        # Inverse mapping: world = H^(-1) * pixel
        try:
            H_inv = np.linalg.inv(H)
            world_homo = H_inv @ pixel_homo

            # Normalize homogeneous coordinates
            if abs(world_homo[2]) > 1e-8:
                X = world_homo[0] / world_homo[2]  # East
                Y = world_homo[1] / world_homo[2]  # North
                return float(X), float(Y)
            else:
                return 0.0, 0.0
        except:
            return 0.0, 0.0

    def calculate_3d_position(self,
                            bbox: Tuple[float, float, float, float],
                            drone_altitude_agl: float,
                            attitude: Optional[DroneAttitude] = None,
                            quaternion: Optional[Tuple[float, float, float, float]] = None,
                            target_height: float = HUMAN_CENTER_HEIGHT,
                            undistort: bool = True) -> Person3D:
        """
        Calculate 3D position of person from 2D bounding box

        Two methods available:
        1. Homography (default): H(Z) mapping - fast but less robust
        2. Ray-plane (use_ray_plane=True): More robust with distortion and attitude

        Both methods now support lens undistortion (highly recommended).

        Args:
            bbox: Bounding box (x1, y1, x2, y2) in pixels
            drone_altitude_agl: Drone height above ground (positive, meters)
            attitude: Drone attitude as Euler angles (optional)
            quaternion: Drone attitude as quaternion (qw, qx, qy, qz) (optional)
            target_height: Height of target plane (0 for ground, 0.85 for person center)
            undistort: Apply lens undistortion (highly recommended, default True)

        Returns:
            Person3D object with calculated position in ENU frame
        """
        x1, y1, x2, y2 = bbox

        # Use center of bounding box
        u_center = 0.5 * (x1 + x2)
        v_center = 0.5 * (y1 + y2)

        # Get rotation matrix (body to ENU world)
        R_wb = None
        if quaternion is not None:
            qw, qx, qy, qz = quaternion
            R_wb = self.quaternion_to_rotation_matrix(qw, qx, qy, qz)
        elif attitude is not None:
            R_wb = self.euler_to_rotation_matrix(attitude.roll, attitude.pitch, attitude.yaw)
        else:
            R_wb = np.eye(3)  # Level flight

        # Calculate 3D position using selected method
        if self.use_ray_plane:
            # METHOD 1: Ray-plane intersection (RECOMMENDED)
            result = self.ray_plane_intersection(
                u_center, v_center,
                Z_plane=target_height,
                drone_altitude_agl=drone_altitude_agl,
                R_wb=R_wb,
                undistort=undistort
            )

            if result is None:
                # Ray parallel to plane or invalid intersection
                # Fallback to (0, 0)
                X_east, Y_north = 0.0, 0.0
            else:
                X_east, Y_north = result

        else:
            # METHOD 2: Homography (classic method)
            H = self.compute_homography(target_height, drone_altitude_agl, R_wb)
            X_east, Y_north = self.pixel_to_world(u_center, v_center, H, undistort=undistort)

        # In ENU frame, up is positive
        # Person is below drone: z_up is negative relative to drone
        Z_up = target_height - drone_altitude_agl

        # Calculate horizontal distance
        horizontal_dist = np.sqrt(X_east**2 + Y_north**2)

        # Create Person3D object
        person = Person3D(
            x_east=X_east,
            y_north=Y_north,
            z_up=Z_up,
            height_agl=target_height,
            horizontal_distance=horizontal_dist,
            bbox_2d=bbox,
            confidence=1.0
        )

        return person

    def calculate_multiple_heights(self,
                                  bbox: Tuple[float, float, float, float],
                                  drone_altitude_agl: float,
                                  R_wb: Optional[np.ndarray] = None) -> dict:
        """
        Calculate positions at multiple heights (feet, center, head)

        Args:
            bbox: Bounding box (x1, y1, x2, y2)
            drone_altitude_agl: Drone height above ground
            R_wb: Body to world (ENU) rotation matrix

        Returns:
            Dictionary with positions at different heights in ENU frame
        """
        x1, y1, x2, y2 = bbox
        u_center = 0.5 * (x1 + x2)
        v_center = 0.5 * (y1 + y2)

        results = {}

        # Calculate for different heights
        heights = {
            'feet': 0.0,
            'center': self.HUMAN_CENTER_HEIGHT,
            'head': self.HUMAN_HEIGHT
        }

        for name, height in heights.items():
            H = self.compute_homography(height, drone_altitude_agl, R_wb)
            X, Y = self.pixel_to_world(u_center, v_center, H)
            results[name] = {
                'x_east': X,
                'y_north': Y,
                'z_up': height - drone_altitude_agl,  # ENU: negative = below drone
                'height_agl': height
            }

        return results

    def reproject_3d_to_pixel(self, x_east: float, y_north: float, z_up: float,
                              drone_altitude_agl: float,
                              R_wb: Optional[np.ndarray] = None,
                              apply_distortion: bool = True) -> Tuple[float, float]:
        """
        Reproject 3D world position back to pixel coordinates

        Useful for validation: compare reprojected pixel with original detection.
        Good calibration should have reprojection error < 10 pixels.

        Args:
            x_east, y_north, z_up: Position in ENU frame relative to drone
            drone_altitude_agl: Drone altitude above ground
            R_wb: Body to world rotation matrix
            apply_distortion: Apply lens distortion to match real image (default True)

        Returns:
            (u, v): Pixel coordinates
        """
        if R_wb is None:
            R_wb = np.eye(3)

        # 1. World position (absolute in ENU)
        P_world = np.array([x_east, y_north, z_up + drone_altitude_agl])

        # 2. Drone and camera position
        body_pos = np.array([0.0, 0.0, drone_altitude_agl])
        camera_offset_body = np.array([
            self.mount.offset_x,
            self.mount.offset_y,
            self.mount.offset_z
        ])
        camera_offset_world = R_wb @ camera_offset_body
        C_w = body_pos + camera_offset_world

        # 3. Point in camera frame
        # R_wc = (R_wb @ R_bc)^T
        R_cw = R_wb @ self.R_bc
        R_wc = R_cw.T

        P_rel_world = P_world - C_w
        P_cam = R_wc @ P_rel_world

        # 4. Project to normalized image plane
        if abs(P_cam[2]) < 1e-6:
            return 0.0, 0.0  # Behind camera

        x_norm = P_cam[0] / P_cam[2]
        y_norm = P_cam[1] / P_cam[2]

        # 5. Apply distortion (if requested)
        if apply_distortion:
            k1, k2, p1, p2, k3 = self.camera.distortion

            r2 = x_norm**2 + y_norm**2
            r4 = r2 * r2
            r6 = r4 * r2

            radial = 1.0 + k1*r2 + k2*r4 + k3*r6

            x_dist = x_norm * radial + 2.0*p1*x_norm*y_norm + p2*(r2 + 2.0*x_norm**2)
            y_dist = y_norm * radial + p1*(r2 + 2.0*y_norm**2) + 2.0*p2*x_norm*y_norm

            x_norm, y_norm = x_dist, y_dist

        # 6. Convert to pixel coordinates
        u = x_norm * self.camera.fx + self.camera.cx
        v = y_norm * self.camera.fy + self.camera.cy

        return float(u), float(v)

    def validate_3d_position(self, person: Person3D, drone_altitude_agl: float,
                            R_wb: Optional[np.ndarray] = None,
                            max_reprojection_error: float = 20.0) -> dict:
        """
        Validate a calculated 3D position with sanity checks

        Args:
            person: Person3D object to validate
            drone_altitude_agl: Drone altitude
            R_wb: Rotation matrix used in calculation
            max_reprojection_error: Maximum acceptable reprojection error in pixels

        Returns:
            Dictionary with validation results and diagnostics
        """
        validation = {
            'valid': True,
            'warnings': [],
            'errors': [],
            'diagnostics': {}
        }

        # 1. Check horizontal distance is reasonable
        if person.horizontal_distance < 0.5:
            validation['warnings'].append('Person very close to drone (<0.5m)')
        if person.horizontal_distance > 100.0:
            validation['warnings'].append('Person very far from drone (>100m)')
            validation['valid'] = False
            validation['errors'].append('Distance exceeds reasonable range')

        # 2. Check height is reasonable
        if person.height_agl < -0.5 or person.height_agl > 3.0:
            validation['warnings'].append(f'Unusual height: {person.height_agl:.2f}m AGL')

        # 3. Reprojection test
        u_reproj, v_reproj = self.reproject_3d_to_pixel(
            person.x_east, person.y_north, person.z_up,
            drone_altitude_agl, R_wb, apply_distortion=True
        )

        # Original detection center
        x1, y1, x2, y2 = person.bbox_2d
        u_orig = 0.5 * (x1 + x2)
        v_orig = 0.5 * (y1 + y2)

        reproj_error = np.sqrt((u_reproj - u_orig)**2 + (v_reproj - v_orig)**2)
        validation['diagnostics']['reprojection_error_px'] = float(reproj_error)
        validation['diagnostics']['reprojected_pixel'] = (float(u_reproj), float(v_reproj))
        validation['diagnostics']['original_pixel'] = (float(u_orig), float(v_orig))

        if reproj_error > max_reprojection_error:
            validation['valid'] = False
            validation['errors'].append(
                f'High reprojection error: {reproj_error:.1f}px (max: {max_reprojection_error}px)'
            )
        elif reproj_error > 10.0:
            validation['warnings'].append(
                f'Moderate reprojection error: {reproj_error:.1f}px'
            )

        return validation

    def global_position(self, x_east: float, y_north: float,
                       drone_lat: float, drone_lon: float) -> Tuple[float, float]:
        """
        Convert local ENU coordinates to global GPS coordinates

        Args:
            x_east: East offset from drone (meters)
            y_north: North offset from drone (meters)
            drone_lat: Drone latitude (degrees)
            drone_lon: Drone longitude (degrees)

        Returns:
            (latitude, longitude) of the target
        """
        R_earth = 6371000.0  # Earth radius in meters

        # North offset to latitude change
        dlat_deg = (y_north / R_earth) * (180.0 / np.pi)

        # East offset to longitude change (accounting for latitude)
        dlon_deg = (x_east / (R_earth * np.cos(np.radians(drone_lat)))) * (180.0 / np.pi)

        target_lat = drone_lat + dlat_deg
        target_lon = drone_lon + dlon_deg

        return target_lat, target_lon


def test_homography():
    """Test the homography calculator"""
    print("Testing Homography Calculator (ENU frame)")
    print("="*50)

    calc = HomographyCalculator()

    # Test case: drone at 25m AGL, detection at pixel (1200, 700)
    bbox = (1150, 650, 1250, 750)  # 100x100 pixel bbox
    drone_altitude = 25.0

    # Test 1: Level flight (no attitude)
    print("\nTest 1: Level flight")
    person = calc.calculate_3d_position(bbox, drone_altitude)
    print(f"  Drone altitude: {drone_altitude}m AGL")
    print(f"  Bbox center: ({(bbox[0]+bbox[2])/2}, {(bbox[1]+bbox[3])/2})")
    print(f"  Person position (ENU, relative to drone):")
    print(f"    East: {person.x_east:.2f}m")
    print(f"    North: {person.y_north:.2f}m")
    print(f"    Up: {person.z_up:.2f}m (negative = below drone)")
    print(f"    Height AGL: {person.height_agl:.2f}m")
    print(f"    Horizontal distance: {person.horizontal_distance:.2f}m")

    # Test 2: With attitude
    print("\nTest 2: With attitude (roll=0.1, pitch=-0.05, yaw=45°)")
    attitude = DroneAttitude(roll=0.1, pitch=-0.05, yaw=np.radians(45))
    person_att = calc.calculate_3d_position(bbox, drone_altitude, attitude=attitude)
    print(f"  Person position (ENU):")
    print(f"    East: {person_att.x_east:.2f}m")
    print(f"    North: {person_att.y_north:.2f}m")
    print(f"    Up: {person_att.z_up:.2f}m")
    print(f"    Horizontal distance: {person_att.horizontal_distance:.2f}m")

    # Test 3: Multiple heights
    print("\nTest 3: Multiple heights")
    positions = calc.calculate_multiple_heights(bbox, drone_altitude)
    for name, pos in positions.items():
        print(f"  {name}: E={pos['x_east']:.2f}m, N={pos['y_north']:.2f}m, Z_up={pos['z_up']:.2f}m")

    # Test 4: Global position
    print("\nTest 4: Global position conversion")
    drone_lat, drone_lon = 52.5200, 13.4050  # Example: Berlin
    target_lat, target_lon = calc.global_position(
        person.x_east, person.y_north, drone_lat, drone_lon
    )
    print(f"  Drone GPS: {drone_lat:.6f}°, {drone_lon:.6f}°")
    print(f"  Target GPS: {target_lat:.6f}°, {target_lon:.6f}°")


if __name__ == "__main__":
    test_homography()