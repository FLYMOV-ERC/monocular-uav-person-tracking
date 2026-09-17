#!/usr/bin/env python3
"""
GPS Projector Module
Projects GPS positions onto camera image pixels using drone pose and camera parameters
"""

import numpy as np
import cv2
from typing import Optional, Tuple, List
from gps_processor import GPSProcessor
from time_synchronizer import TimeSynchronizer


class GPSProjector:
    """
    Projects GPS coordinates to image pixels
    """

    def __init__(self, params):
        """
        Initialize GPS projector with camera parameters

        Args:
            params: Parameters object with camera calibration
        """
        self.params = params
        self.K = self._get_intrinsic_matrix()
        self.dist_coeffs = params.dist_coeffs
        self.gps_processor = GPSProcessor()
        self.time_syncer = TimeSynchronizer()

        # Cache for GPS data
        self.gps_data = {}
        self.gps_reference = None

    def _get_intrinsic_matrix(self):
        """Build camera intrinsic matrix from parameters"""
        K = np.array([[self.params.fx, 0.0, self.params.cx],
                      [0.0, self.params.fy, self.params.cy],
                      [0.0, 0.0, 1.0]])
        return K

    def load_gps_track(self, person_name: str = 'leon') -> bool:
        """
        Load and prepare GPS track data

        Args:
            person_name: Name of person ('leon' or 'mats')

        Returns:
            True if successful
        """
        # Load GPS data
        gps_df = self.gps_processor.load_gps_track(person_name)

        if gps_df is None or len(gps_df) == 0:
            print(f"Failed to load GPS data for {person_name}")
            return False

        # Convert to local coordinates
        gps_df = self.gps_processor.convert_gps_to_local(gps_df,
                                                          ref_lat=self.gps_reference[0] if self.gps_reference else None,
                                                          ref_lon=self.gps_reference[1] if self.gps_reference else None)

        # Store processed data
        self.gps_data[person_name] = gps_df

        # Get GPS start time
        gps_start_utc = self.gps_processor.get_gps_start_time_utc(person_name)
        if gps_start_utc:
            self.gps_data[f"{person_name}_start_utc"] = gps_start_utc

        print(f"Loaded GPS track for {person_name}: {len(gps_df)} points")
        return True

    def set_reference_point(self, lat: float, lon: float):
        """
        Set GPS reference point for local coordinate conversion

        Args:
            lat: Reference latitude
            lon: Reference longitude
        """
        self.gps_reference = (lat, lon)
        print(f"Set GPS reference: Lat={lat:.7f}, Lon={lon:.7f}")

    def project_gps_to_pixel(self, gps_position_local: np.ndarray,
                              R_world2opt: np.ndarray,
                              t_world2opt: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Project GPS position (in local ENU coordinates) to image pixel

        Args:
            gps_position_local: [x, y, z] in meters (ENU local coordinates)
            R_world2opt: Rotation matrix from world to optical frame
            t_world2opt: Translation vector from world to optical frame

        Returns:
            (px, py) pixel coordinates or None if projection fails
        """
        try:
            # Convert rotation matrix to rotation vector (required by cv2.projectPoints)
            R_vec, _ = cv2.Rodrigues(R_world2opt)

            # Create 3D point (use ground level if z not provided)
            if len(gps_position_local) == 2:
                z_world = self.params.ground_z if hasattr(self.params, 'ground_z') else -0.56
                point_3d = np.array([[gps_position_local[0], gps_position_local[1], z_world]])
            else:
                point_3d = np.array([[gps_position_local[0], gps_position_local[1], gps_position_local[2]]])

            # Project 3D point to image plane
            projected, _ = cv2.projectPoints(
                point_3d,
                R_vec,
                t_world2opt,
                self.K,
                self.dist_coeffs
            )

            # Extract pixel coordinates
            px = int(projected[0][0][0])
            py = int(projected[0][0][1])

            return px, py

        except Exception as e:
            print(f"Error projecting GPS to pixel: {e}")
            return None

    def get_gps_at_frame(self, person_name: str, frame_timestamp_ns: int) -> Optional[dict]:
        """
        Get interpolated GPS position at specific frame timestamp

        Args:
            person_name: Person name ('leon' or 'mats')
            frame_timestamp_ns: Frame timestamp in nanoseconds

        Returns:
            Dictionary with GPS position and metadata or None
        """
        if person_name not in self.gps_data:
            print(f"No GPS data loaded for {person_name}")
            return None

        gps_start_utc = self.gps_data.get(f"{person_name}_start_utc")
        if gps_start_utc is None:
            print(f"No GPS start time for {person_name}")
            return None

        # Get GPS position at timestamp
        gps_pos = self.gps_processor.get_gps_at_timestamp(
            person_name, frame_timestamp_ns, gps_start_utc
        )

        return gps_pos

    def project_gps_trail(self, person_name: str,
                          frame_timestamps: np.ndarray,
                          R_world2opt_list: List[np.ndarray],
                          t_world2opt_list: List[np.ndarray],
                          trail_length: int = 50) -> List[Tuple[int, int]]:
        """
        Project GPS trail for multiple frames

        Args:
            person_name: Person name
            frame_timestamps: Array of frame timestamps
            R_world2opt_list: List of rotation matrices
            t_world2opt_list: List of translation vectors
            trail_length: Number of points in trail

        Returns:
            List of pixel coordinates for trail
        """
        trail_pixels = []

        for i in range(min(trail_length, len(frame_timestamps))):
            gps_pos = self.get_gps_at_frame(person_name, frame_timestamps[i])

            if gps_pos and not np.isnan(gps_pos['x']):
                gps_local = [gps_pos['x'], gps_pos['y']]
                pixel = self.project_gps_to_pixel(
                    gps_local,
                    R_world2opt_list[i],
                    t_world2opt_list[i]
                )
                if pixel:
                    trail_pixels.append(pixel)

        return trail_pixels

    def draw_gps_marker(self, frame: np.ndarray, px: int, py: int,
                        person_name: str = "GPS", color: Tuple[int, int, int] = (0, 255, 0),
                        accuracy: Optional[float] = None):
        """
        Draw GPS marker on frame

        Args:
            frame: Image frame
            px, py: Pixel coordinates
            person_name: Label for the marker
            color: BGR color tuple
            accuracy: GPS accuracy in meters (optional, draws uncertainty circle)
        """
        height, width = frame.shape[:2]

        # Check if point is within frame bounds
        if 0 <= px < width and 0 <= py < height:
            # Draw cross marker
            cv2.drawMarker(frame, (px, py), color, cv2.MARKER_CROSS, 20, 2)

            # Add label
            label = f"{person_name}"
            cv2.putText(frame, label, (px + 15, py - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw accuracy circle if provided
            if accuracy is not None and accuracy > 0:
                # Approximate pixels per meter (this should be calculated properly)
                # Using rough estimate: at 10m altitude, 1m ≈ 30 pixels
                pixels_per_meter = 30  # This should be calculated based on actual drone altitude
                radius = int(accuracy * pixels_per_meter)
                if radius > 0:
                    cv2.circle(frame, (px, py), radius, color, 1)
                    acc_text = f"{accuracy:.1f}m"
                    cv2.putText(frame, acc_text, (px + 15, py + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def draw_gps_trail(self, frame: np.ndarray, trail_pixels: List[Tuple[int, int]],
                       color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2):
        """
        Draw GPS trail on frame

        Args:
            frame: Image frame
            trail_pixels: List of pixel coordinates
            color: BGR color tuple
            thickness: Line thickness
        """
        if len(trail_pixels) < 2:
            return

        # Draw trail as connected line segments
        for i in range(1, len(trail_pixels)):
            pt1 = trail_pixels[i - 1]
            pt2 = trail_pixels[i]

            # Fade older points
            alpha = i / len(trail_pixels)
            fade_color = tuple(int(c * alpha) for c in color)

            cv2.line(frame, pt1, pt2, fade_color, thickness)

    def draw_gps_vs_tracking(self, frame: np.ndarray,
                              gps_pixel: Tuple[int, int],
                              track_pixel: Tuple[int, int]):
        """
        Visualize comparison between GPS and tracking

        Args:
            frame: Image frame
            gps_pixel: GPS position in pixels
            track_pixel: Tracking position in pixels
        """
        # Draw GPS marker (green)
        cv2.circle(frame, gps_pixel, 8, (0, 255, 0), 2)
        cv2.putText(frame, "GPS", (gps_pixel[0] + 10, gps_pixel[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Draw tracking marker (blue)
        cv2.circle(frame, track_pixel, 8, (255, 0, 0), 2)
        cv2.putText(frame, "Track", (track_pixel[0] + 10, track_pixel[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # Draw connecting line (yellow)
        cv2.line(frame, gps_pixel, track_pixel, (0, 255, 255), 1)

        # Calculate and display pixel distance
        pixel_dist = np.linalg.norm(np.array(gps_pixel) - np.array(track_pixel))
        mid_point = ((gps_pixel[0] + track_pixel[0]) // 2,
                     (gps_pixel[1] + track_pixel[1]) // 2)

        cv2.putText(frame, f"{pixel_dist:.1f}px", mid_point,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    def calculate_pixel_to_meter_scale(self, drone_altitude: float,
                                        focal_length: float) -> float:
        """
        Estimate pixels per meter based on drone altitude

        Args:
            drone_altitude: Drone altitude in meters
            focal_length: Camera focal length in pixels

        Returns:
            Approximate pixels per meter at ground level
        """
        # Simple pinhole camera model
        # pixels_per_meter = focal_length / altitude
        return focal_length / drone_altitude if drone_altitude > 0 else 30.0


def test_gps_projector():
    """Test GPS projector with sample data"""
    from multi_target_tracking_ulg import get_default_params

    # Initialize with default parameters
    params = get_default_params()
    projector = GPSProjector(params)

    # Test loading GPS data
    if projector.load_gps_track('leon'):
        print("GPS data loaded successfully")

        # Test projection with identity transform
        test_pos = np.array([10.0, 5.0, -0.56])  # 10m east, 5m north, ground level
        R_identity = np.eye(3)
        t_zero = np.zeros(3)

        pixel = projector.project_gps_to_pixel(test_pos, R_identity, t_zero)
        if pixel:
            print(f"Test projection: {test_pos} -> pixel {pixel}")
        else:
            print("Projection failed")
    else:
        print("Failed to load GPS data")


if __name__ == "__main__":
    test_gps_projector()