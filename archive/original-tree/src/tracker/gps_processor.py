#!/usr/bin/env python3
"""
GPS Data Processor for Multi-View Tracking Validation
Loads and processes smartphone GPS tracks for ground truth comparison
"""

import numpy as np
import pandas as pd
from pathlib import Path
import math
from scipy.interpolate import interp1d
from typing import Dict, Tuple, Optional, List


class GPSProcessor:
    """
    Process GPS tracking data from smartphones for validation
    """

    def __init__(self, base_path: str = "data/multi-view-dataset/gps_recordings_persons"):
        self.base_path = Path(base_path)
        self.gps_data = {}
        self.time_metadata = {}

    def load_gps_track(self, person_name: str) -> Optional[pd.DataFrame]:
        """
        Load GPS track for a specific person

        Args:
            person_name: 'leon' or 'mats'

        Returns:
            DataFrame with GPS data or None if not available
        """
        track_path = self.base_path / f"Track_{person_name}" / "Location.csv"

        if not track_path.exists():
            print(f"GPS track not found: {track_path}")
            return None

        # Load GPS data
        df = pd.read_csv(track_path)

        # Check if data is available
        if len(df) == 0:
            print(f"No GPS data available for {person_name}")
            return None

        # Clean column names (remove quotes and spaces)
        df.columns = [col.strip('"').replace(' ', '_').replace('(', '').replace(')', '') for col in df.columns]

        # Store in dictionary
        self.gps_data[person_name] = df

        # Load time metadata if available
        time_meta_path = self.base_path / f"Track_{person_name}" / "meta" / "time.csv"
        if time_meta_path.exists():
            time_df = pd.read_csv(time_meta_path)
            time_df.columns = [col.strip('"').replace(' ', '_') for col in time_df.columns]
            self.time_metadata[person_name] = time_df
            print(f"Loaded time metadata for {person_name}")

        print(f"Loaded {len(df)} GPS points for {person_name}")
        print(f"Time range: {df['Time_s'].min():.2f}s to {df['Time_s'].max():.2f}s")

        return df

    def get_gps_start_time_utc(self, person_name: str) -> Optional[float]:
        """
        Get the UTC timestamp of GPS recording start

        Args:
            person_name: 'leon' or 'mats'

        Returns:
            UTC timestamp in seconds or None
        """
        if person_name not in self.time_metadata:
            return None

        time_df = self.time_metadata[person_name]
        # Find START event
        start_events = time_df[time_df['event'] == 'START']
        if len(start_events) > 0:
            # Get first start event
            system_time = start_events.iloc[0]['system_time']
            return float(system_time)

        return None

    def convert_gps_to_local(self, gps_df: pd.DataFrame,
                              ref_lat: float = None, ref_lon: float = None) -> pd.DataFrame:
        """
        Convert GPS coordinates (lat/lon) to local ENU coordinates (meters)

        Args:
            gps_df: DataFrame with Latitude_° and Longitude_° columns
            ref_lat: Reference latitude (if None, uses first valid point)
            ref_lon: Reference longitude (if None, uses first valid point)

        Returns:
            DataFrame with added x_local, y_local columns (meters in ENU)
        """
        # Filter out invalid GPS points
        valid_mask = ~(gps_df['Latitude_°'].isna() | gps_df['Longitude_°'].isna())
        valid_points = gps_df[valid_mask].copy()

        if len(valid_points) == 0:
            print("No valid GPS points to convert")
            return gps_df

        # Set reference point (first valid GPS position if not provided)
        if ref_lat is None or ref_lon is None:
            ref_lat = valid_points.iloc[0]['Latitude_°']
            ref_lon = valid_points.iloc[0]['Longitude_°']
            print(f"Using reference point: Lat={ref_lat:.7f}, Lon={ref_lon:.7f}")

        # Convert to local coordinates using equirectangular approximation
        # Good for small areas (< few km)
        R_earth = 6371000  # Earth radius in meters

        # Calculate scaling factors
        lat_to_meters = R_earth * math.pi / 180.0  # meters per degree latitude
        lon_to_meters = lat_to_meters * math.cos(math.radians(ref_lat))  # adjusted for latitude

        # Calculate local coordinates (ENU - East, North, Up)
        gps_df['x_local'] = (gps_df['Longitude_°'] - ref_lon) * lon_to_meters  # East
        gps_df['y_local'] = (gps_df['Latitude_°'] - ref_lat) * lat_to_meters   # North
        gps_df['z_local'] = gps_df['Height_m'].fillna(0.0)  # Up (use 0 if NaN)

        # Mark invalid points
        gps_df.loc[~valid_mask, ['x_local', 'y_local', 'z_local']] = np.nan

        return gps_df

    def interpolate_gps_to_timestamps(self, gps_df: pd.DataFrame,
                                       target_timestamps: np.ndarray,
                                       gps_start_utc: float) -> pd.DataFrame:
        """
        Interpolate GPS positions to target timestamps

        Args:
            gps_df: GPS data with Time_s and local coordinates
            target_timestamps: Target timestamps in nanoseconds (UTC)
            gps_start_utc: GPS recording start time in UTC seconds

        Returns:
            DataFrame with interpolated GPS positions at target timestamps
        """
        # Convert target timestamps from nanoseconds to seconds
        target_times_s = target_timestamps / 1e9

        # Calculate GPS timestamps in UTC
        gps_times_utc = gps_start_utc + gps_df['Time_s'].values

        # Filter valid GPS points for interpolation
        valid_mask = ~(gps_df['x_local'].isna() | gps_df['y_local'].isna())
        valid_gps = gps_df[valid_mask]

        if len(valid_gps) < 2:
            print("Not enough valid GPS points for interpolation")
            return pd.DataFrame()

        valid_gps_times = gps_start_utc + valid_gps['Time_s'].values

        # Create interpolation functions
        interp_x = interp1d(valid_gps_times, valid_gps['x_local'].values,
                            kind='linear', bounds_error=False, fill_value=np.nan)
        interp_y = interp1d(valid_gps_times, valid_gps['y_local'].values,
                            kind='linear', bounds_error=False, fill_value=np.nan)
        interp_z = interp1d(valid_gps_times, valid_gps['z_local'].values,
                            kind='linear', bounds_error=False, fill_value=0.0)

        # Interpolate velocity if available
        if 'Velocity_m/s' in valid_gps.columns:
            interp_vel = interp1d(valid_gps_times, valid_gps['Velocity_m/s'].values,
                                  kind='linear', bounds_error=False, fill_value=0.0)
        else:
            interp_vel = lambda t: np.zeros_like(t)

        # Interpolate accuracy if available
        if 'Horizontal_Accuracy_m' in valid_gps.columns:
            interp_acc = interp1d(valid_gps_times, valid_gps['Horizontal_Accuracy_m'].values,
                                  kind='linear', bounds_error=False, fill_value=np.nan)
        else:
            interp_acc = lambda t: np.full_like(t, np.nan)

        # Perform interpolation
        interp_df = pd.DataFrame({
            'timestamp_ns': target_timestamps,
            'timestamp_s': target_times_s,
            'x_local': interp_x(target_times_s),
            'y_local': interp_y(target_times_s),
            'z_local': interp_z(target_times_s),
            'velocity': interp_vel(target_times_s),
            'h_accuracy': interp_acc(target_times_s)
        })

        # Mark which points are within GPS recording time range
        interp_df['in_gps_range'] = (
            (target_times_s >= valid_gps_times.min()) &
            (target_times_s <= valid_gps_times.max())
        )

        return interp_df

    def get_gps_at_timestamp(self, person_name: str, timestamp_ns: int,
                              gps_start_utc: float) -> Optional[Dict]:
        """
        Get GPS position at a specific timestamp

        Args:
            person_name: 'leon' or 'mats'
            timestamp_ns: Timestamp in nanoseconds
            gps_start_utc: GPS recording start time in UTC seconds

        Returns:
            Dictionary with position and metadata or None
        """
        if person_name not in self.gps_data:
            return None

        gps_df = self.gps_data[person_name]
        timestamp_s = timestamp_ns / 1e9

        # Calculate GPS time relative to start
        gps_time = timestamp_s - gps_start_utc

        # Check if timestamp is within GPS recording range
        if gps_time < gps_df['Time_s'].min() or gps_time > gps_df['Time_s'].max():
            return None

        # Find nearest GPS points for interpolation
        idx = np.searchsorted(gps_df['Time_s'].values, gps_time)

        if idx == 0:
            # Use first point
            point = gps_df.iloc[0]
        elif idx >= len(gps_df):
            # Use last point
            point = gps_df.iloc[-1]
        else:
            # Interpolate between points
            t0, t1 = gps_df.iloc[idx - 1]['Time_s'], gps_df.iloc[idx]['Time_s']
            alpha = (gps_time - t0) / (t1 - t0) if t1 != t0 else 0

            # Linear interpolation
            p0, p1 = gps_df.iloc[idx - 1], gps_df.iloc[idx]

            point = {}
            for col in ['x_local', 'y_local', 'z_local', 'Velocity_m/s', 'Horizontal_Accuracy_m']:
                if col in gps_df.columns:
                    v0, v1 = p0.get(col, 0), p1.get(col, 0)
                    if not (pd.isna(v0) or pd.isna(v1)):
                        point[col] = v0 + alpha * (v1 - v0)
                    else:
                        point[col] = np.nan

        return {
            'timestamp_ns': timestamp_ns,
            'gps_time_s': gps_time,
            'x': point.get('x_local', np.nan),
            'y': point.get('y_local', np.nan),
            'z': point.get('z_local', 0.0),
            'velocity': point.get('Velocity_m/s', 0.0),
            'h_accuracy': point.get('Horizontal_Accuracy_m', np.nan),
            'person': person_name
        }

    def load_all_tracks(self) -> Dict[str, pd.DataFrame]:
        """
        Load all available GPS tracks

        Returns:
            Dictionary mapping person names to DataFrames
        """
        tracks = {}
        for person in ['leon', 'mats']:
            df = self.load_gps_track(person)
            if df is not None and len(df) > 0:
                tracks[person] = df

        return tracks


def main():
    """Test GPS processor functionality"""
    processor = GPSProcessor()

    # Load Leon's track (Mats has no data)
    leon_gps = processor.load_gps_track('leon')

    if leon_gps is not None:
        # Get GPS start time
        gps_start_utc = processor.get_gps_start_time_utc('leon')
        print(f"\nGPS Start UTC: {gps_start_utc} ({pd.Timestamp(gps_start_utc, unit='s')})")

        # Convert to local coordinates
        leon_local = processor.convert_gps_to_local(leon_gps)

        # Show sample of converted data
        print("\nSample GPS data with local coordinates:")
        cols_to_show = ['Time_s', 'Latitude_°', 'Longitude_°', 'x_local', 'y_local',
                        'Velocity_m/s', 'Horizontal_Accuracy_m']
        available_cols = [c for c in cols_to_show if c in leon_local.columns]
        print(leon_local[available_cols].head(10))

        # Calculate trajectory statistics
        valid_points = leon_local[~leon_local['x_local'].isna()]
        if len(valid_points) > 1:
            x_range = valid_points['x_local'].max() - valid_points['x_local'].min()
            y_range = valid_points['y_local'].max() - valid_points['y_local'].min()
            total_distance = np.sum(np.sqrt(
                np.diff(valid_points['x_local'].values)**2 +
                np.diff(valid_points['y_local'].values)**2
            ))
            print(f"\nTrajectory statistics:")
            print(f"  X range: {x_range:.2f} meters")
            print(f"  Y range: {y_range:.2f} meters")
            print(f"  Total distance: {total_distance:.2f} meters")
            print(f"  Average accuracy: {leon_local['Horizontal_Accuracy_m'].mean():.2f} meters")


if __name__ == "__main__":
    main()