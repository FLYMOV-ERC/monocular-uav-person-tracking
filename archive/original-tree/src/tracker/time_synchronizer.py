#!/usr/bin/env python3
"""
Time Synchronization Module for Multi-View Tracking Validation
Synchronizes timestamps between GPS, video frames, and ULG telemetry
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict
from pathlib import Path


class TimeSynchronizer:
    """
    Handles time synchronization between different data sources
    """

    def __init__(self):
        # Known time references from data analysis
        self.gps_leon_start_utc = 1765981729.430  # 2025-12-17 15:28:49.430 UTC
        self.video_blue_start_utc = 1765981727.455  # First frame timestamp
        self.video_white_start_utc = None  # To be loaded

        # Computed offsets
        self.gps_to_video_offset = None
        self.ulg_to_video_offset = None

    def set_video_start_time(self, drone_name: str, timestamp_ns: int):
        """
        Set the video start time for a specific drone

        Args:
            drone_name: 'blue' or 'white'
            timestamp_ns: First frame timestamp in nanoseconds
        """
        timestamp_s = timestamp_ns / 1e9

        if drone_name == 'blue':
            self.video_blue_start_utc = timestamp_s
        elif drone_name == 'white':
            self.video_white_start_utc = timestamp_s

        print(f"Set {drone_name} drone video start: {timestamp_s} ({pd.Timestamp(timestamp_s, unit='s')})")

    def gps_time_to_video_time(self, gps_time_s: float, person_name: str = 'leon') -> float:
        """
        Convert GPS time (seconds from recording start) to video time

        Args:
            gps_time_s: Time in seconds from GPS recording start
            person_name: Person name (currently only 'leon' has data)

        Returns:
            Time in seconds from video start
        """
        if person_name == 'leon':
            gps_utc = self.gps_leon_start_utc + gps_time_s
        else:
            raise ValueError(f"No GPS start time for {person_name}")

        video_time = gps_utc - self.video_blue_start_utc
        return video_time

    def video_time_to_gps_time(self, video_time_s: float, person_name: str = 'leon') -> float:
        """
        Convert video time to GPS time

        Args:
            video_time_s: Time in seconds from video start
            person_name: Person name

        Returns:
            Time in seconds from GPS recording start
        """
        video_utc = self.video_blue_start_utc + video_time_s

        if person_name == 'leon':
            gps_time = video_utc - self.gps_leon_start_utc
        else:
            raise ValueError(f"No GPS start time for {person_name}")

        return gps_time

    def frame_timestamp_to_gps_time(self, frame_timestamp_ns: int, person_name: str = 'leon') -> float:
        """
        Convert frame timestamp (nanoseconds UTC) to GPS time

        Args:
            frame_timestamp_ns: Frame timestamp in nanoseconds
            person_name: Person name

        Returns:
            Time in seconds from GPS recording start
        """
        frame_utc = frame_timestamp_ns / 1e9

        if person_name == 'leon':
            gps_time = frame_utc - self.gps_leon_start_utc
        else:
            raise ValueError(f"No GPS start time for {person_name}")

        return gps_time

    def sync_gps_to_frames(self, gps_df: pd.DataFrame, frame_timestamps_ns: np.ndarray,
                            person_name: str = 'leon') -> pd.DataFrame:
        """
        Synchronize GPS data to video frame timestamps

        Args:
            gps_df: GPS DataFrame with Time_s column
            frame_timestamps_ns: Array of frame timestamps in nanoseconds
            person_name: Person name

        Returns:
            DataFrame with GPS data aligned to frame timestamps
        """
        # Convert frame timestamps to GPS time
        frame_utc = frame_timestamps_ns / 1e9

        if person_name == 'leon':
            gps_times = frame_utc - self.gps_leon_start_utc
        else:
            raise ValueError(f"No GPS start time for {person_name}")

        # Create DataFrame with frame-GPS time mapping
        sync_df = pd.DataFrame({
            'frame_timestamp_ns': frame_timestamps_ns,
            'frame_timestamp_s': frame_utc,
            'gps_time_s': gps_times,
            'frame_idx': np.arange(len(frame_timestamps_ns))
        })

        # Check which frames are within GPS recording range
        gps_min = gps_df['Time_s'].min()
        gps_max = gps_df['Time_s'].max()
        sync_df['in_gps_range'] = (sync_df['gps_time_s'] >= gps_min) & (sync_df['gps_time_s'] <= gps_max)

        print(f"Synchronized {len(sync_df)} frames to GPS timeline")
        print(f"Frames in GPS range: {sync_df['in_gps_range'].sum()} / {len(sync_df)}")

        return sync_df

    def find_temporal_overlap(self, gps_start_s: float, gps_end_s: float,
                               video_start_s: float, video_end_s: float) -> Optional[Tuple[float, float]]:
        """
        Find temporal overlap between GPS and video recordings

        Args:
            gps_start_s: GPS start time (UTC seconds)
            gps_end_s: GPS end time (UTC seconds)
            video_start_s: Video start time (UTC seconds)
            video_end_s: Video end time (UTC seconds)

        Returns:
            Tuple of (start, end) overlap times in UTC seconds, or None if no overlap
        """
        overlap_start = max(gps_start_s, video_start_s)
        overlap_end = min(gps_end_s, video_end_s)

        if overlap_start < overlap_end:
            return (overlap_start, overlap_end)
        else:
            return None

    def calculate_sync_quality(self, gps_df: pd.DataFrame, frame_timestamps_ns: np.ndarray,
                                person_name: str = 'leon') -> Dict:
        """
        Calculate synchronization quality metrics

        Args:
            gps_df: GPS DataFrame
            frame_timestamps_ns: Frame timestamps
            person_name: Person name

        Returns:
            Dictionary with sync quality metrics
        """
        # GPS time range
        if person_name == 'leon':
            gps_start_utc = self.gps_leon_start_utc
        else:
            raise ValueError(f"No GPS start time for {person_name}")

        gps_start_abs = gps_start_utc + gps_df['Time_s'].min()
        gps_end_abs = gps_start_utc + gps_df['Time_s'].max()

        # Video time range
        video_start = frame_timestamps_ns[0] / 1e9
        video_end = frame_timestamps_ns[-1] / 1e9

        # Find overlap
        overlap = self.find_temporal_overlap(gps_start_abs, gps_end_abs,
                                              video_start, video_end)

        if overlap:
            overlap_duration = overlap[1] - overlap[0]
            gps_duration = gps_end_abs - gps_start_abs
            video_duration = video_end - video_start

            metrics = {
                'has_overlap': True,
                'overlap_duration_s': overlap_duration,
                'gps_duration_s': gps_duration,
                'video_duration_s': video_duration,
                'overlap_percentage_gps': (overlap_duration / gps_duration) * 100,
                'overlap_percentage_video': (overlap_duration / video_duration) * 100,
                'time_offset_s': video_start - gps_start_abs,
                'gps_start_utc': gps_start_abs,
                'gps_end_utc': gps_end_abs,
                'video_start_utc': video_start,
                'video_end_utc': video_end
            }
        else:
            metrics = {
                'has_overlap': False,
                'overlap_duration_s': 0,
                'time_offset_s': video_start - gps_start_abs,
                'gps_start_utc': gps_start_abs,
                'gps_end_utc': gps_end_abs,
                'video_start_utc': video_start,
                'video_end_utc': video_end
            }

        return metrics

    def estimate_optical_sync_point(self, ulg_altitude: np.ndarray, ulg_timestamps: np.ndarray,
                                     gps_velocity: np.ndarray, gps_timestamps: np.ndarray) -> Optional[float]:
        """
        Estimate synchronization point using optical features (e.g., takeoff)

        Args:
            ulg_altitude: Drone altitude from ULG
            ulg_timestamps: ULG timestamps
            gps_velocity: Person velocity from GPS
            gps_timestamps: GPS timestamps

        Returns:
            Estimated time offset or None
        """
        # Find drone takeoff (sudden altitude change)
        if len(ulg_altitude) > 10:
            alt_diff = np.diff(ulg_altitude)
            takeoff_idx = np.argmax(np.abs(alt_diff[:100]))  # Look in first 100 samples
            takeoff_time = ulg_timestamps[takeoff_idx]

            # Find first person movement (velocity > threshold)
            movement_threshold = 0.5  # m/s
            moving_mask = gps_velocity > movement_threshold
            if np.any(moving_mask):
                first_movement_idx = np.argmax(moving_mask)
                first_movement_time = gps_timestamps[first_movement_idx]

                # Calculate offset
                offset = takeoff_time - first_movement_time
                return offset

        return None


def main():
    """Test time synchronization"""
    syncer = TimeSynchronizer()

    print("Time Synchronization Test")
    print("=" * 60)

    # Display known timestamps
    print(f"GPS Leon start: {syncer.gps_leon_start_utc} ({pd.Timestamp(syncer.gps_leon_start_utc, unit='s')})")
    print(f"Video Blue start: {syncer.video_blue_start_utc} ({pd.Timestamp(syncer.video_blue_start_utc, unit='s')})")

    # Calculate offsets
    offset = syncer.video_blue_start_utc - syncer.gps_leon_start_utc
    print(f"\nTime offset (Video - GPS): {offset:.3f} seconds")
    print(f"GPS started {abs(offset):.3f} seconds {'after' if offset < 0 else 'before'} video")

    # Test conversions
    test_gps_time = 10.0  # 10 seconds into GPS recording
    video_time = syncer.gps_time_to_video_time(test_gps_time, 'leon')
    print(f"\nGPS time {test_gps_time}s -> Video time {video_time:.3f}s")

    # Test overlap calculation
    gps_duration = 329.0  # From Leon's data
    video_duration = 148.5  # Approximate from frame count

    overlap = syncer.find_temporal_overlap(
        syncer.gps_leon_start_utc,
        syncer.gps_leon_start_utc + gps_duration,
        syncer.video_blue_start_utc,
        syncer.video_blue_start_utc + video_duration
    )

    if overlap:
        overlap_duration = overlap[1] - overlap[0]
        print(f"\nTemporal overlap: {overlap_duration:.1f} seconds")
        print(f"Overlap range: {pd.Timestamp(overlap[0], unit='s')} to {pd.Timestamp(overlap[1], unit='s')}")
    else:
        print("\nNo temporal overlap found!")


if __name__ == "__main__":
    main()