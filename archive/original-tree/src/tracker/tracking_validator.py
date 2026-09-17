#!/usr/bin/env python3
"""
Tracking Validation Module
Compares tracking results with GPS ground truth and calculates validation metrics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

from gps_processor import GPSProcessor
from time_synchronizer import TimeSynchronizer


class TrackingValidator:
    """
    Validates tracking results against GPS ground truth
    """

    def __init__(self):
        self.gps_processor = GPSProcessor()
        self.time_syncer = TimeSynchronizer()
        self.tracking_results = None
        self.gps_ground_truth = None
        self.validation_metrics = {}

    def load_tracking_results(self, npz_path: str) -> Dict:
        """
        Load tracking results from NPZ file

        Args:
            npz_path: Path to tracking results NPZ file

        Returns:
            Dictionary with tracking data
        """
        data = np.load(npz_path, allow_pickle=True)

        # Extract tracks
        if 'blue' in data:
            tracks = data['blue'].item()  # .item() to get dictionary from 0-d array
        elif 'track_ids' in data:
            # Alternative format
            tracks = {}
            track_ids = data['track_ids']
            positions = data['positions']
            lengths = data['trajectory_lengths']

            idx = 0
            for i, track_id in enumerate(track_ids):
                length = lengths[i]
                tracks[track_id] = positions[idx:idx+length]
                idx += length
        else:
            # Try to extract any available tracks
            tracks = {}
            for key in data.keys():
                if isinstance(data[key], dict) or hasattr(data[key], 'item'):
                    tracks.update(data[key].item() if hasattr(data[key], 'item') else data[key])

        self.tracking_results = tracks
        print(f"Loaded {len(tracks)} tracks from {npz_path}")

        return tracks

    def load_gps_ground_truth(self, person_name: str = 'leon') -> pd.DataFrame:
        """
        Load and prepare GPS ground truth data

        Args:
            person_name: Person name ('leon' or 'mats')

        Returns:
            DataFrame with GPS ground truth
        """
        # Load GPS data
        gps_df = self.gps_processor.load_gps_track(person_name)

        if gps_df is None:
            print(f"Failed to load GPS data for {person_name}")
            return None

        # Convert to local coordinates (using first GPS point as reference)
        gps_df = self.gps_processor.convert_gps_to_local(gps_df)

        # Get GPS start time
        gps_start_utc = self.gps_processor.get_gps_start_time_utc(person_name)

        if gps_start_utc:
            # Add UTC timestamps
            gps_df['timestamp_utc'] = gps_start_utc + gps_df['Time_s']

        self.gps_ground_truth = gps_df
        return gps_df

    def calculate_distance_error(self, track_pos: np.ndarray, gps_pos: np.ndarray) -> float:
        """
        Calculate Euclidean distance between track and GPS positions

        Args:
            track_pos: Track position [x, y] or [x, y, z]
            gps_pos: GPS position [x, y] or [x, y, z]

        Returns:
            Distance in meters
        """
        # Use only x, y for 2D distance
        track_xy = track_pos[:2] if len(track_pos) >= 2 else track_pos
        gps_xy = gps_pos[:2] if len(gps_pos) >= 2 else gps_pos

        return np.linalg.norm(track_xy - gps_xy)

    def associate_track_to_person(self, tracks: Dict, gps_df: pd.DataFrame,
                                   frame_timestamps_ns: np.ndarray) -> Tuple[int, float]:
        """
        Find which track best matches the GPS ground truth

        Args:
            tracks: Dictionary of tracks {track_id: positions}
            gps_df: GPS ground truth DataFrame
            frame_timestamps_ns: Frame timestamps in nanoseconds

        Returns:
            Tuple of (best_track_id, average_distance)
        """
        if len(tracks) == 0:
            return None, float('inf')

        # Get GPS start time
        gps_start_utc = self.gps_processor.get_gps_start_time_utc('leon')

        # Interpolate GPS to frame timestamps
        gps_interp = self.gps_processor.interpolate_gps_to_timestamps(
            gps_df, frame_timestamps_ns, gps_start_utc
        )

        best_track_id = None
        best_avg_distance = float('inf')

        # For each track, calculate average distance to GPS
        for track_id, positions in tracks.items():
            if len(positions) == 0:
                continue

            total_distance = 0
            valid_comparisons = 0

            # Compare track positions with interpolated GPS
            for i, pos in enumerate(positions):
                if i < len(gps_interp):
                    gps_pos = gps_interp.iloc[i]

                    # Check if GPS data is valid
                    if not np.isnan(gps_pos['x_local']) and gps_pos['in_gps_range']:
                        track_pos = np.array(pos[:2])  # Use x, y only
                        gps_xy = np.array([gps_pos['x_local'], gps_pos['y_local']])

                        distance = self.calculate_distance_error(track_pos, gps_xy)
                        total_distance += distance
                        valid_comparisons += 1

            if valid_comparisons > 0:
                avg_distance = total_distance / valid_comparisons
                if avg_distance < best_avg_distance:
                    best_avg_distance = avg_distance
                    best_track_id = track_id

        return best_track_id, best_avg_distance

    def calculate_metrics(self, track_positions: List, gps_interp: pd.DataFrame,
                          distance_threshold: float = 5.0) -> Dict:
        """
        Calculate validation metrics for a track

        Args:
            track_positions: List of track positions
            gps_interp: Interpolated GPS positions DataFrame
            distance_threshold: Distance threshold for considering a match (meters)

        Returns:
            Dictionary with metrics
        """
        distances = []
        matched_frames = 0
        total_valid_gps = 0

        for i in range(min(len(track_positions), len(gps_interp))):
            gps_row = gps_interp.iloc[i]

            if not np.isnan(gps_row['x_local']) and gps_row['in_gps_range']:
                total_valid_gps += 1

                if i < len(track_positions):
                    track_pos = np.array(track_positions[i][:2])
                    gps_pos = np.array([gps_row['x_local'], gps_row['y_local']])

                    distance = self.calculate_distance_error(track_pos, gps_pos)
                    distances.append(distance)

                    if distance < distance_threshold:
                        matched_frames += 1

        if len(distances) == 0:
            return {
                'rmse': np.nan,
                'mae': np.nan,
                'std': np.nan,
                'min_error': np.nan,
                'max_error': np.nan,
                'matched_percentage': 0,
                'valid_comparisons': 0
            }

        distances = np.array(distances)

        metrics = {
            'rmse': np.sqrt(np.mean(distances**2)),
            'mae': np.mean(distances),
            'std': np.std(distances),
            'min_error': np.min(distances),
            'max_error': np.max(distances),
            'median_error': np.median(distances),
            'matched_percentage': (matched_frames / total_valid_gps * 100) if total_valid_gps > 0 else 0,
            'valid_comparisons': len(distances),
            'total_valid_gps': total_valid_gps,
            'distance_threshold': distance_threshold
        }

        return metrics

    def validate_tracking(self, tracking_npz_path: str, frame_timestamps_ns: np.ndarray,
                          person_name: str = 'leon') -> Dict:
        """
        Complete validation pipeline

        Args:
            tracking_npz_path: Path to tracking results
            frame_timestamps_ns: Frame timestamps in nanoseconds
            person_name: Person name for GPS ground truth

        Returns:
            Dictionary with validation results
        """
        # Load tracking results
        tracks = self.load_tracking_results(tracking_npz_path)

        # Load GPS ground truth
        gps_df = self.load_gps_ground_truth(person_name)

        if gps_df is None:
            return {'error': 'Failed to load GPS ground truth'}

        # Associate track to person
        best_track_id, avg_distance = self.associate_track_to_person(
            tracks, gps_df, frame_timestamps_ns
        )

        if best_track_id is None:
            return {'error': 'No tracks found to validate'}

        print(f"Best matching track: ID {best_track_id} (avg distance: {avg_distance:.2f}m)")

        # Get GPS start time
        gps_start_utc = self.gps_processor.get_gps_start_time_utc(person_name)

        # Interpolate GPS to frame timestamps
        gps_interp = self.gps_processor.interpolate_gps_to_timestamps(
            gps_df, frame_timestamps_ns, gps_start_utc
        )

        # Calculate metrics for best track
        track_positions = tracks[best_track_id]
        metrics = self.calculate_metrics(track_positions, gps_interp)

        # Calculate sync quality
        sync_quality = self.time_syncer.calculate_sync_quality(gps_df, frame_timestamps_ns, person_name)

        # Store results
        self.validation_metrics = {
            'best_track_id': best_track_id,
            'person_name': person_name,
            'tracking_metrics': metrics,
            'sync_quality': sync_quality,
            'num_tracks': len(tracks),
            'track_length': len(track_positions),
            'gps_points': len(gps_df),
            'avg_association_distance': avg_distance
        }

        return self.validation_metrics

    def generate_report(self, output_path: str = "validation_report.txt"):
        """
        Generate validation report

        Args:
            output_path: Path for output report
        """
        if not self.validation_metrics:
            print("No validation metrics to report")
            return

        report = []
        report.append("=" * 60)
        report.append("TRACKING VALIDATION REPORT")
        report.append("=" * 60)

        # Summary
        report.append("\nSUMMARY")
        report.append("-" * 30)
        report.append(f"Person: {self.validation_metrics['person_name']}")
        report.append(f"Best matching track ID: {self.validation_metrics['best_track_id']}")
        report.append(f"Total tracks analyzed: {self.validation_metrics['num_tracks']}")
        report.append(f"Track length: {self.validation_metrics['track_length']} positions")
        report.append(f"GPS points: {self.validation_metrics['gps_points']}")

        # Tracking metrics
        metrics = self.validation_metrics['tracking_metrics']
        report.append("\nTRACKING METRICS")
        report.append("-" * 30)
        report.append(f"RMSE: {metrics['rmse']:.2f} meters")
        report.append(f"MAE: {metrics['mae']:.2f} meters")
        report.append(f"Std Dev: {metrics['std']:.2f} meters")
        report.append(f"Min Error: {metrics['min_error']:.2f} meters")
        report.append(f"Max Error: {metrics['max_error']:.2f} meters")
        report.append(f"Median Error: {metrics['median_error']:.2f} meters")
        report.append(f"Matched frames (< {metrics['distance_threshold']}m): {metrics['matched_percentage']:.1f}%")
        report.append(f"Valid comparisons: {metrics['valid_comparisons']}")

        # Sync quality
        sync = self.validation_metrics['sync_quality']
        report.append("\nTEMPORAL SYNCHRONIZATION")
        report.append("-" * 30)
        report.append(f"Has overlap: {sync['has_overlap']}")
        if sync['has_overlap']:
            report.append(f"Overlap duration: {sync['overlap_duration_s']:.1f} seconds")
            report.append(f"Overlap % of GPS: {sync['overlap_percentage_gps']:.1f}%")
            report.append(f"Overlap % of video: {sync['overlap_percentage_video']:.1f}%")
        report.append(f"Time offset: {sync['time_offset_s']:.3f} seconds")

        # Write report
        report_text = "\n".join(report)
        print(report_text)

        with open(output_path, 'w') as f:
            f.write(report_text)
        print(f"\nReport saved to: {output_path}")

        return report_text


def main():
    """Test validation pipeline"""
    print("Tracking Validation Test")
    print("=" * 60)

    # Test GPS processor
    validator = TrackingValidator()

    # Load GPS ground truth
    gps_df = validator.load_gps_ground_truth('leon')

    if gps_df is not None:
        print(f"\nGPS data loaded: {len(gps_df)} points")
        print(f"GPS time range: {gps_df['Time_s'].min():.1f}s to {gps_df['Time_s'].max():.1f}s")

        # Show sample metrics calculation
        test_track = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0]])
        test_gps = pd.DataFrame({
            'x_local': [0.5, 1.2, 2.1],
            'y_local': [0.3, 0.8, 1.9],
            'in_gps_range': [True, True, True]
        })

        metrics = validator.calculate_metrics(test_track, test_gps)
        print("\nSample metrics calculation:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()