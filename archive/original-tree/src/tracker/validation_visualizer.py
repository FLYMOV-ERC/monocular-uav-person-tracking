#!/usr/bin/env python3
"""
Visualization Module for Tracking Validation
Creates plots comparing GPS ground truth with tracking results
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2

from gps_processor import GPSProcessor
from time_synchronizer import TimeSynchronizer
from tracking_validator import TrackingValidator


class ValidationVisualizer:
    """
    Creates visualizations for tracking validation
    """

    def __init__(self):
        self.gps_processor = GPSProcessor()
        self.time_syncer = TimeSynchronizer()
        self.validator = TrackingValidator()

    def plot_trajectories_2d(self, track_positions: List, gps_df: pd.DataFrame,
                              title: str = "Tracking vs GPS Ground Truth",
                              save_path: Optional[str] = None):
        """
        Plot 2D trajectories comparison

        Args:
            track_positions: List of track positions
            gps_df: GPS DataFrame with local coordinates
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        # Plot GPS ground truth
        valid_gps = gps_df[~gps_df['x_local'].isna()]
        if len(valid_gps) > 0:
            ax.plot(valid_gps['x_local'], valid_gps['y_local'],
                    'g-', linewidth=2, label='GPS Ground Truth', alpha=0.7)
            ax.scatter(valid_gps['x_local'].iloc[0], valid_gps['y_local'].iloc[0],
                       c='green', s=100, marker='o', label='GPS Start')
            ax.scatter(valid_gps['x_local'].iloc[-1], valid_gps['y_local'].iloc[-1],
                       c='darkgreen', s=100, marker='s', label='GPS End')

        # Plot tracking results
        if len(track_positions) > 0:
            track_array = np.array(track_positions)
            ax.plot(track_array[:, 0], track_array[:, 1],
                    'b-', linewidth=2, label='Tracking Result', alpha=0.7)
            ax.scatter(track_array[0, 0], track_array[0, 1],
                       c='blue', s=100, marker='o', label='Track Start')
            ax.scatter(track_array[-1, 0], track_array[-1, 1],
                       c='darkblue', s=100, marker='s', label='Track End')

        ax.set_xlabel('East (meters)', fontsize=12)
        ax.set_ylabel('North (meters)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')

        # Add scale reference
        ax.text(0.02, 0.98, '10m scale:', transform=ax.transAxes,
                verticalalignment='top', fontsize=10)
        ax.plot([0.02, 0.12], [0.95, 0.95], 'k-', linewidth=2,
                transform=ax.transAxes)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved trajectory plot to: {save_path}")

        plt.show()

    def plot_error_over_time(self, track_positions: List, gps_interp: pd.DataFrame,
                              frame_timestamps_ns: np.ndarray,
                              save_path: Optional[str] = None):
        """
        Plot position error over time

        Args:
            track_positions: Track positions
            gps_interp: Interpolated GPS positions
            frame_timestamps_ns: Frame timestamps
            save_path: Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        distances = []
        times = []
        x_errors = []
        y_errors = []

        for i in range(min(len(track_positions), len(gps_interp))):
            gps_row = gps_interp.iloc[i]

            if not np.isnan(gps_row['x_local']) and gps_row['in_gps_range']:
                track_pos = np.array(track_positions[i][:2])
                gps_pos = np.array([gps_row['x_local'], gps_row['y_local']])

                distance = np.linalg.norm(track_pos - gps_pos)
                distances.append(distance)

                x_error = track_pos[0] - gps_pos[0]
                y_error = track_pos[1] - gps_pos[1]
                x_errors.append(x_error)
                y_errors.append(y_error)

                # Convert timestamp to seconds from start
                time_s = (frame_timestamps_ns[i] - frame_timestamps_ns[0]) / 1e9
                times.append(time_s)

        if len(distances) > 0:
            # Plot absolute error
            ax1.plot(times, distances, 'r-', linewidth=1.5, label='Position Error')
            ax1.axhline(y=np.mean(distances), color='r', linestyle='--',
                        alpha=0.5, label=f'Mean: {np.mean(distances):.2f}m')
            ax1.fill_between(times, 0, distances, alpha=0.3, color='red')
            ax1.set_ylabel('Position Error (meters)', fontsize=12)
            ax1.set_title('Tracking Error Over Time', fontsize=14, fontweight='bold')
            ax1.legend(loc='best')
            ax1.grid(True, alpha=0.3)

            # Plot component errors
            ax2.plot(times, x_errors, 'b-', linewidth=1.5, label='X Error (East)')
            ax2.plot(times, y_errors, 'g-', linewidth=1.5, label='Y Error (North)')
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax2.set_xlabel('Time (seconds)', fontsize=12)
            ax2.set_ylabel('Component Error (meters)', fontsize=12)
            ax2.set_title('X/Y Component Errors', fontsize=12)
            ax2.legend(loc='best')
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved error plot to: {save_path}")

        plt.show()

    def plot_accuracy_heatmap(self, track_positions: List, gps_df: pd.DataFrame,
                               grid_size: float = 1.0, save_path: Optional[str] = None):
        """
        Create heatmap of tracking accuracy

        Args:
            track_positions: Track positions
            gps_df: GPS DataFrame
            grid_size: Grid cell size in meters
            save_path: Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Get bounds
        valid_gps = gps_df[~gps_df['x_local'].isna()]
        if len(valid_gps) == 0 or len(track_positions) == 0:
            print("Insufficient data for heatmap")
            return

        track_array = np.array(track_positions)

        x_min = min(valid_gps['x_local'].min(), track_array[:, 0].min()) - 5
        x_max = max(valid_gps['x_local'].max(), track_array[:, 0].max()) + 5
        y_min = min(valid_gps['y_local'].min(), track_array[:, 1].min()) - 5
        y_max = max(valid_gps['y_local'].max(), track_array[:, 1].max()) + 5

        # Create grid
        x_bins = np.arange(x_min, x_max, grid_size)
        y_bins = np.arange(y_min, y_max, grid_size)

        # GPS density heatmap
        H_gps, xedges, yedges = np.histogram2d(
            valid_gps['x_local'], valid_gps['y_local'], bins=[x_bins, y_bins]
        )
        im1 = ax1.imshow(H_gps.T, origin='lower', cmap='Greens',
                         extent=[x_min, x_max, y_min, y_max], aspect='equal')
        ax1.set_title('GPS Ground Truth Density', fontsize=12)
        ax1.set_xlabel('East (meters)')
        ax1.set_ylabel('North (meters)')
        plt.colorbar(im1, ax=ax1, label='Sample Count')

        # Tracking density heatmap
        H_track, xedges, yedges = np.histogram2d(
            track_array[:, 0], track_array[:, 1], bins=[x_bins, y_bins]
        )
        im2 = ax2.imshow(H_track.T, origin='lower', cmap='Blues',
                         extent=[x_min, x_max, y_min, y_max], aspect='equal')
        ax2.set_title('Tracking Result Density', fontsize=12)
        ax2.set_xlabel('East (meters)')
        ax2.set_ylabel('North (meters)')
        plt.colorbar(im2, ax=ax2, label='Sample Count')

        plt.suptitle('Position Density Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved heatmap to: {save_path}")

        plt.show()

    def create_validation_video(self, video_path: str, track_positions: List,
                                 gps_interp: pd.DataFrame, output_path: str = "validation_video.mp4"):
        """
        Create video with GPS ground truth overlay

        Args:
            video_path: Path to original video
            track_positions: Track positions
            gps_interp: Interpolated GPS positions
            output_path: Output video path
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open video: {video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Add GPS ground truth indicator
            if frame_idx < len(gps_interp):
                gps_row = gps_interp.iloc[frame_idx]

                if not np.isnan(gps_row['x_local']) and gps_row['in_gps_range']:
                    # Draw GPS indicator (green circle)
                    cv2.putText(frame, "GPS Available", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # Show GPS accuracy
                    if not np.isnan(gps_row['h_accuracy']):
                        acc_text = f"GPS Accuracy: {gps_row['h_accuracy']:.1f}m"
                        cv2.putText(frame, acc_text, (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Add tracking indicator
            if frame_idx < len(track_positions):
                cv2.putText(frame, "Tracking Active", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

                # Calculate and show error if both available
                if frame_idx < len(gps_interp):
                    gps_row = gps_interp.iloc[frame_idx]
                    if not np.isnan(gps_row['x_local']) and gps_row['in_gps_range']:
                        track_pos = np.array(track_positions[frame_idx][:2])
                        gps_pos = np.array([gps_row['x_local'], gps_row['y_local']])
                        error = np.linalg.norm(track_pos - gps_pos)

                        error_text = f"Error: {error:.2f}m"
                        color = (0, 255, 0) if error < 5 else (0, 165, 255) if error < 10 else (0, 0, 255)
                        cv2.putText(frame, error_text, (10, 120),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Add frame counter
            cv2.putText(frame, f"Frame: {frame_idx}", (width - 150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            out.write(frame)
            frame_idx += 1

            if frame_idx % 100 == 0:
                print(f"Processed frame {frame_idx}")

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        print(f"Validation video saved to: {output_path}")

    def plot_metrics_summary(self, metrics: Dict, save_path: Optional[str] = None):
        """
        Plot summary of validation metrics

        Args:
            metrics: Dictionary of metrics from validator
            save_path: Path to save figure
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

        tracking_metrics = metrics['tracking_metrics']

        # Error distribution
        errors = [tracking_metrics['min_error'],
                  tracking_metrics['median_error'],
                  tracking_metrics['mae'],
                  tracking_metrics['max_error']]
        labels = ['Min', 'Median', 'Mean', 'Max']
        colors = ['green', 'blue', 'orange', 'red']

        ax1.bar(labels, errors, color=colors, alpha=0.7)
        ax1.set_ylabel('Error (meters)')
        ax1.set_title('Error Distribution')
        ax1.grid(True, alpha=0.3, axis='y')

        # Pie chart for matched vs unmatched
        matched_pct = tracking_metrics['matched_percentage']
        unmatched_pct = 100 - matched_pct
        ax2.pie([matched_pct, unmatched_pct],
                labels=[f'Matched\n(<{tracking_metrics["distance_threshold"]}m)',
                        'Unmatched'],
                colors=['green', 'red'],
                autopct='%1.1f%%',
                startangle=90)
        ax2.set_title('Frame Matching Rate')

        # Sync quality
        sync = metrics['sync_quality']
        if sync['has_overlap']:
            overlap_data = [sync['overlap_percentage_gps'],
                            sync['overlap_percentage_video']]
            ax3.bar(['GPS', 'Video'], overlap_data, color=['green', 'blue'], alpha=0.7)
            ax3.set_ylabel('Overlap Percentage (%)')
            ax3.set_title('Temporal Overlap')
            ax3.set_ylim([0, 100])
            ax3.grid(True, alpha=0.3, axis='y')
        else:
            ax3.text(0.5, 0.5, 'No temporal overlap',
                     horizontalalignment='center', verticalalignment='center',
                     transform=ax3.transAxes, fontsize=14, color='red')
            ax3.set_title('Temporal Overlap')

        # Summary text
        summary_text = f"""
        Track ID: {metrics['best_track_id']}
        Person: {metrics['person_name']}
        RMSE: {tracking_metrics['rmse']:.2f}m
        MAE: {tracking_metrics['mae']:.2f}m
        Valid comparisons: {tracking_metrics['valid_comparisons']}
        Track length: {metrics['track_length']}
        GPS points: {metrics['gps_points']}
        """
        ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes,
                 fontsize=11, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax4.axis('off')
        ax4.set_title('Summary Statistics')

        plt.suptitle('Tracking Validation Metrics', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved metrics plot to: {save_path}")

        plt.show()


def main():
    """Test visualization functions"""
    print("Validation Visualizer Test")
    print("=" * 60)

    visualizer = ValidationVisualizer()

    # Create sample data for testing
    # Sample track (circular motion)
    t = np.linspace(0, 2*np.pi, 100)
    track_positions = np.column_stack([
        10 * np.cos(t),
        10 * np.sin(t),
        np.zeros_like(t)
    ])

    # Sample GPS (similar circular motion with offset and noise)
    gps_df = pd.DataFrame({
        'Time_s': np.linspace(0, 10, 100),
        'x_local': 10 * np.cos(t) + 1 + np.random.randn(100) * 0.5,
        'y_local': 10 * np.sin(t) + 0.5 + np.random.randn(100) * 0.5,
        'z_local': np.zeros(100),
        'Horizontal_Accuracy_m': np.random.uniform(2, 5, 100)
    })

    # Test trajectory plot
    print("Plotting sample trajectories...")
    visualizer.plot_trajectories_2d(
        track_positions.tolist(),
        gps_df,
        title="Sample Trajectory Comparison",
        save_path="output/sample_trajectories.png"
    )

    print("\nVisualization test complete!")


if __name__ == "__main__":
    main()