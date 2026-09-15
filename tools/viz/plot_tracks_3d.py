#!/usr/bin/env python3
"""Animate the tracks and the platform in 3D, from a detections JSON.

Regenerates the trajectory figures of Chapter 6 without any imagery: a world
view, a top view and a side view of the lifted target positions, with the
platform's trail alongside.

Input is the detections JSON written by ``scripts/track_multi_target.py``; the
schema is documented in ``docs/pipeline.md``. Records that carry
``drone_state.position_enu`` are drawn at the platform's real ENU position;
older files without it fall back to placing the platform at the origin.

Needs Matplotlib and FFmpeg on the system path (for the MP4 writer).

Example
-------
::

    python tools/viz/plot_tracks_3d.py \
        --detections out/flight_detections.json --output tracks.mp4
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.mplot3d import Axes3D
from collections import deque
from pathlib import Path
import argparse
import sys


def generate_3d_visualization(detections_file: str, output_file: str, total_frames: int = 1700, fps: float = 20.0):
    """
    Generate 3D visualization animation

    Args:
        detections_file: Path to detections JSON file
        output_file: Output video path
    """
    print(f"Loading detections from {detections_file}")
    with open(detections_file, 'r') as f:
        detections_data = json.load(f)

    # Organize by frame
    detections_by_frame = {}
    frame_data_by_id = {}  # Store complete frame data for easy access
    all_altitudes = []
    all_positions = []
    last_known_altitude = 0.2  # Start at ground level

    for frame_data in detections_data:
        frame_id = frame_data['frame_id']
        detections_by_frame[frame_id] = frame_data.get('detections', [])
        frame_data_by_id[frame_id] = frame_data  # Store complete frame data

        # Extract altitude from drone_state
        if 'drone_state' in frame_data:
            alt = frame_data['drone_state'].get('altitude_agl', last_known_altitude)
            if alt > 0:  # Only update if valid altitude
                all_altitudes.append(alt)
                last_known_altitude = alt

        # Collect all detection positions
        for det in frame_data.get('detections', []):
            if 'position_3d' in det:
                pos = det['position_3d']
                all_positions.append([pos.get('x', 0), pos.get('y', 0)])

    print(f"Found {len(detections_by_frame)} frames with detections")

    # Compute bounds for visualization
    if all_positions:
        all_positions = np.array(all_positions)
        x_min, x_max = all_positions[:, 0].min() - 10, all_positions[:, 0].max() + 10
        y_min, y_max = all_positions[:, 1].min() - 10, all_positions[:, 1].max() + 10
    else:
        x_min, x_max = -50, 50
        y_min, y_max = -50, 50

    if all_altitudes:
        z_min, z_max = 0, max(all_altitudes) + 5
    else:
        z_min, z_max = 0, 50

    # Create figure
    print("Creating 3D visualization...")
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Set labels with better formatting
    ax.set_xlabel('East (m)', fontsize=10, labelpad=10)
    ax.set_ylabel('North (m)', fontsize=10, labelpad=10)
    ax.set_zlabel('Altitude (m)', fontsize=10, labelpad=10)
    ax.set_title('3D Drone Flight Path and Person Detections', fontsize=14, fontweight='bold')

    # Center view around drone with symmetric bounds
    view_range = 30  # 30m view in each direction
    ax.set_xlim([-view_range, view_range])
    ax.set_ylim([-view_range, view_range])
    ax.set_zlim([z_min, z_max])

    # Initialize plot elements
    drone_marker = ax.scatter([], [], [], c='red', s=150, marker='^', label='Drone', edgecolors='darkred', linewidth=2)
    drone_trail, = ax.plot([], [], [], 'r-', alpha=0.3, linewidth=2)
    detection_markers = ax.scatter([], [], [], c='lime', s=80, alpha=0.8, marker='o', label='Detections', edgecolors='darkgreen', linewidth=1)

    # Add vertical line from drone to ground
    drone_vertical, = ax.plot([], [], [], 'r--', alpha=0.5, linewidth=1)

    # History for trail
    drone_history = deque(maxlen=200)  # Longer trail
    detection_history = deque(maxlen=100)  # More detection history

    # Ground plane with grid
    view_range = 30
    xx, yy = np.meshgrid(np.linspace(-view_range, view_range, 20),
                         np.linspace(-view_range, view_range, 20))
    zz = np.zeros_like(xx)
    ax.plot_surface(xx, yy, zz, alpha=0.1, color='green')

    # Add grid lines at ground level
    for i in range(-30, 31, 10):
        ax.plot([i, i], [-30, 30], [0, 0], 'k-', alpha=0.1, linewidth=0.5)
        ax.plot([-30, 30], [i, i], [0, 0], 'k-', alpha=0.1, linewidth=0.5)

    ax.legend()
    # Better viewing angle for drone perspective
    ax.view_init(elev=30, azim=-60)

    # Animation update function
    def update(frame_idx):
        # Initialize altitude tracker on first call
        if not hasattr(update, 'last_altitude'):
            update.last_altitude = last_known_altitude
        # Get current frame data
        if frame_idx in detections_by_frame:
            current_detections = detections_by_frame[frame_idx]
        else:
            current_detections = []

        # Get drone altitude from stored frame data
        drone_alt = update.last_altitude if hasattr(update, 'last_altitude') else 0.2

        if frame_idx in frame_data_by_id:
            frame_data = frame_data_by_id[frame_idx]
            if 'drone_state' in frame_data:
                alt = frame_data['drone_state'].get('altitude_agl', drone_alt)
                if alt > 0:  # Valid altitude
                    drone_alt = alt
                    update.last_altitude = alt

        # Platform position. Records written by scripts/track_multi_target.py
        # carry the real ENU position under drone_state.position_enu; older
        # files without it fall back to the origin, which is what this script
        # historically assumed.
        drone_x = 0
        drone_y = 0
        if frame_idx in frame_data_by_id:
            position = frame_data_by_id[frame_idx].get('drone_state', {}).get(
                'position_enu')
            if isinstance(position, dict):
                drone_x = position.get('x', 0)
                drone_y = position.get('y', 0)

        drone_z = drone_alt

        # Update drone position
        drone_marker._offsets3d = ([drone_x], [drone_y], [drone_z])

        # Update vertical line from drone to ground
        drone_vertical.set_data([drone_x, drone_x], [drone_y, drone_y])
        drone_vertical.set_3d_properties([0, drone_z])

        # Update drone trail
        drone_history.append((drone_x, drone_y, drone_z))
        if len(drone_history) > 1:
            trail = np.array(list(drone_history))
            drone_trail.set_data(trail[:, 0], trail[:, 1])
            drone_trail.set_3d_properties(trail[:, 2])

        # Process detections
        det_positions = []
        for det in current_detections:
            if 'position_3d' in det:
                pos = det['position_3d']
                # Position relative to drone
                x = pos.get('x', 0)  # East
                y = pos.get('y', 0)  # North
                z = 0  # Ground level
                det_positions.append([x, y, z])

        # Update detection markers
        if det_positions:
            det_array = np.array(det_positions)
            detection_markers._offsets3d = (det_array[:, 0], det_array[:, 1], det_array[:, 2])

            # Add to history
            for pos in det_positions:
                detection_history.append(pos)
        else:
            detection_markers._offsets3d = ([], [], [])

        # Update title with more info
        time_sec = frame_idx / 20.0  # Assuming 20 FPS
        ax.set_title(f'Time: {time_sec:.1f}s | Frame {frame_idx} | Altitude: {drone_alt:.1f}m | Detections: {len(det_positions)}', fontsize=12)

        return drone_marker, drone_trail, detection_markers, drone_vertical

    # Use all frames (0 to total_frames-1) to match original video duration
    # Not just frames with detections
    frame_indices = list(range(total_frames))

    print(f"Animating {len(frame_indices)} frames (full video duration)...")
    print(f"Frames with detections: {len(detections_by_frame)}")

    # Calculate interval to match original FPS
    interval = 1000.0 / fps  # milliseconds per frame

    # Create animation
    anim = FuncAnimation(fig, update, frames=frame_indices, interval=interval, blit=False)

    # Save animation
    print(f"Saving animation to {output_file}")
    writer = FFMpegWriter(fps=fps, bitrate=1800)

    try:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        anim.save(output_file, writer=writer)
        print(f"3D visualization saved to: {output_file}")
        return True
    except Exception as e:
        print(f"Error saving animation: {e}")
        return False
    finally:
        plt.close(fig)


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate 3D visualization')
    parser.add_argument('--detections', type=str, required=True,
                       help='Path to detections JSON file')
    parser.add_argument('--output', type=str, required=True,
                       help='Output video path')
    parser.add_argument('--total-frames', type=int, default=1700,
                       help='Total number of frames in original video')
    parser.add_argument('--fps', type=float, default=20.0,
                       help='Frames per second for output video')

    args = parser.parse_args()

    # Check if input file exists
    if not Path(args.detections).exists():
        print(f"Error: Detections file not found: {args.detections}")
        sys.exit(1)

    # Generate visualization
    success = generate_3d_visualization(args.detections, args.output, args.total_frames, args.fps)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()