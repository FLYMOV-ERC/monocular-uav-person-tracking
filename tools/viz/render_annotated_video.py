#!/usr/bin/env python3
"""Render an annotated video and a top-down map from a detections JSON.

Reproduces the qualitative figures of Chapter 6 from your own footage: boxes
coloured by track ID, the 3D position of each detection printed on the frame,
and a separate animated map of the platform and the tracks.

Input is the detections JSON written by ``scripts/track_multi_target.py``; the
schema is documented in ``docs/pipeline.md``. **This repository ships no footage
to run it on** -- the flight recordings are TU Berlin data and are not
redistributed (see ``data/README.md``).

Both outputs default to a filename in the current directory
(``output_annotated_video.mp4`` and ``output_map_visualization.mp4``); pass
``--output-annotated`` and ``--output-map`` to place them somewhere else.

Depends only on OpenCV, NumPy and Matplotlib. Writing the map animation needs
FFmpeg on the system path.
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import matplotlib.patches as mpatches
from collections import deque
import argparse

class DetectionVideoGenerator:
    """Generate annotated video with 3D position information"""

    def __init__(self, video_path: str, detections_json: str, output_path: str, debug_mode: bool = False):
        """
        Initialize video generator

        Args:
            video_path: Path to original video
            detections_json: Path to JSON file with 3D detection results
            output_path: Output video path
            debug_mode: Enable debug visualization mode
        """
        self.video_path = video_path
        self.output_path = output_path
        self.debug_mode = debug_mode

        # Color palette for different track IDs
        self.track_colors = {}
        self.color_palette = [
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 255, 0),  # Light Green
            (255, 128, 0),  # Light Blue
            (128, 0, 255),  # Purple
            (255, 0, 128),  # Pink
        ]

        # Load detections
        with open(detections_json, 'r') as f:
            self.detections = json.load(f)

        # Group detections by frame
        self.detections_by_frame = {}
        self.drone_state_by_frame = {}  # Store drone state separately
        self.debug_data_by_frame = {}  # Store debug data if available

        # Check if detections is a list of frames or list of individual detections
        if self.detections and isinstance(self.detections[0], dict):
            if 'frame_id' in self.detections[0]:
                # Format: list of frames with detections
                for frame_data in self.detections:
                    frame_id = frame_data.get('frame_id', 0)
                    detections_list = frame_data.get('detections', [])
                    drone_state = frame_data.get('drone_state', {})
                    debug_data = frame_data.get('debug', {})

                    if detections_list:
                        self.detections_by_frame[frame_id] = detections_list

                    # Always store drone state (even if no detections)
                    if drone_state:
                        self.drone_state_by_frame[frame_id] = drone_state

                    # Store debug data if available
                    if debug_data:
                        self.debug_data_by_frame[frame_id] = debug_data
            else:
                # Format: flat list of detections
                for det in self.detections:
                    frame_idx = det.get('frame_idx', det.get('frame_id', 0))
                    if frame_idx not in self.detections_by_frame:
                        self.detections_by_frame[frame_idx] = []
                    self.detections_by_frame[frame_idx].append(det)

        print(f"Loaded {len(self.detections)} detections across {len(self.detections_by_frame)} frames")
        if self.detections_by_frame:
            frame_ids = list(self.detections_by_frame.keys())
            print(f"Frame ID range: {min(frame_ids)} to {max(frame_ids)}")

    def generate_annotated_video(self):
        """Generate video with 3D position annotations on each detection"""

        # Open video
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video: {width}x{height} @ {fps} fps, {total_frames} frames")

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))

        frame_idx = 0
        processed_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Draw drone telemetry overlay (top-left corner)
            if frame_idx in self.drone_state_by_frame:
                frame = self.draw_drone_telemetry(frame, self.drone_state_by_frame[frame_idx], frame_idx)

            # Draw debug visualizations if in debug mode
            if self.debug_mode and frame_idx in self.debug_data_by_frame:
                frame = self.draw_debug_overlay(frame, frame_idx)

            # Get detections for this frame
            if frame_idx in self.detections_by_frame:
                for det in self.detections_by_frame[frame_idx]:
                    frame = self.annotate_detection(frame, det)
                processed_frames += 1
                # Debug: print when we find detections
                if frame_idx % 10 == 0:
                    print(f"  Frame {frame_idx}: {len(self.detections_by_frame[frame_idx])} detections")

            # Add frame counter (top-right corner to avoid telemetry)
            cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}",
                       (width - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Write frame
            out.write(frame)

            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames...")

        # Release everything
        cap.release()
        out.release()
        cv2.destroyAllWindows()

        print(f"Generated annotated video: {self.output_path}")
        print(f"Annotated {processed_frames} frames with detections")

    def draw_drone_telemetry(self, frame: np.ndarray, drone_state: dict, frame_idx: int) -> np.ndarray:
        """
        Draw drone telemetry overlay in the top-left corner

        Args:
            frame: Video frame
            drone_state: Dictionary with drone state (altitude, roll, pitch, yaw)
            frame_idx: Current frame index

        Returns:
            Frame with telemetry overlay
        """
        if not drone_state:
            return frame

        # Get telemetry values
        altitude = drone_state.get('altitude_agl', 0.0)
        roll = drone_state.get('roll', 0.0)
        pitch = drone_state.get('pitch', 0.0)
        yaw = drone_state.get('yaw', 0.0)

        # Convert radians to degrees for display
        roll_deg = np.rad2deg(roll)
        pitch_deg = np.rad2deg(pitch)
        yaw_deg = np.rad2deg(yaw)

        # Prepare text lines
        telemetry_lines = [
            "=== DRONE TELEMETRY ===",
            f"Altitude: {altitude:.1f} m AGL",
            f"Roll:     {roll_deg:+6.1f}\u00b0",
            f"Pitch:    {pitch_deg:+6.1f}\u00b0",
            f"Yaw:      {yaw_deg:+6.1f}\u00b0",
        ]

        # Text properties
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        line_height = 25
        padding = 10
        text_color = (255, 255, 255)  # White
        bg_color = (0, 0, 0)  # Black

        # Calculate background size
        max_width = 0
        for line in telemetry_lines:
            (text_width, text_height), _ = cv2.getTextSize(line, font, font_scale, thickness)
            max_width = max(max_width, text_width)

        bg_width = max_width + 2 * padding
        bg_height = len(telemetry_lines) * line_height + padding

        # Draw semi-transparent background rectangle
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 50), (10 + bg_width, 50 + bg_height), bg_color, -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Draw telemetry text
        y_pos = 50 + padding + 15
        for line in telemetry_lines:
            cv2.putText(frame, line, (10 + padding, y_pos), font, font_scale, text_color, thickness, cv2.LINE_AA)
            y_pos += line_height

        return frame

    def draw_debug_overlay(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """
        Draw comprehensive debug overlay showing all detection stages

        Args:
            frame: Video frame
            frame_idx: Current frame index

        Returns:
            Frame with debug overlay
        """
        debug_data = self.debug_data_by_frame[frame_idx]

        # Get debug components
        raw_detections = debug_data.get('raw_detections', [])
        nms_detections = debug_data.get('nms_detections', [])
        track_associations = debug_data.get('track_associations', [])
        stats = debug_data.get('stats', {})

        # Create association map (track_id -> detection index)
        association_map = {assoc['track_id']: assoc for assoc in track_associations}

        # 1. Draw RAW YOLO detections (before NMS) in translucent yellow
        for det in raw_detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # Draw translucent yellow rectangle
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)  # Yellow
            frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

            # Small label
            cv2.putText(frame, f"RAW:{det['confidence']:.2f}",
                       (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        # 2. Draw NMS detections in green (semi-solid)
        for det in nms_detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # Draw green rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green

            # Label
            cv2.putText(frame, f"NMS:{det['confidence']:.2f}",
                       (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # 3. Draw POST-3D positions (cyan circles - successful 3D conversions)
        post_3d_positions = debug_data.get('post_3d_positions', [])
        tracking_point = debug_data.get('tracking_point', 'center')  # Get tracking mode

        for pos_3d in post_3d_positions:
            bbox = pos_3d['bbox']
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # Calculate tracking point based on mode
            center_x = int((x1 + x2) / 2)  # Always horizontal center

            if tracking_point == 'bottom':
                # Track point is at bottom center (feet)
                track_y = int(y2)  # Bottom edge
            else:  # 'center' (default)
                # Track point is at bbox center
                track_y = int((y1 + y2) / 2)  # Vertical center

            # Draw cyan circle at tracking point (indicates successful 3D conversion)
            cv2.circle(frame, (center_x, track_y), 8, (255, 255, 0), 2)  # Cyan circle
            cv2.circle(frame, (center_x, track_y), 3, (255, 255, 0), -1)  # Filled center

            # Draw 3D position info
            x_3d = pos_3d['x']
            y_3d = pos_3d['y']
            dist = pos_3d['distance']

            # Label with 3D coordinates (positioned relative to tracking point)
            label = f"3D:({x_3d:.1f},{y_3d:.1f})"
            cv2.putText(frame, label,
                       (center_x + 10, track_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

            # Draw additional visual indicator for bottom mode (horizontal line at feet)
            if tracking_point == 'bottom':
                line_length = 15
                cv2.line(frame,
                        (center_x - line_length, track_y),
                        (center_x + line_length, track_y),
                        (255, 255, 0), 2)  # Horizontal line at feet level

        # 4. Draw track associations (lines connecting tracks to detections)
        if frame_idx in self.detections_by_frame:
            for det in self.detections_by_frame[frame_idx]:
                track_id = det.get('track_id', -1)
                is_prediction = det.get('is_prediction', False)

                if track_id >= 0 and track_id in association_map:
                    # Draw association line
                    bbox = det['bbox']
                    center_x = int((bbox[0] + bbox[2]) / 2)
                    center_y = int((bbox[1] + bbox[3]) / 2)

                    # Draw center point (magenta for tracks)
                    cv2.circle(frame, (center_x, center_y), 5, (255, 0, 255), -1)  # Magenta

                    # Draw association info
                    assoc = association_map[track_id]
                    dist = assoc.get('distance', 0)
                    cv2.putText(frame, f"Match: {dist:.2f}m",
                               (center_x + 10, center_y), cv2.FONT_HERSHEY_SIMPLEX,
                               0.4, (255, 0, 255), 1)

        # 5. Draw statistics overlay (bottom-right corner)
        height, width = frame.shape[:2]
        stat_lines = [
            "=== DEBUG STATS ===",
            f"Raw YOLO:     {stats.get('raw_count', 0):3d}",
            f"Post-NMS:     {stats.get('nms_count', 0):3d}",
            f"Post-3D:      {stats.get('post_3d_count', 0):3d}",
            f"Tracks:       {stats.get('tracks_count', 0):3d}",
            f"  w/ detect:  {stats.get('tracks_with_detection', 0):3d}",
            f"  predict:    {stats.get('tracks_prediction_only', 0):3d}",
        ]

        # Calculate retention
        raw_count = stats.get('raw_count', 1)
        tracks_count = stats.get('tracks_count', 0)
        if raw_count > 0:
            retention = (tracks_count / raw_count) * 100
            stat_lines.append(f"Retention:    {retention:.1f}%")

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        line_height = 20
        padding = 10

        # Calculate background size
        max_width = 0
        for line in stat_lines:
            (text_width, text_height), _ = cv2.getTextSize(line, font, font_scale, thickness)
            max_width = max(max_width, text_width)

        bg_width = max_width + 2 * padding
        bg_height = len(stat_lines) * line_height + padding

        # Position in bottom-right corner
        bg_x = width - bg_width - 10
        bg_y = height - bg_height - 10

        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (bg_x, bg_y), (bg_x + bg_width, bg_y + bg_height), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Draw statistics text
        y_pos = bg_y + padding + 15
        for line in stat_lines:
            cv2.putText(frame, line, (bg_x + padding, y_pos), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
            y_pos += line_height

        # 6. Draw legend (top-center)
        legend_lines = [
            "YELLOW=Raw YOLO | GREEN=Post-NMS | CYAN=Post-3D | SOLID=Detection | DASHED=Prediction | MAGENTA=Track"
        ]

        legend_y = 10
        for line in legend_lines:
            (text_width, text_height), _ = cv2.getTextSize(line, font, 0.4, 1)
            legend_x = (width - text_width) // 2

            # Background
            overlay = frame.copy()
            cv2.rectangle(overlay, (legend_x - 5, legend_y - 5),
                         (legend_x + text_width + 5, legend_y + text_height + 5), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

            # Text
            cv2.putText(frame, line, (legend_x, legend_y + text_height),
                       font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            legend_y += 20

        return frame

    def annotate_detection(self, frame: np.ndarray, detection: dict) -> np.ndarray:
        """
        Annotate a single detection with 3D position information

        Args:
            frame: Video frame
            detection: Detection dictionary with bbox and 3D position

        Returns:
            Annotated frame
        """
        # Get bounding box - check different formats
        bbox = None
        if 'bbox' in detection:
            bbox = detection['bbox']
        elif 'detection' in detection and 'bbox' in detection['detection']:
            bbox = detection['detection']['bbox']

        if bbox:
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # Get track ID and assign color
            track_id = detection.get('track_id', -1)

            # Get color for this track ID
            if track_id >= 0:
                if track_id not in self.track_colors:
                    # Assign new color to this track
                    color_idx = len(self.track_colors) % len(self.color_palette)
                    self.track_colors[track_id] = self.color_palette[color_idx]
                color = self.track_colors[track_id]
            else:
                color = (0, 255, 0)  # Default green for no track ID

            # Check if this is a prediction (no real detection)
            is_prediction = detection.get('is_prediction', False)

            # Draw bounding box differently for predictions vs detections
            if is_prediction:
                # Draw dashed rectangle for predictions
                # Draw horizontal lines
                for i in range(x1, x2, 10):
                    cv2.line(frame, (i, y1), (min(i+5, x2), y1), color, 2)
                    cv2.line(frame, (i, y2), (min(i+5, x2), y2), color, 2)
                # Draw vertical lines
                for i in range(y1, y2, 10):
                    cv2.line(frame, (x1, i), (x1, min(i+5, y2)), color, 2)
                    cv2.line(frame, (x2, i), (x2, min(i+5, y2)), color, 2)
            else:
                # Draw solid rectangle for real detections
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            # Add track ID with larger, more visible text
            if track_id >= 0:
                # Draw background rectangle for better visibility
                text = f"ID: {track_id}" if not is_prediction else f"ID: {track_id} (pred)"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0
                thickness = 2
                (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)

                # Background rectangle
                cv2.rectangle(frame, (x1, y1-text_height-15), (x1+text_width+10, y1-5), color, -1)
                # White text on colored background
                cv2.putText(frame, text, (x1+5, y1-10), font, font_scale, (255, 255, 255), thickness)

            # Get 3D position info
            if 'position_3d' in detection:
                pos_3d = detection['position_3d']

                # Get position values - check different formats
                x_east = pos_3d.get('x', 0)  # East
                y_north = pos_3d.get('y', 0)  # North
                z_down = pos_3d.get('z', 0)   # Down (NED)

                # Also check for 'center' format
                if 'center' in pos_3d:
                    center = pos_3d['center']
                    x_east = center.get('x_east', x_east)
                    y_north = center.get('y_north', y_north)

                # Get distance and height
                distance = pos_3d.get('distance', pos_3d.get('horizontal_distance',
                                     np.sqrt(x_east**2 + y_north**2)))
                height_agl = pos_3d.get('height_agl', 0)

                # Create annotation text with 3D position
                info_lines = [
                    f"Dist: {distance:.1f}m",
                    f"Pos: ({x_east:.1f}, {y_north:.1f}) m",
                    f"Height: {height_agl:.1f}m AGL"
                ]

                # Add confidence if available
                confidence = detection.get('confidence', 0)
                if confidence > 0:
                    info_lines.append(f"Conf: {confidence:.2f}")

                    # Draw background rectangle for text
                    text_y = y1 - 10
                    line_height = 20
                    padding = 5

                    # Calculate text background size
                    max_width = max([cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX,
                                                     0.5, 1)[0][0] for line in info_lines])
                    bg_height = len(info_lines) * line_height + 2 * padding

                    # Ensure text stays within frame
                    if text_y - bg_height < 0:
                        text_y = y2 + bg_height + 10

                    # Draw semi-transparent background
                    overlay = frame.copy()
                    cv2.rectangle(overlay,
                                 (x1, text_y - bg_height),
                                 (x1 + max_width + 2 * padding, text_y),
                                 (0, 0, 0), -1)
                    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

                    # Draw text
                    for i, line in enumerate(info_lines):
                        cv2.putText(frame, line,
                                   (x1 + padding, text_y - bg_height + (i + 1) * line_height),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                    # Draw arrow pointing to detection center
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    cv2.arrowedLine(frame,
                                   (center_x, center_y),
                                   (center_x + int(x_east * 2), center_y - int(y_north * 2)),
                                   (255, 255, 0), 2, tipLength=0.3)

            # Add confidence if available
            if 'detection' in detection and 'confidence' in detection['detection']:
                conf = detection['detection']['confidence']
                cv2.putText(frame, f"{conf:.2f}",
                           (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX,
                           0.5, (255, 255, 0), 1)

        return frame


class MapVisualizationGenerator:
    """Generate map-style visualization video showing drone and detections"""

    def __init__(self, detections_json: str, output_path: str,
                 video_duration: float = None, fps: float = 30.0):
        """
        Initialize map visualization generator

        Args:
            detections_json: Path to JSON file with 3D detection results
            output_path: Output video path
            video_duration: Duration of output video in seconds
            fps: Frames per second for output video
        """
        self.output_path = output_path
        self.fps = fps

        # Load detections
        with open(detections_json, 'r') as f:
            self.detections = json.load(f)

        # Group by frame and get time range
        self.detections_by_frame = {}
        self.timestamps = []

        # Check if detections is a list of frames or individual detections
        if self.detections and isinstance(self.detections[0], dict):
            if 'frame_id' in self.detections[0]:
                # Format: list of frames with detections
                for frame_data in self.detections:
                    frame_id = frame_data.get('frame_id', 0)
                    timestamp = frame_data.get('timestamp', frame_id / fps)
                    detections_list = frame_data.get('detections', [])

                    if detections_list:
                        self.detections_by_frame[frame_id] = detections_list
                        self.timestamps.append(timestamp)
            else:
                # Format: flat list of detections
                for det in self.detections:
                    frame_idx = det.get('frame_idx', det.get('frame_id', 0))
                    timestamp = det.get('timestamp', frame_idx / fps)

                    if frame_idx not in self.detections_by_frame:
                        self.detections_by_frame[frame_idx] = []
                    self.detections_by_frame[frame_idx].append(det)
                    self.timestamps.append(timestamp)

        # Set video duration
        if video_duration is None and self.timestamps:
            self.duration = max(self.timestamps)
        else:
            self.duration = video_duration or 10.0

        self.total_frames = int(self.duration * self.fps)

        print(f"Creating map visualization: {self.duration:.1f}s @ {self.fps} fps")
        print(f"Total detections: {len(self.detections)}")

    def generate_map_video(self):
        """Generate map visualization video"""

        # Setup figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Configure axes
        ax1.set_title('Bird\'s Eye View (Top-Down)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('East (m)')
        ax1.set_ylabel('North (m)')
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')

        ax2.set_title('Side View', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Horizontal Distance (m)')
        ax2.set_ylabel('Altitude (m)')
        ax2.grid(True, alpha=0.3)
        ax2.invert_yaxis()

        # Initialize plot elements
        # Drone markers
        drone_marker1, = ax1.plot([], [], 'b^', markersize=12, label='Drone')
        drone_marker2, = ax2.plot([], [], 'b^', markersize=12, label='Drone')

        # Detection markers
        detections_scatter1 = ax1.scatter([], [], c='red', s=50, alpha=0.6, label='Detections')
        detections_scatter2 = ax2.scatter([], [], c='red', s=50, alpha=0.6, label='Detections')

        # Trail for drone movement
        drone_trail1, = ax1.plot([], [], 'b-', alpha=0.3, linewidth=1)
        drone_trail2, = ax2.plot([], [], 'b-', alpha=0.3, linewidth=1)

        # History trails
        self.drone_history = deque(maxlen=100)
        self.detection_history = deque(maxlen=500)
        self.last_known_altitude = 0.2  # Start at ground level instead of 25m

        # Add legends
        ax1.legend(loc='upper right')
        ax2.legend(loc='upper right')

        # Add distance circles to bird's eye view
        for radius in [10, 20, 30]:
            circle = plt.Circle((0, 0), radius, fill=False,
                              linestyle='--', alpha=0.2, color='gray')
            ax1.add_artist(circle)
            # Add distance labels
            ax1.text(radius, 0, f'{radius}m', fontsize=8, alpha=0.5, ha='left')

        # Time text
        time_text = fig.text(0.5, 0.95, '', ha='center', fontsize=12, fontweight='bold')

        def init():
            """Initialize animation"""
            # Center drone at origin with dynamic range
            view_range = 30  # 30m view range
            ax1.set_xlim(-view_range, view_range)   # Centered at drone
            ax1.set_ylim(-view_range, view_range)   # Centered at drone
            ax2.set_xlim(0, 40)    # Distance up to 40m

            # Dynamically set altitude range based on actual data
            min_alt = 0
            max_alt = 40  # Default
            if self.detections_by_frame:
                all_altitudes = []
                for frame_dets in self.detections_by_frame.values():
                    if frame_dets and 'drone_state' in frame_dets[0]:
                        alt = frame_dets[0]['drone_state'].get('altitude_agl', 0)
                        if alt > 0:  # Only consider valid altitudes
                            all_altitudes.append(alt)
                if all_altitudes:
                    min_alt = 0  # Always start from ground
                    max_alt = max(45, max(all_altitudes) + 5)  # Add 5m margin
                    # Store initial altitude
                    if all_altitudes:
                        self.last_known_altitude = all_altitudes[0]

            ax2.set_ylim(min_alt, max_alt)
            return []

        def update(frame_num):
            """Update animation for each frame"""
            # Calculate current time
            current_time = frame_num / self.fps

            # Find detections near this time
            current_detections = []

            # Look for detections at corresponding frame
            for frame_id, dets in self.detections_by_frame.items():
                frame_time = frame_id / 20.0  # Convert frame to time (20 fps video)
                if abs(frame_time - current_time) < 0.5:  # Within 0.5 second window
                    current_detections.extend(dets)

            # Extract positions
            det_positions_xy = []
            det_positions_dist_alt = []

            for det in current_detections:
                if 'position_3d' in det:
                    pos_3d = det['position_3d']

                    # Check different formats
                    if 'x' in pos_3d and 'y' in pos_3d:
                        x_east = pos_3d.get('x', 0)
                        y_north = pos_3d.get('y', 0)
                    elif 'center' in pos_3d:
                        center = pos_3d['center']
                        x_east = center.get('x_east', 0)
                        y_north = center.get('y_north', 0)
                    else:
                        continue

                    det_positions_xy.append([x_east, y_north])

                    # For side view
                    distance = pos_3d.get('distance', pos_3d.get('horizontal_distance',
                                         np.sqrt(x_east**2 + y_north**2)))

                    # Get drone altitude from state
                    if 'drone_state' in det:
                        altitude = det['drone_state'].get('altitude_agl', self.last_known_altitude)
                    else:
                        altitude = self.last_known_altitude

                    det_positions_dist_alt.append([distance, altitude])

            # Update drone position (assuming it's at origin for simplicity)
            # In reality, you'd track drone movement from the states
            drone_x, drone_y = 0, 0
            drone_alt = self.last_known_altitude  # Use last known altitude instead of 25m

            # Get actual drone position if available
            if current_detections and 'drone_state' in current_detections[0]:
                state = current_detections[0]['drone_state']
                # First try to get altitude from altitude_agl
                if 'altitude_agl' in state:
                    drone_alt = state['altitude_agl']
                    self.last_known_altitude = drone_alt  # Update last known
                elif 'position_ned' in state:
                    pos = state['position_ned']
                    if len(pos) >= 3:
                        drone_x = pos[0]
                        drone_y = pos[1]
                        drone_alt = -pos[2] if pos[2] < 0 else pos[2]
            else:
                # If no detections in current frame, look for nearest frame with drone_state
                nearest_frame_id = int(current_time * 20)  # Convert time to frame
                for offset in range(0, 100, 5):  # Search within +/-100 frames
                    for sign in [1, -1]:
                        check_frame_id = nearest_frame_id + (sign * offset)
                        if check_frame_id in self.detections_by_frame:
                            frame_dets = self.detections_by_frame[check_frame_id]
                            if frame_dets and 'drone_state' in frame_dets[0]:
                                state = frame_dets[0]['drone_state']
                                if 'altitude_agl' in state:
                                    drone_alt = state['altitude_agl']
                                    self.last_known_altitude = drone_alt
                                    break
                    if drone_alt != self.last_known_altitude:  # Found actual altitude
                        break

            # Update drone position
            drone_marker1.set_data([drone_x], [drone_y])
            drone_marker2.set_data([0], [drone_alt])

            # Update drone trail
            self.drone_history.append((drone_x, drone_y, drone_alt))
            if len(self.drone_history) > 1:
                trail_xy = np.array([(h[0], h[1]) for h in self.drone_history])
                drone_trail1.set_data(trail_xy[:, 0], trail_xy[:, 1])

                trail_alt = np.array([(0, h[2]) for h in self.drone_history])
                drone_trail2.set_data(trail_alt[:, 0], trail_alt[:, 1])

            # Update detections
            if det_positions_xy:
                det_xy = np.array(det_positions_xy)
                detections_scatter1.set_offsets(det_xy)

                # Add to history with fade
                for pos in det_positions_xy:
                    self.detection_history.append(pos)

            if det_positions_dist_alt:
                det_dist_alt = np.array(det_positions_dist_alt)
                detections_scatter2.set_offsets(det_dist_alt)

            # Update time text with altitude info
            time_text.set_text(f'Time: {current_time:.2f}s | Frame: {frame_num}/{self.total_frames} | Drone Alt: {drone_alt:.1f}m')

            # Update statistics text
            stats_text = f"Active Detections: {len(current_detections)}"
            if current_detections and 'position_3d' in current_detections[0]:
                avg_dist = np.mean([d['position_3d'].get('horizontal_distance', 0)
                                   for d in current_detections if 'position_3d' in d])
                stats_text += f" | Avg Distance: {avg_dist:.1f}m"

            fig.suptitle(stats_text, fontsize=10, y=0.02)

            return [drone_marker1, drone_marker2, detections_scatter1, detections_scatter2,
                   drone_trail1, drone_trail2, time_text]

        # Create animation
        anim = FuncAnimation(fig, update, init_func=init,
                           frames=self.total_frames, interval=1000/self.fps,
                           blit=False)

        # Save animation
        print(f"Saving map visualization to {self.output_path}")
        writer = FFMpegWriter(fps=self.fps, metadata={'artist': 'Detection3D'}, bitrate=2000)
        anim.save(self.output_path, writer=writer, dpi=100)

        plt.close(fig)
        print(f"Map visualization saved: {self.output_path}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Generate detection visualization videos')
    parser.add_argument('--video', type=str, required=True,
                       help='Path to original video')
    parser.add_argument('--detections', type=str, required=True,
                       help='Path to detections_3d.json file')
    parser.add_argument('--output-annotated', type=str,
                       default='output_annotated_video.mp4',
                       help='Output path for annotated video')
    parser.add_argument('--output-map', type=str,
                       default='output_map_visualization.mp4',
                       help='Output path for map visualization video')
    parser.add_argument('--fps', type=float, default=20.0,
                       help='FPS for map visualization')
    parser.add_argument('--debug-mode', action='store_true',
                       help='Enable debug visualization mode (show raw detections, NMS, predictions, associations)')

    args = parser.parse_args()

    # Generate annotated video
    print("\n" + "="*60)
    print("GENERATING ANNOTATED VIDEO")
    if args.debug_mode:
        print("*** DEBUG MODE ENABLED ***")
    print("="*60)

    annotator = DetectionVideoGenerator(
        video_path=args.video,
        detections_json=args.detections,
        output_path=args.output_annotated,
        debug_mode=args.debug_mode
    )
    annotator.generate_annotated_video()

    # Generate map visualization
    print("\n" + "="*60)
    print("GENERATING MAP VISUALIZATION")
    print("="*60)

    # Get video duration from the original video
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / fps if fps > 0 else 85.0
    cap.release()

    map_gen = MapVisualizationGenerator(
        detections_json=args.detections,
        output_path=args.output_map,
        video_duration=video_duration,  # Pass actual video duration
        fps=args.fps
    )
    map_gen.generate_map_video()

    print("\n" + "="*60)
    print("VIDEO GENERATION COMPLETE!")
    print("="*60)
    print(f"Annotated video: {args.output_annotated}")
    print(f"Map visualization: {args.output_map}")


if __name__ == "__main__":
    main()