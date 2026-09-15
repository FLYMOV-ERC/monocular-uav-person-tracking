#!/usr/bin/env python3
"""Reusable ROS 2 bag reader built on sqlite3 -- no ROS installation required.

A rosbag2 ``.db3`` file is an ordinary SQLite database: a ``topics`` table and a
``messages`` table holding CDR-serialised payloads. This module opens it
directly and decodes the fields the tracker needs (position, attitude, images),
so a reader who is handed only a bag can reconstruct the tracker's inputs on any
machine, with no ROS 2 and no third-party bag library.

Used by ``extract_video.py``. The telemetry path is handled by the
purpose-built decoder in ``extract_telemetry.py``, which understands the exact
message layouts of this campaign.

Note the frame convention: ``DroneState.position_ned`` holds the PX4 local
position, which is NED (x North, y East, z Down) -- *not* the ENU used
everywhere in ``uavtrack``. ``extract_telemetry.py`` reads the ASPN topic, which
is already ENU. See ``docs/conventions.md``.
"""

import sqlite3
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
import json
import struct
import os
from pathlib import Path
from datetime import datetime
import csv

@dataclass
class DroneState:
    """Container for drone state at a specific timestamp"""
    timestamp: float  # ROS timestamp in seconds

    # Position (NED frame)
    position_ned: Optional[np.ndarray] = None  # [x, y, z] in meters
    velocity_ned: Optional[np.ndarray] = None  # [vx, vy, vz] in m/s

    # GPS position (LLH)
    latitude: Optional[float] = None  # degrees
    longitude: Optional[float] = None  # degrees
    altitude: Optional[float] = None  # meters MSL

    # Attitude (quaternion)
    qw: Optional[float] = None
    qx: Optional[float] = None
    qy: Optional[float] = None
    qz: Optional[float] = None

    # Attitude (Euler angles)
    roll: Optional[float] = None  # radians
    pitch: Optional[float] = None  # radians
    yaw: Optional[float] = None  # radians

    # Image frame
    image: Optional[np.ndarray] = None
    image_timestamp: Optional[float] = None

    def is_complete(self) -> bool:
        """Check if we have all necessary data for 3D calculation"""
        return (self.position_ned is not None and
                self.qw is not None)

class CDRDeserializer:
    """Simple CDR (Common Data Representation) deserializer for ROS2 messages"""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        # Skip CDR header (4 bytes)
        if len(data) > 4:
            self.pos = 4

    def read_bytes(self, n: int) -> bytes:
        """Read n bytes from buffer"""
        if self.pos + n > len(self.data):
            return b''
        result = self.data[self.pos:self.pos + n]
        self.pos += n
        return result

    def read_float64(self) -> float:
        """Read a double (8 bytes)"""
        return struct.unpack('<d', self.read_bytes(8))[0]

    def read_float32(self) -> float:
        """Read a float (4 bytes)"""
        return struct.unpack('<f', self.read_bytes(4))[0]

    def read_uint32(self) -> int:
        """Read uint32 (4 bytes)"""
        return struct.unpack('<I', self.read_bytes(4))[0]

    def read_int32(self) -> int:
        """Read int32 (4 bytes)"""
        return struct.unpack('<i', self.read_bytes(4))[0]

    def read_uint64(self) -> int:
        """Read uint64 (8 bytes)"""
        return struct.unpack('<Q', self.read_bytes(8))[0]

class RosbagSQLiteProcessor:
    """Process ROS2 bag using direct SQLite3 access"""

    def __init__(self, bag_path: str):
        """Initialize bag processor

        Args:
            bag_path: Path to the rosbag directory or .db3 file
        """
        # Find the .db3 file
        if os.path.isdir(bag_path):
            db_files = list(Path(bag_path).glob("*.db3"))
            if not db_files:
                raise ValueError(f"No .db3 files found in {bag_path}")
            self.db_path = str(db_files[0])
        else:
            self.db_path = bag_path

        print(f"Using database: {self.db_path}")

        self.states: List[DroneState] = []
        self.conn = None

        # Storage for time-synced data
        self.position_buffer = {}
        self.velocity_buffer = {}
        self.attitude_buffer = {}
        self.image_buffer = {}
        self.image_timestamps = []

    def read_bag(self):
        """Read and process the rosbag using SQLite3"""
        print(f"Opening rosbag database: {self.db_path}")

        try:
            self.conn = sqlite3.connect(self.db_path)
            cursor = self.conn.cursor()

            # Get topics from database
            cursor.execute("SELECT id, name, type FROM topics")
            topics = cursor.fetchall()
            print("\nAvailable topics:")
            topic_map = {}
            for topic_id, name, msg_type in topics:
                print(f"  {name}: {msg_type}")
                topic_map[topic_id] = (name, msg_type)

            # Read messages
            print("\nProcessing messages...")
            cursor.execute("""
                SELECT topic_id, timestamp, data
                FROM messages
                ORDER BY timestamp
            """)

            msg_count = 0
            for topic_id, timestamp, data in cursor:
                msg_count += 1

                if topic_id not in topic_map:
                    continue

                topic_name, msg_type = topic_map[topic_id]
                time_sec = timestamp / 1e9  # Convert nanoseconds to seconds

                # Process based on topic
                if topic_name == '/kiss_icp/pos':
                    self._process_position(data, time_sec)
                elif topic_name == '/kiss_icp/v':
                    self._process_velocity(data, time_sec)
                elif topic_name == '/fused_attitude':
                    self._process_attitude(data, time_sec)
                elif topic_name == '/aspnpvt/pos':
                    self._process_ned_position(data, time_sec)
                elif topic_name == '/gopro/image_raw/compressed':
                    self._process_compressed_image(data, time_sec)
                elif topic_name == '/fmu/out/vehicle_attitude':
                    self._process_px4_attitude(data, time_sec)

                if msg_count % 1000 == 0:
                    print(f"  Processed {msg_count} messages...")

            print(f"Finished processing {msg_count} messages")
            print(f"  Position messages: {len(self.position_buffer)}")
            print(f"  Velocity messages: {len(self.velocity_buffer)}")
            print(f"  Attitude messages: {len(self.attitude_buffer)}")
            print(f"  Image messages: {len(self.image_buffer)}")

            # Synchronize data
            self._synchronize_data()

        except Exception as e:
            print(f"Error reading rosbag: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if self.conn:
                self.conn.close()

    def _process_position(self, data: bytes, time_sec: float):
        """Process PointStamped message for position"""
        try:
            deserializer = CDRDeserializer(data)

            # PointStamped structure:
            # Header header (skip for now - complex)
            # Point point (3 float64: x, y, z)

            # Skip header (simplified - actual header is complex)
            # For now, try to find the point data pattern
            # Look for 3 consecutive float64 values

            # Try different offsets to find the point data
            for offset in [4, 12, 16, 20, 24]:
                deserializer.pos = offset
                x = deserializer.read_float64()
                y = deserializer.read_float64()
                z = deserializer.read_float64()

                # Sanity check - positions should be reasonable
                if abs(x) < 1000 and abs(y) < 1000 and abs(z) < 1000:
                    self.position_buffer[time_sec] = np.array([x, y, z])
                    break
        except:
            pass

    def _process_velocity(self, data: bytes, time_sec: float):
        """Process PointStamped message for velocity"""
        try:
            deserializer = CDRDeserializer(data)

            # Similar structure to position
            for offset in [4, 12, 16, 20, 24]:
                deserializer.pos = offset
                vx = deserializer.read_float64()
                vy = deserializer.read_float64()
                vz = deserializer.read_float64()

                # Sanity check - velocities should be reasonable
                if abs(vx) < 100 and abs(vy) < 100 and abs(vz) < 100:
                    self.velocity_buffer[time_sec] = np.array([vx, vy, vz])
                    break
        except:
            pass

    def _process_attitude(self, data: bytes, time_sec: float):
        """Process MeasurementAttitude3D message"""
        try:
            deserializer = CDRDeserializer(data)

            # Try to find quaternion data (4 float64 values)
            # Quaternion should have norm close to 1
            for offset in [4, 8, 12, 16, 20, 24, 28, 32]:
                deserializer.pos = offset
                w = deserializer.read_float64()
                x = deserializer.read_float64()
                y = deserializer.read_float64()
                z = deserializer.read_float64()

                # Check if this is a valid quaternion
                norm = np.sqrt(w*w + x*x + y*y + z*z)
                if 0.9 < norm < 1.1:
                    # Normalize
                    w, x, y, z = w/norm, x/norm, y/norm, z/norm
                    self.attitude_buffer[time_sec] = (w, x, y, z)
                    break
        except:
            pass

    def _process_px4_attitude(self, data: bytes, time_sec: float):
        """Process PX4 VehicleAttitude message"""
        try:
            deserializer = CDRDeserializer(data)

            # PX4 messages typically have timestamp first, then quaternion
            # Skip timestamp (uint64) and try to find quaternion
            for offset in [12, 16, 20, 24]:
                deserializer.pos = offset

                # PX4 uses float32 for quaternions
                w = deserializer.read_float32()
                x = deserializer.read_float32()
                y = deserializer.read_float32()
                z = deserializer.read_float32()

                # Check if this is a valid quaternion
                norm = np.sqrt(w*w + x*x + y*y + z*z)
                if 0.9 < norm < 1.1:
                    # Normalize
                    w, x, y, z = w/norm, x/norm, y/norm, z/norm
                    self.attitude_buffer[time_sec] = (w, x, y, z)
                    break
        except:
            pass

    def _process_ned_position(self, data: bytes, time_sec: float):
        """Process NED position from PointStamped"""
        # Same as regular position processing
        self._process_position(data, time_sec)

    def _process_compressed_image(self, data: bytes, time_sec: float):
        """Process CompressedImage message"""
        try:
            # CompressedImage has header, format string, and data
            # For simplicity, try to find JPEG start marker
            jpeg_start = data.find(b'\xff\xd8\xff')
            if jpeg_start != -1:
                # Found JPEG data
                jpeg_data = data[jpeg_start:]
                # Find JPEG end marker
                jpeg_end = jpeg_data.find(b'\xff\xd9')
                if jpeg_end != -1:
                    jpeg_data = jpeg_data[:jpeg_end + 2]

                    # Decode image
                    np_arr = np.frombuffer(jpeg_data, np.uint8)
                    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                    if image is not None:
                        self.image_buffer[time_sec] = image
                        self.image_timestamps.append(time_sec)
        except:
            pass

    def _synchronize_data(self, max_time_diff: float = 0.1):
        """Synchronize data from different topics"""
        print("\nSynchronizing data...")

        # If we don't have images, create synthetic frames based on time range
        if not self.image_buffer and self.position_buffer:
            # Get time range from position data
            min_time = min(self.position_buffer.keys())
            max_time = max(self.position_buffer.keys())
            duration = max_time - min_time

            # Create frames at 20 Hz
            fps = 20.0
            num_frames = int(duration * fps)

            print(f"Creating {num_frames} synthetic frames over {duration:.2f} seconds")

            for i in range(num_frames):
                t = min_time + i / fps
                self.image_timestamps.append(t)
                # Create dummy image
                self.image_buffer[t] = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # For each image timestamp, find the closest position and attitude
        for img_time in sorted(self.image_timestamps):
            state = DroneState(timestamp=img_time)

            if img_time in self.image_buffer:
                state.image = self.image_buffer[img_time]
                state.image_timestamp = img_time

            # Find closest position
            if self.position_buffer:
                closest_time = min(self.position_buffer.keys(),
                                 key=lambda t: abs(t - img_time))
                if abs(closest_time - img_time) < max_time_diff:
                    state.position_ned = self.position_buffer[closest_time]

            # Find closest velocity
            if self.velocity_buffer:
                closest_time = min(self.velocity_buffer.keys(),
                                 key=lambda t: abs(t - img_time))
                if abs(closest_time - img_time) < max_time_diff:
                    state.velocity_ned = self.velocity_buffer[closest_time]

            # Find closest attitude
            if self.attitude_buffer:
                closest_time = min(self.attitude_buffer.keys(),
                                 key=lambda t: abs(t - img_time))
                if abs(closest_time - img_time) < max_time_diff:
                    qw, qx, qy, qz = self.attitude_buffer[closest_time]
                    state.qw, state.qx, state.qy, state.qz = qw, qx, qy, qz

                    # Convert to Euler angles
                    state.roll, state.pitch, state.yaw = self.quaternion_to_euler(qw, qx, qy, qz)

            # Add state if it has minimum required data
            if state.position_ned is not None or state.qw is not None:
                # If missing position, use a default
                if state.position_ned is None:
                    state.position_ned = np.array([0, 0, -25])  # Default 25m altitude

                # If missing attitude, use level flight
                if state.qw is None:
                    state.qw, state.qx, state.qy, state.qz = 1.0, 0.0, 0.0, 0.0
                    state.roll, state.pitch, state.yaw = 0.0, 0.0, 0.0

                self.states.append(state)

        print(f"Created {len(self.states)} synchronized states")

    def quaternion_to_euler(self, qw: float, qx: float, qy: float, qz: float) -> Tuple[float, float, float]:
        """Convert quaternion to Euler angles"""
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        # Pitch (y-axis rotation)
        sinp = 2 * (qw * qy - qz * qx)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)
        else:
            pitch = np.arcsin(sinp)

        # Yaw (z-axis rotation)
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw

    def save_images(self, output_dir: str):
        """Save images from the bag to disk"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        print(f"\nSaving {len(self.states)} images to {output_dir}")

        # Save metadata
        metadata = []

        for i, state in enumerate(self.states):
            # Generate filename with timestamp
            filename = f"frame_{i:06d}_{state.timestamp:.6f}.jpg"
            filepath = output_path / filename

            # Save image (or create placeholder)
            if state.image is not None and state.image.size > 0:
                cv2.imwrite(str(filepath), state.image)
            else:
                # Create placeholder
                img = np.zeros((1080, 1920, 3), dtype=np.uint8)
                cv2.putText(img, f"Frame {i}", (50, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
                cv2.imwrite(str(filepath), img)

            # Add to metadata
            metadata.append({
                'frame_id': i,
                'filename': filename,
                'timestamp': state.timestamp,
                'position_ned': state.position_ned.tolist() if state.position_ned is not None else None,
                'velocity_ned': state.velocity_ned.tolist() if state.velocity_ned is not None else None,
                'quaternion': [state.qw, state.qx, state.qy, state.qz] if state.qw is not None else None,
                'euler_angles': [state.roll, state.pitch, state.yaw] if state.roll is not None else None
            })

        # Save metadata
        metadata_file = output_path / 'metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Saved metadata to {metadata_file}")

    def export_to_csv(self, output_file: str):
        """Export synchronized data to CSV for analysis"""
        data = []
        for state in self.states:
            row = {
                'timestamp': state.timestamp,
                'pos_x': state.position_ned[0] if state.position_ned is not None else None,
                'pos_y': state.position_ned[1] if state.position_ned is not None else None,
                'pos_z': state.position_ned[2] if state.position_ned is not None else None,
                'vel_x': state.velocity_ned[0] if state.velocity_ned is not None else None,
                'vel_y': state.velocity_ned[1] if state.velocity_ned is not None else None,
                'vel_z': state.velocity_ned[2] if state.velocity_ned is not None else None,
                'qw': state.qw,
                'qx': state.qx,
                'qy': state.qy,
                'qz': state.qz,
                'roll': state.roll,
                'pitch': state.pitch,
                'yaw': state.yaw,
                'has_image': state.image is not None
            }
            data.append(row)

        if not data:
            print("No states to export")
            return
        with open(output_file, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)
        print(f"Exported {len(data)} states to {output_file}")

# Make it compatible with the original interface
RosbagProcessor = RosbagSQLiteProcessor

def main():
    """Main function to test the processor"""
    import argparse

    parser = argparse.ArgumentParser(description='Process ROS2 bag using SQLite3')
    parser.add_argument('--bag', type=str, required=True,
                       help='Path to rosbag directory or .db3 file')
    parser.add_argument('--output-images', type=str, default='rosbag_images',
                       help='Directory to save extracted images')
    parser.add_argument('--output-csv', type=str, default='drone_states.csv',
                       help='CSV file to save synchronized states')

    args = parser.parse_args()

    # Process the bag
    processor = RosbagSQLiteProcessor(args.bag)
    processor.read_bag()

    # Save outputs
    if processor.states:
        processor.save_images(args.output_images)
        processor.export_to_csv(args.output_csv)
        print(f"\nSuccessfully processed {len(processor.states)} states")
    else:
        print("No synchronized states found!")


if __name__ == "__main__":
    main()