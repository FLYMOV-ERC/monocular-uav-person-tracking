#!/usr/bin/env python3
"""
Extract telemetry data from rosbag including altitude and attitude
"""

import sqlite3
from pathlib import Path
import json
import struct
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timezone

def decode_cdr(data: bytes) -> dict:
    """
    Decode CDR serialized ROS2 message data
    This is a simplified decoder for basic types
    """
    result = {}
    offset = 0

    # Skip CDR header (4 bytes)
    offset += 4

    # Try to extract floats (common in telemetry data)
    floats = []
    while offset + 4 <= len(data):
        try:
            value = struct.unpack_from('<f', data, offset)[0]
            floats.append(value)
            offset += 4
        except:
            break

    return {'raw_floats': floats, 'raw_data': data.hex()}

def extract_telemetry(bag_path: Path) -> Dict:
    """
    Extract telemetry data from rosbag

    Args:
        bag_path: Path to rosbag directory

    Returns:
        Dictionary with telemetry by timestamp
    """
    db_path = bag_path / "person_bag_localpos_0.db3"

    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Get all topics
    cursor.execute("SELECT id, name, type FROM topics")
    topics = cursor.fetchall()

    print("Available topics:")

    # Specific topics we need
    altitude_topic = None
    attitude_topic = None
    position_topic = None

    for topic_id, name, msg_type in topics:
        print(f"  {topic_id}: {name} [{msg_type}]")

        # Find specific topics
        if '/avia/height' in name:
            altitude_topic = (topic_id, name, msg_type)
        elif '/fused_attitude' in name or '/fmu/out/vehicle_attitude' in name:
            attitude_topic = (topic_id, name, msg_type)
        elif '/aspnpvt/pos' in name or '/kiss_icp/pos' in name:
            position_topic = (topic_id, name, msg_type)

    telemetry_data = []

    # Extract altitude data
    if altitude_topic:
        topic_id, topic_name, _ = altitude_topic
        print(f"\nExtracting altitude from {topic_name}...")

        cursor.execute("""
            SELECT timestamp, data
            FROM messages
            WHERE topic_id = ?
            ORDER BY timestamp
        """, (topic_id,))

        messages = cursor.fetchall()
        print(f"  Found {len(messages)} altitude messages")

        for timestamp, data in messages:
            # Skip CDR header (4 bytes) and extract doubles
            offset = 4
            doubles = []
            while offset + 8 <= len(data):
                try:
                    value = struct.unpack_from('<d', data, offset)[0]
                    doubles.append(value)
                    offset += 8
                except:
                    break

            # Altitude is at index 7 in doubles array
            if len(doubles) > 7:
                altitude = doubles[7]

                telemetry_data.append({
                    'timestamp': timestamp,
                    'altitude_agl': altitude,
                    'topic': topic_name
                })

    # Extract attitude data
    if attitude_topic:
        topic_id, topic_name, _ = attitude_topic
        print(f"\nExtracting attitude from {topic_name}...")

        cursor.execute("""
            SELECT timestamp, data
            FROM messages
            WHERE topic_id = ?
            ORDER BY timestamp
        """, (topic_id,))

        messages = cursor.fetchall()
        print(f"  Found {len(messages)} attitude messages")

        # Match attitude to altitude by timestamp
        for timestamp, data in messages:
            # Skip CDR header and extract floats for quaternion
            offset = 4
            # Skip timestamp fields (16 bytes)
            offset += 16

            # Extract quaternion (4 floats)
            quaternion = []
            for i in range(4):
                if offset + 4 <= len(data):
                    value = struct.unpack_from('<f', data, offset)[0]
                    quaternion.append(value)
                    offset += 4

            if len(quaternion) == 4:
                # Convert quaternion to euler angles
                qw, qx, qy, qz = quaternion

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

                # Find matching altitude entry
                for entry in telemetry_data:
                    if abs(entry['timestamp'] - timestamp) < 5e6:  # Within 5ms
                        entry['roll'] = roll
                        entry['pitch'] = pitch
                        entry['yaw'] = yaw
                        entry['quaternion'] = quaternion
                        break

    conn.close()

    # Print sample data
    if telemetry_data:
        print(f"\nSample telemetry data:")
        for entry in telemetry_data[:5]:
            print(f"  Time: {entry['timestamp']}, Alt: {entry.get('altitude_agl', 0):.2f}m")

    return telemetry_data

def extract_video_timestamps(bag_path: Path) -> List[int]:
    """
    Extract video frame timestamps for synchronization
    """
    db_path = bag_path / "person_bag_localpos_0.db3"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Find video topic
    cursor.execute("""
        SELECT id, name FROM topics
        WHERE name LIKE '%image%' OR name LIKE '%video%' OR name LIKE '%camera%'
    """)
    video_topics = cursor.fetchall()

    timestamps = []
    if video_topics:
        video_id = video_topics[0][0]
        cursor.execute("""
            SELECT timestamp FROM messages
            WHERE topic_id = ?
            ORDER BY timestamp
        """, (video_id,))
        timestamps = [row[0] for row in cursor.fetchall()]
        print(f"Found {len(timestamps)} video frames")

    conn.close()
    return timestamps

def synchronize_telemetry_with_frames(telemetry: List[Dict], frame_timestamps: List[int]) -> List[Dict]:
    """
    Synchronize telemetry data with video frames
    """
    synchronized = []

    if not telemetry:
        return synchronized

    telemetry_times = [t['timestamp'] for t in telemetry]

    for frame_idx, frame_time in enumerate(frame_timestamps):
        # Find nearest telemetry
        nearest_telemetry = None
        min_diff = float('inf')

        for tel_entry in telemetry:
            diff = abs(tel_entry['timestamp'] - frame_time)
            if diff < min_diff:
                min_diff = diff
                nearest_telemetry = tel_entry

        frame_data = {
            'frame_id': frame_idx,
            'timestamp': frame_time / 1e9,  # Convert to seconds
            'telemetry': nearest_telemetry if nearest_telemetry else {}
        }
        synchronized.append(frame_data)

    return synchronized

def main():
    import argparse

    parser = argparse.ArgumentParser(description='Extract telemetry from rosbag')
    parser.add_argument('--bag', type=str, default='person_bag_localpos',
                       help='Path to rosbag directory')
    parser.add_argument('--output', type=str, default='output_rosbag_final/telemetry.json',
                       help='Output JSON file')

    args = parser.parse_args()

    bag_path = Path(args.bag)
    if not bag_path.exists():
        print(f"Error: Bag not found: {bag_path}")
        return

    print(f"Extracting telemetry from {bag_path}")

    # Extract telemetry
    telemetry = extract_telemetry(bag_path)

    # Extract video timestamps
    frame_timestamps = extract_video_timestamps(bag_path)

    # Synchronize if we have both
    if telemetry and frame_timestamps:
        synchronized = synchronize_telemetry_with_frames(telemetry, frame_timestamps)

        # Save full telemetry data
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Also save full raw telemetry
        telemetry_path = output_path.parent / "telemetry_raw.json"
        with open(telemetry_path, 'w') as f:
            json.dump(telemetry, f, indent=2, default=str)
        print(f"Saved raw telemetry to {telemetry_path}")

        # Save synchronized data
        sync_path = output_path.parent / "telemetry_sync.json"
        with open(sync_path, 'w') as f:
            json.dump(synchronized, f, indent=2, default=str)
        print(f"Saved synchronized telemetry to {sync_path}")

        # Print altitude statistics
        altitudes = [t['altitude_agl'] for t in telemetry if 'altitude_agl' in t]
        if altitudes:
            print(f"\nAltitude statistics:")
            print(f"  Min: {min(altitudes):.2f}m")
            print(f"  Max: {max(altitudes):.2f}m")
            print(f"  Mean: {sum(altitudes)/len(altitudes):.2f}m")
    else:
        print("No telemetry or video data found")

if __name__ == "__main__":
    main()