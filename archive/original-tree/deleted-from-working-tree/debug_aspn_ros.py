#!/usr/bin/env python3
import sqlite3
from pathlib import Path

try:
    from aspn_msgs.msg import MeasurementPositionVelocityAttitude
    from rclpy.serialization import deserialize_message
except ImportError:
    print("Error: ROS2 and aspn_msgs must be installed")
    print("Run this script with: source install/setup.bash && python3 script.py")
    exit(1)

def debug_with_ros():
    rosbag_path = "/Users/ericlima/tub/tracker/Sportcomplex_hallcd_71125/flying_1/rosbag_20251107_135705"

    db_path = Path(rosbag_path) / "rosbag_20251107_135705_0.db3"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Get topic ID
    cursor.execute("SELECT id FROM topics WHERE name='/kiss/aspnpvt'")
    result = cursor.fetchone()
    if not result:
        print("Topic /kiss/aspnpvt not found")
        return

    topic_id = result[0]

    # Get first 3 messages
    cursor.execute("SELECT timestamp, data FROM messages WHERE topic_id = ? LIMIT 3", (topic_id,))

    for i, (timestamp, data) in enumerate(cursor.fetchall()):
        print(f"\n=== Message {i+1} ===")
        print(f"Timestamp: {timestamp}")

        # Deserialize using ROS2
        msg = deserialize_message(data, MeasurementPositionVelocityAttitude)

        print(f"Frame ID: {msg.header.frame_id}")
        print(f"Position: p1={msg.p1}, p2={msg.p2}, p3={msg.p3}")
        print(f"Velocity: v1={msg.v1}, v2={msg.v2}, v3={msg.v3}")
        print(f"Quaternion: w={msg.quaternion[0]}, x={msg.quaternion[1]}, y={msg.quaternion[2]}, z={msg.quaternion[3]}")
        print(f"Reference frame: {msg.reference_frame}")

    conn.close()

if __name__ == "__main__":
    debug_with_ros()
