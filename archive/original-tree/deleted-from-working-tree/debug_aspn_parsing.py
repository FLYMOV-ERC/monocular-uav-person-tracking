#!/usr/bin/env python3
import struct
import sqlite3
from pathlib import Path

def debug_aspn_message():
    rosbag_path = "/Users/ericlima/tub/tracker/Sportcomplex_hallcd_71125/flying_1/rosbag_20251107_135705"

    db_path = Path(rosbag_path) / "rosbag_20251107_135705_0.db3"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Get topic IDs
    cursor.execute("SELECT id, name FROM topics")
    topics = {name: topic_id for topic_id, name in cursor.fetchall()}

    print("Available topics:")
    for name, topic_id in topics.items():
        print(f"  {name}: {topic_id}")

    aspnpvt_topic_id = topics.get('/kiss/aspnpvt')

    if aspnpvt_topic_id is None:
        print("\nError: /kiss/aspnpvt topic not found")
        return

    # Read first message
    cursor.execute("SELECT timestamp, data FROM messages WHERE topic_id = ? LIMIT 1", (aspnpvt_topic_id,))
    timestamp, data = cursor.fetchone()

    print(f"\n=== First ASPN PVT Message ===")
    print(f"Timestamp: {timestamp}")
    print(f"Data length: {len(data)} bytes")
    print(f"First 200 bytes (hex): {data[:200].hex()}")

    # Manual parsing
    offset = 0

    # CDR header (4 bytes)
    print(f"\n[Offset {offset}] CDR header (4 bytes)")
    cdr_header = struct.unpack_from('<I', data, offset)[0]
    print(f"  CDR header: 0x{cdr_header:08x}")
    offset += 4

    # std_msgs/Header
    print(f"\n[Offset {offset}] std_msgs/Header")
    sec, nanosec = struct.unpack_from('<II', data, offset)
    print(f"  sec: {sec}, nanosec: {nanosec}")
    offset += 8

    # string frame_id
    frame_id_length = struct.unpack_from('<I', data, offset)[0]
    print(f"  frame_id length: {frame_id_length}")
    offset += 4

    if frame_id_length > 0:
        frame_id = data[offset:offset+frame_id_length].decode('utf-8')
        print(f"  frame_id: '{frame_id}'")
        offset += frame_id_length
        # CDR alignment for strings
        padding = (4 - frame_id_length % 4) % 4
        print(f"  padding: {padding} bytes")
        offset += padding

    # aspn_msgs/ASPNHeader
    print(f"\n[Offset {offset}] aspn_msgs/ASPNHeader")
    vendor_id, device_id, context_id, sequence_id = struct.unpack_from('<IIII', data, offset)
    print(f"  vendor_id: {vendor_id}, device_id: {device_id}")
    print(f"  context_id: {context_id}, sequence_id: {sequence_id}")
    offset += 16

    # TypeTimestamp time_of_validity (uint64 elapsed_nsec)
    print(f"\n[Offset {offset}] TypeTimestamp time_of_validity")
    time_nsec = struct.unpack_from('<Q', data, offset)[0]
    print(f"  elapsed_nsec: {time_nsec}")
    offset += 8

    # uint8 reference_frame
    print(f"\n[Offset {offset}] reference_frame (uint8)")
    reference_frame = struct.unpack_from('<B', data, offset)[0]
    print(f"  reference_frame: {reference_frame}")
    offset += 1
    # CDR alignment to 8 bytes for next float64
    padding = (8 - offset % 8) % 8
    print(f"  padding to align: {padding} bytes")
    offset += padding

    # Position: float64 p1, p2, p3
    print(f"\n[Offset {offset}] Position (3x float64)")
    p1, p2, p3 = struct.unpack_from('<ddd', data, offset)
    print(f"  p1: {p1}, p2: {p2}, p3: {p3}")
    offset += 24

    # Velocity: float64 v1, v2, v3
    print(f"\n[Offset {offset}] Velocity (3x float64)")
    v1, v2, v3 = struct.unpack_from('<ddd', data, offset)
    print(f"  v1: {v1}, v2: {v2}, v3: {v3}")
    offset += 24

    # Quaternion: float64[4]
    print(f"\n[Offset {offset}] Quaternion (4x float64)")
    qw, qx, qy, qz = struct.unpack_from('<dddd', data, offset)
    print(f"  w: {qw}, x: {qx}, y: {qy}, z: {qz}")
    offset += 32

    print(f"\nTotal offset used: {offset} bytes")

    conn.close()

if __name__ == "__main__":
    debug_aspn_message()
