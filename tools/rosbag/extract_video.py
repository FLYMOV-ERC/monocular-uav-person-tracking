#!/usr/bin/env python3
"""Extract an MP4 from the image messages of a ROS 2 bag, without ROS.

Completes the no-ROS story: with this and ``extract_telemetry.py``, a reader
handed only a rosbag can reconstruct both inputs the tracker needs -- the video
and ``telemetry_sync.json``.

The repository ships no rosbag of its own (the recordings are TU Berlin flight
data and are not redistributed); only the bags' ``metadata.yaml`` manifests are
included, under ``data/rosbag_metadata/``, to document what the campaign
recorded.
"""

import sqlite3
import numpy as np
import cv2
import json
import struct
import os
from pathlib import Path
import argparse
from typing import Optional, List, Tuple
import sys

# rosbag_sqlite.py sits next to this file; make that work whether the script is
# run from the repository root or from inside tools/rosbag/.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rosbag_sqlite import RosbagSQLiteProcessor  # noqa: E402


def extract_video_from_rosbag(rosbag_path: str, output_path: str,
                             fps: float = 20.0,
                             topic: str = '/camera/image',
                             max_frames: Optional[int] = None) -> bool:
    """
    Extract video from rosbag image messages

    Args:
        rosbag_path: Path to rosbag directory or .db3 file
        output_path: Output video file path
        fps: Frames per second for output video
        topic: Image topic to extract
        max_frames: Maximum number of frames to extract (None for all)

    Returns:
        True if successful
    """
    print(f"Extracting video from: {rosbag_path}")
    print(f"Output video: {output_path}")

    # Initialize processor
    processor = RosbagSQLiteProcessor(rosbag_path)

    # Get available topics
    topics = processor.get_topics()
    print(f"\nAvailable topics in rosbag:")
    for topic_name, msg_type, count in topics:
        print(f"  {topic_name}: {msg_type} ({count} messages)")

    # Find image topic
    image_topic = None
    for topic_name, msg_type, count in topics:
        if 'Image' in msg_type or 'CompressedImage' in msg_type:
            image_topic = topic_name
            print(f"\nUsing image topic: {image_topic}")
            break

    if not image_topic:
        print("Error: No image topic found in rosbag")
        return False

    # Get all image messages
    print(f"\nReading messages from topic: {image_topic}")
    messages = processor.get_messages(image_topic)

    if not messages:
        print("Error: No messages found in topic")
        return False

    print(f"Found {len(messages)} image messages")

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None

    frames_written = 0
    width, height = None, None

    for i, (timestamp, data) in enumerate(messages):
        if max_frames and frames_written >= max_frames:
            break

        # Decode image
        try:
            # Try to decode as compressed image first
            if 'CompressedImage' in image_topic or b'JFIF' in data[:20]:
                # JPEG compressed
                nparr = np.frombuffer(data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                # Try raw image format
                # Parse raw image message (simplified - actual format may vary)
                # This assumes standard Image message with header
                # Skip header bytes and get to image data
                # Format: header (variable) + height (4) + width (4) + encoding (variable) + data

                # Simple approach - try to find image dimensions
                if len(data) > 1920*1080*3:  # Likely contains raw image
                    # Assume 1920x1080 RGB8
                    w, h = 1920, 1080
                    img_start = len(data) - (w * h * 3)
                    img_data = data[img_start:]
                    frame = np.frombuffer(img_data, dtype=np.uint8).reshape(h, w, 3)
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                else:
                    continue

            if frame is None:
                continue

            # Initialize video writer on first frame
            if out is None:
                height, width = frame.shape[:2]
                print(f"\nVideo dimensions: {width}x{height}")
                print(f"Output FPS: {fps}")

                # Ensure output directory exists
                output_dir = Path(output_path).parent
                output_dir.mkdir(parents=True, exist_ok=True)

                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if not out.isOpened():
                    print(f"Error: Could not open video writer for {output_path}")
                    return False

            # Write frame
            out.write(frame)
            frames_written += 1

            if frames_written % 100 == 0:
                print(f"Processed {frames_written} frames...")

        except Exception as e:
            print(f"Warning: Could not decode frame {i}: {e}")
            continue

    if out:
        out.release()
        print(f"\nVideo saved: {output_path}")
        print(f"Total frames written: {frames_written}")
        print(f"Duration: {frames_written/fps:.2f} seconds")
        return True
    else:
        print("Error: No frames could be extracted")
        return False


def extract_video_direct(rosbag_path: str, output_path: str, fps: float = 20.0) -> bool:
    """
    Direct extraction using database queries
    Faster method for large rosbags
    """
    print(f"Direct extraction from: {rosbag_path}")

    # Find the .db3 file
    if os.path.isdir(rosbag_path):
        db_path = Path(rosbag_path) / f"{Path(rosbag_path).name}_0.db3"
        if not db_path.exists():
            # Try to find any .db3 file
            db_files = list(Path(rosbag_path).glob("*.db3"))
            if db_files:
                db_path = db_files[0]
            else:
                print(f"Error: No .db3 file found in {rosbag_path}")
                return False
    else:
        db_path = Path(rosbag_path)

    if not db_path.exists():
        print(f"Error: Database file not found: {db_path}")
        return False

    print(f"Using database: {db_path}")

    # Connect to database
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Find image topic
    cursor.execute("""
        SELECT DISTINCT topics.name, topics.type
        FROM topics
        WHERE topics.type LIKE '%Image%'
    """)

    image_topics = cursor.fetchall()
    if not image_topics:
        print("Error: No image topics found")
        conn.close()
        return False

    image_topic = image_topics[0][0]
    print(f"Using topic: {image_topic}")

    # Get topic ID
    cursor.execute("SELECT id FROM topics WHERE name = ?", (image_topic,))
    topic_id = cursor.fetchone()[0]

    # Get messages
    cursor.execute("""
        SELECT timestamp, data
        FROM messages
        WHERE topic_id = ?
        ORDER BY timestamp
    """, (topic_id,))

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None
    frames_written = 0

    # Ensure output directory exists
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Processing frames...")

    for timestamp, data in cursor:
        try:
            # Skip CDR header and get to actual image data
            # ROS2 messages have CDR serialization header
            # Look for JPEG start marker
            jpeg_start = data.find(b'\xff\xd8\xff')
            if jpeg_start == -1:
                continue

            # Extract JPEG data from the message
            image_data = data[jpeg_start:]

            # Decode compressed image
            nparr = np.frombuffer(image_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                continue

            # Initialize writer on first frame
            if out is None:
                height, width = frame.shape[:2]
                print(f"Video dimensions: {width}x{height} @ {fps} fps")
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                if not out.isOpened():
                    print(f"Error: Could not open video writer")
                    conn.close()
                    return False

            # Write frame
            out.write(frame)
            frames_written += 1

            if frames_written % 100 == 0:
                print(f"  Processed {frames_written} frames...")

        except Exception as e:
            continue

    conn.close()

    if out:
        out.release()
        print(f"\nSuccess! Video saved to: {output_path}")
        print(f"  Total frames: {frames_written}")
        print(f"  Duration: {frames_written/fps:.2f} seconds")
        return True
    else:
        print("Error: No frames extracted")
        return False


def main():
    parser = argparse.ArgumentParser(description='Extract video from ROS2 bag')
    parser.add_argument('--rosbag', type=str, required=True,
                       help='Path to rosbag directory or .db3 file')
    parser.add_argument('--output', type=str, default='extracted_video.mp4',
                       help='Output video file path')
    parser.add_argument('--fps', type=float, default=20.0,
                       help='Output video FPS')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Maximum frames to extract')
    parser.add_argument('--direct', action='store_true',
                       help='Use direct database extraction (faster)')

    args = parser.parse_args()

    if args.direct:
        success = extract_video_direct(args.rosbag, args.output, args.fps)
    else:
        success = extract_video_from_rosbag(
            args.rosbag, args.output, args.fps,
            max_frames=args.max_frames
        )

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()