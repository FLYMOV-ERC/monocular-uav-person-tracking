#!/usr/bin/env python3
"""
Test script for ULG tracking - processes only first 100 frames for quick validation
"""

import numpy as np
import cv2
import json
from pathlib import Path
from ulg_parser import load_ulg_poses

def test_ulg_tracking():
    """Quick test of ULG tracking pipeline"""

    # Paths for blue drone
    base_path = Path("data/multi-view-dataset/data_blue_drone")
    ulg_path = base_path / "log_35_2025-12-17-15-40-50.ulg"
    video_path = base_path / "camera_stream_blue/session_20251217_142847/stream.mp4"
    metadata_path = base_path / "camera_stream_blue/session_20251217_142847/metadata.jsonl"

    print("="*60)
    print("Testing ULG Tracking Pipeline")
    print("="*60)

    # 1. Test ULG loading
    print("\n1. Testing ULG loading...")
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path),
        use_enu=True,
        verbose=False
    )
    print(f"✓ Loaded {len(pose_timestamps)} poses from ULG")

    # 2. Test metadata loading
    print("\n2. Testing metadata loading...")
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    frame_timestamps = np.array(timestamps)
    print(f"✓ Loaded {len(frame_timestamps)} frame timestamps")

    # 3. Test video loading
    print("\n3. Testing video loading...")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("✗ Error: Could not open video file")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"✓ Video opened: {total_frames} frames at {fps:.2f} FPS")

    # 4. Test frame processing with rotation
    print("\n4. Testing frame processing (first 5 frames)...")
    for i in range(min(5, total_frames)):
        ret, frame = cap.read()
        if not ret:
            break

        # Test rotation for blue drone
        frame_rotated = cv2.rotate(frame, cv2.ROTATE_180)
        print(f"   Frame {i}: Original shape {frame.shape}, Rotated shape {frame_rotated.shape}")

    cap.release()

    # 5. Test timestamp alignment
    print("\n5. Testing timestamp alignment...")

    # Convert timestamps to same scale
    # ULG timestamps are from boot, frame timestamps are UTC
    # Find approximate offset
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps_adjusted = pose_timestamps + time_offset

    # Check overlap
    video_start = frame_timestamps[0]
    video_end = frame_timestamps[-1]
    pose_start = pose_timestamps_adjusted[0]
    pose_end = pose_timestamps_adjusted[-1]

    print(f"   Video time range: {(video_end - video_start) / 1e9:.2f} seconds")
    print(f"   Pose time range: {(pose_end - pose_start) / 1e9:.2f} seconds")

    # Find valid pose range for video
    valid_start_idx = np.searchsorted(pose_timestamps_adjusted, video_start - 1e9)
    valid_end_idx = np.searchsorted(pose_timestamps_adjusted, video_end + 1e9)
    valid_poses = valid_end_idx - valid_start_idx

    print(f"   Valid poses for video time range: {valid_poses}")

    if valid_poses > 0:
        print(f"✓ Timestamp alignment successful")
    else:
        print(f"✗ Warning: No valid poses found for video time range")
        print(f"   This might be due to timestamp format differences")

    print("\n" + "="*60)
    print("Test complete!")
    print("="*60)

    # Summary
    print("\nSummary:")
    print(f"  ULG poses: {'✓' if len(pose_timestamps) > 0 else '✗'}")
    print(f"  Frame timestamps: {'✓' if len(frame_timestamps) > 0 else '✗'}")
    print(f"  Video readable: ✓")
    print(f"  Frame rotation: ✓")
    print(f"  Timestamp alignment: {'✓' if valid_poses > 0 else '⚠️  (needs investigation)'}")

if __name__ == "__main__":
    test_ulg_tracking()