#!/usr/bin/env python3
"""
Visualize frames from both drones to understand the data
Saves sample frames for inspection
"""

import cv2
from pathlib import Path
import os

def visualize_drone_frames(drone_name, video_path, rotate_180=False, num_frames=5):
    """Extract and save sample frames from a drone video"""

    print(f"\nProcessing {drone_name} drone:")
    print(f"  Video: {video_path}")
    print(f"  Rotate 180°: {rotate_180}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ✗ Error: Could not open video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"  Video info: {total_frames} frames, {width}x{height}, {fps:.2f} FPS")

    # Create output directory
    output_dir = Path("output") / f"sample_frames_{drone_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract frames at intervals
    frame_interval = total_frames // (num_frames + 1)

    frames_saved = 0
    for i in range(num_frames):
        frame_idx = (i + 1) * frame_interval

        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            print(f"  ✗ Could not read frame {frame_idx}")
            continue

        # Save original frame
        original_path = output_dir / f"frame_{frame_idx:04d}_original.jpg"
        cv2.imwrite(str(original_path), frame)

        # Apply rotation if needed
        if rotate_180:
            frame_rotated = cv2.rotate(frame, cv2.ROTATE_180)
            rotated_path = output_dir / f"frame_{frame_idx:04d}_rotated.jpg"
            cv2.imwrite(str(rotated_path), frame_rotated)

            # Create comparison image
            comparison = cv2.hconcat([frame, frame_rotated])
            # Add labels
            cv2.putText(comparison, "Original", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(comparison, "Rotated 180", (width + 10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            comparison_path = output_dir / f"frame_{frame_idx:04d}_comparison.jpg"
            cv2.imwrite(str(comparison_path), comparison)
            print(f"  ✓ Saved frame {frame_idx} (original + rotated + comparison)")
        else:
            print(f"  ✓ Saved frame {frame_idx} (original only)")

        frames_saved += 1

    cap.release()
    print(f"  ✓ Total frames saved: {frames_saved} in {output_dir}")

def main():
    """Main function to visualize frames from both drones"""

    print("="*60)
    print("Frame Visualization for Multi-View Dataset")
    print("="*60)

    base_path = Path("data/multi-view-dataset")

    # Blue drone configuration
    blue_video = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
    if blue_video.exists():
        visualize_drone_frames("blue", blue_video, rotate_180=True, num_frames=5)
    else:
        print(f"✗ Blue drone video not found: {blue_video}")

    # White drone configuration
    white_video = base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/stream.mp4"
    if white_video.exists():
        visualize_drone_frames("white", white_video, rotate_180=False, num_frames=5)
    else:
        print(f"✗ White drone video not found: {white_video}")

    print("\n" + "="*60)
    print("Visualization complete!")
    print("Check the output/sample_frames_* directories for results")
    print("="*60)

if __name__ == "__main__":
    main()