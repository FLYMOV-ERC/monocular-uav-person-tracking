#!/usr/bin/env python3
"""
Debug script to analyze attitude values and their impact on homography
"""

import json
import numpy as np
from pathlib import Path
import sys

# Add src/core to path
sys.path.insert(0, str(Path(__file__).parent / "src/core"))
from position_3d_homography import HomographyCalculator, DroneAttitude

def analyze_attitude_impact():
    """Analyze how attitude changes affect position calculation"""

    # Load the detections JSON
    json_path = Path("outputs/test_corrections/detections_sort_3d.json")
    if not json_path.exists():
        print(f"Error: {json_path} not found")
        return

    with open(json_path, 'r') as f:
        frames = json.load(f)

    # Find frames 860 and 861
    frame_860 = None
    frame_861 = None

    for frame in frames:
        if frame['frame_id'] == 860:
            frame_860 = frame
        elif frame['frame_id'] == 861:
            frame_861 = frame

    if not frame_860 or not frame_861:
        print("Frames 860 and 861 not found")
        return

    print("="*70)
    print("ANALYZING ATTITUDE IMPACT ON POSITION CALCULATION")
    print("="*70)

    # Extract attitude for both frames
    att_860 = frame_860['drone_state']
    att_861 = frame_861['drone_state']

    print(f"\nFrame 860 attitude:")
    print(f"  Roll:  {att_860['roll']:.4f} rad = {np.degrees(att_860['roll']):.1f}°")
    print(f"  Pitch: {att_860['pitch']:.4f} rad = {np.degrees(att_860['pitch']):.1f}°")
    print(f"  Yaw:   {att_860['yaw']:.4f} rad = {np.degrees(att_860['yaw']):.1f}°")

    print(f"\nFrame 861 attitude:")
    print(f"  Roll:  {att_861['roll']:.4f} rad = {np.degrees(att_861['roll']):.1f}°")
    print(f"  Pitch: {att_861['pitch']:.4f} rad = {np.degrees(att_861['pitch']):.1f}°")
    print(f"  Yaw:   {att_861['yaw']:.4f} rad = {np.degrees(att_861['yaw']):.1f}°")

    # Get debug detections
    if 'debug' in frame_860 and 'post_3d_positions' in frame_860['debug']:
        pos_860 = frame_860['debug']['post_3d_positions'][0]
        bbox_860 = pos_860['bbox']
        print(f"\nFrame 860 detection:")
        print(f"  Bbox: {bbox_860}")
        print(f"  Position: x={pos_860['x']:.2f}, y={pos_860['y']:.2f}, dist={pos_860['distance']:.2f}")

    if 'debug' in frame_861 and 'post_3d_positions' in frame_861['debug']:
        pos_861 = frame_861['debug']['post_3d_positions'][0]
        bbox_861 = pos_861['bbox']
        print(f"\nFrame 861 detection:")
        print(f"  Bbox: {bbox_861}")
        print(f"  Position: x={pos_861['x']:.2f}, y={pos_861['y']:.2f}, dist={pos_861['distance']:.2f}")

    # Now recalculate with NO attitude (level flight)
    print(f"\n{'='*70}")
    print("TESTING WITH LEVEL FLIGHT (NO ATTITUDE)")
    print("="*70)

    calc = HomographyCalculator()

    # Calculate position for frame 860 bbox with level flight
    bbox_860_tuple = tuple(bbox_860)
    altitude = att_860['altitude_agl']

    print(f"\nRecalculating frame 860 with LEVEL FLIGHT:")
    person_level = calc.calculate_3d_position(bbox_860_tuple, altitude)
    print(f"  Position: x={person_level.x_east:.2f}, y={person_level.y_north:.2f}, dist={person_level.horizontal_distance:.2f}")

    # Calculate with actual attitude
    print(f"\nRecalculating frame 860 with ACTUAL ATTITUDE:")
    attitude_860 = DroneAttitude(
        roll=att_860['roll'],
        pitch=att_860['pitch'],
        yaw=att_860['yaw']
    )
    person_att = calc.calculate_3d_position(bbox_860_tuple, altitude, attitude=attitude_860)
    print(f"  Position: x={person_att.x_east:.2f}, y={person_att.y_north:.2f}, dist={person_att.horizontal_distance:.2f}")

    # Same for frame 861
    bbox_861_tuple = tuple(bbox_861)
    altitude = att_861['altitude_agl']

    print(f"\nRecalculating frame 861 with LEVEL FLIGHT:")
    person_level_861 = calc.calculate_3d_position(bbox_861_tuple, altitude)
    print(f"  Position: x={person_level_861.x_east:.2f}, y={person_level_861.y_north:.2f}, dist={person_level_861.horizontal_distance:.2f}")

    print(f"\nRecalculating frame 861 with ACTUAL ATTITUDE:")
    attitude_861 = DroneAttitude(
        roll=att_861['roll'],
        pitch=att_861['pitch'],
        yaw=att_861['yaw']
    )
    person_att_861 = calc.calculate_3d_position(bbox_861_tuple, altitude, attitude=attitude_861)
    print(f"  Position: x={person_att_861.x_east:.2f}, y={person_att_861.y_north:.2f}, dist={person_att_861.horizontal_distance:.2f}")

    print(f"\n{'='*70}")
    print("CONCLUSION:")
    print("="*70)
    print(f"Difference WITH attitude:    {abs(pos_860['x'] - pos_861['x']):.2f}m in X")
    print(f"Difference WITHOUT attitude: {abs(person_level.x_east - person_level_861.x_east):.2f}m in X")
    print()

    if abs(person_level.x_east - person_level_861.x_east) < 10:
        print("⚠️  PROBLEM IDENTIFIED: Attitude values cause huge variations!")
        print("    The orientation may be:")
        print("    1. Relative to starting body frame (not ENU)")
        print("    2. In wrong convention (FRD vs FLD)")
        print("    3. Incorrectly converted from quaternion")
        print()
        print("📌 RECOMMENDATION: Test pipeline WITHOUT attitude correction first")
    else:
        print("✓ Attitude is not the main cause of variation")

if __name__ == "__main__":
    analyze_attitude_impact()
