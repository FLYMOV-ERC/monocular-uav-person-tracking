#!/usr/bin/env python3
"""
Test to demonstrate the attitude problem
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src/core"))
from position_3d_homography import HomographyCalculator, DroneAttitude

def test_attitude_sensitivity():
    """Test how sensitive position is to attitude changes"""

    calc = HomographyCalculator()

    # Bbox from frame 860 (approximately)
    bbox = (711.0, 188.5, 791.4, 409.5)
    altitude = 25.0

    print("="*80)
    print("TESTING ATTITUDE SENSITIVITY")
    print("="*80)
    print(f"\nBbox: {bbox}")
    print(f"Altitude: {altitude}m")

    # Test 1: Level flight (no attitude)
    print(f"\n{'='*80}")
    print("TEST 1: LEVEL FLIGHT (roll=0, pitch=0, yaw=0)")
    print("="*80)
    person_level = calc.calculate_3d_position(bbox, altitude)
    print(f"Position: East={person_level.x_east:.2f}m, North={person_level.y_north:.2f}m")
    print(f"Distance: {person_level.horizontal_distance:.2f}m")

    # Test 2: Frame 860 attitude
    print(f"\n{'='*80}")
    print("TEST 2: FRAME 860 ATTITUDE")
    print("="*80)
    roll_860 = 2.9091401012104585
    pitch_860 = -0.285695539585883
    yaw_860 = -2.9513638390452326

    print(f"Roll:  {roll_860:.4f} rad = {np.degrees(roll_860):.1f}°")
    print(f"Pitch: {pitch_860:.4f} rad = {np.degrees(pitch_860):.1f}°")
    print(f"Yaw:   {yaw_860:.4f} rad = {np.degrees(yaw_860):.1f}°")
    print()

    attitude_860 = DroneAttitude(roll=roll_860, pitch=pitch_860, yaw=yaw_860)
    person_860 = calc.calculate_3d_position(bbox, altitude, attitude=attitude_860)
    print(f"Position: East={person_860.x_east:.2f}m, North={person_860.y_north:.2f}m")
    print(f"Distance: {person_860.horizontal_distance:.2f}m")

    # Test 3: Frame 861 attitude with slightly different bbox
    print(f"\n{'='*80}")
    print("TEST 3: FRAME 861 ATTITUDE")
    print("="*80)
    bbox_861 = (716.2, 186.9, 806.4, 407.9)  # Similar bbox
    roll_861 = 2.275142475326007
    pitch_861 = -0.194230067517732
    yaw_861 = -2.6775302223582322

    print(f"Bbox: {bbox_861} (very similar to frame 860!)")
    print(f"Roll:  {roll_861:.4f} rad = {np.degrees(roll_861):.1f}°")
    print(f"Pitch: {pitch_861:.4f} rad = {np.degrees(pitch_861):.1f}°")
    print(f"Yaw:   {yaw_861:.4f} rad = {np.degrees(yaw_861):.1f}°")
    print()

    attitude_861 = DroneAttitude(roll=roll_861, pitch=pitch_861, yaw=yaw_861)
    person_861 = calc.calculate_3d_position(bbox_861, altitude, attitude=attitude_861)
    print(f"Position: East={person_861.x_east:.2f}m, North={person_861.y_north:.2f}m")
    print(f"Distance: {person_861.horizontal_distance:.2f}m")

    # Test 4: Small attitude changes
    print(f"\n{'='*80}")
    print("TEST 4: SMALL ATTITUDE (realistic drone flight)")
    print("="*80)
    roll_small = 0.1  # ~6°
    pitch_small = -0.174533  # -10° (camera mount angle)
    yaw_small = 0.5  # ~29°

    print(f"Roll:  {roll_small:.4f} rad = {np.degrees(roll_small):.1f}°")
    print(f"Pitch: {pitch_small:.4f} rad = {np.degrees(pitch_small):.1f}°")
    print(f"Yaw:   {yaw_small:.4f} rad = {np.degrees(yaw_small):.1f}°")
    print()

    attitude_small = DroneAttitude(roll=roll_small, pitch=pitch_small, yaw=yaw_small)
    person_small = calc.calculate_3d_position(bbox, altitude, attitude=attitude_small)
    print(f"Position: East={person_small.x_east:.2f}m, North={person_small.y_north:.2f}m")
    print(f"Distance: {person_small.horizontal_distance:.2f}m")

    # Analysis
    print(f"\n{'='*80}")
    print("ANALYSIS")
    print("="*80)

    diff_x = abs(person_860.x_east - person_861.x_east)
    diff_y = abs(person_860.y_north - person_861.y_north)

    print(f"\nDifference between frames 860 and 861:")
    print(f"  ΔX (East): {diff_x:.2f}m")
    print(f"  ΔY (North): {diff_y:.2f}m")
    print(f"  Bbox change: <10 pixels")
    print()

    if diff_x > 100 or diff_y > 100:
        print("🔴 CRITICAL PROBLEM DETECTED!")
        print()
        print("The position changes by hundreds of meters with:")
        print("  - Minimal bbox change (<10 pixels)")
        print("  - Moderate attitude change")
        print()
        print("ROOT CAUSES:")
        print("  1. Roll/Pitch/Yaw values are VERY LARGE (>100°)")
        print("     → This suggests orientation is NOT in ENU world frame")
        print("     → Documentation says: 'relative to starting body frame'")
        print()
        print("  2. These large angles cause huge rotations that amplify")
        print("     small pixel differences into massive position changes")
        print()
        print("SOLUTIONS:")
        print("  A. Use level flight assumption (ignore attitude)")
        print("  B. Correct attitude to be relative to ENU (need initial orientation)")
        print("  C. Use IMU integration to track orientation properly")
        print()
        print("📌 RECOMMENDATION: Try running pipeline WITHOUT attitude first")
        print("   This will give you a baseline to see if detections work correctly")

    print(f"\nComparison with level flight:")
    print(f"  Level:   East={person_level.x_east:.2f}m, North={person_level.y_north:.2f}m")
    print(f"  Frame860: East={person_860.x_east:.2f}m, North={person_860.y_north:.2f}m")
    print(f"  Difference: {abs(person_level.x_east - person_860.x_east):.2f}m")

if __name__ == "__main__":
    test_attitude_sensitivity()
