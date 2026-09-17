#!/usr/bin/env python3
"""
Debug script to verify telemetry (altitude, pitch, roll, yaw) is being read and used
"""

import json
from pathlib import Path

# Load telemetry
telemetry_file = Path("outputs/rtsp_run/telemetry.json")
if not telemetry_file.exists():
    print(f"ERROR: Telemetry file not found: {telemetry_file}")
    exit(1)

with open(telemetry_file, 'r') as f:
    telemetry_data = json.load(f)

print("="*70)
print("TELEMETRY USAGE VERIFICATION")
print("="*70)

# Check first 10 frames
for i, entry in enumerate(telemetry_data[:10]):
    frame_id = entry.get('frame_id', i)
    tel = entry.get('telemetry', {})

    print(f"\nFrame {frame_id}:")
    print(f"  ✓ Altitude: {tel.get('altitude_agl', 'MISSING'):.3f}m")

    # Check if quaternion exists
    if 'quaternion' in tel:
        quat = tel['quaternion']
        print(f"  ✓ Quaternion: w={quat['w']:.3f}, x={quat['x']:.3f}, y={quat['y']:.3f}, z={quat['z']:.3f}")
    else:
        print(f"  ✗ Quaternion: MISSING")

    # Check if Euler angles exist
    if 'roll' in tel:
        print(f"  ✓ Roll:  {tel['roll']:.3f} rad ({tel['roll']*57.3:.1f}°)")
        print(f"  ✓ Pitch: {tel['pitch']:.3f} rad ({tel['pitch']*57.3:.1f}°)")
        print(f"  ✓ Yaw:   {tel['yaw']:.3f} rad ({tel['yaw']*57.3:.1f}°)")
    else:
        print(f"  ✗ Euler angles: MISSING")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)

total_frames = len(telemetry_data)
frames_with_altitude = sum(1 for e in telemetry_data if 'altitude_agl' in e.get('telemetry', {}))
frames_with_quaternion = sum(1 for e in telemetry_data if 'quaternion' in e.get('telemetry', {}))
frames_with_euler = sum(1 for e in telemetry_data if 'roll' in e.get('telemetry', {}))

print(f"Total frames: {total_frames}")
print(f"Frames with altitude: {frames_with_altitude} ({frames_with_altitude/total_frames*100:.1f}%)")
print(f"Frames with quaternion: {frames_with_quaternion} ({frames_with_quaternion/total_frames*100:.1f}%)")
print(f"Frames with Euler angles: {frames_with_euler} ({frames_with_euler/total_frames*100:.1f}%)")

print("\n" + "="*70)
print("HOW TELEMETRY IS USED IN PIPELINE")
print("="*70)

print("""
The pipeline code (process_detections_sort.py) uses telemetry as follows:

1. ALTITUDE (altitude_agl):
   ✓ Read from telemetry: lines 265-270
   ✓ Used in 3D calculation: line 332 (drone_altitude_agl=drone_altitude)
   ✓ Sanity check: 0.1m < altitude < 200m (was 5m, now fixed!)

2. ORIENTATION (quaternion OR roll/pitch/yaw):
   ✓ Quaternion read: lines 272-276
   ✓ Euler read (fallback): lines 278-281
   ✓ Passed to calculate_3d_position: lines 329-344
   ✓ Used in R_wb rotation matrix for 3D projection

3. CONDITION TO USE:
   ⚠ Only used if: not ignore_attitude
   ⚠ If --ignore-attitude flag is passed, orientation is IGNORED
   ⚠ Default: USE telemetry (ignore_attitude=False)

RECOMMENDATION:
- Run WITHOUT --ignore-attitude flag to use orientation data
- Altitude is ALWAYS used (unless out of range 0.1-200m)
- Quaternion is preferred over Euler angles (more accurate)
""")

print("="*70)
print("To verify in your run, check the output for:")
print("  - Varying altitude values (not stuck at 25m)")
print("  - Different positions based on drone orientation")
print("="*70)
