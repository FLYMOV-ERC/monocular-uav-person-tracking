# GPS Projection System

## Overview

This system projects GPS ground truth positions onto video frames using drone pose and camera calibration. It enables visual validation of tracking results by overlaying actual GPS positions of people onto the camera footage.

## Components

### 1. `gps_projector.py`
Main module for GPS projection with the following features:
- Load GPS tracks from CSV files
- Convert GPS (lat/lon) to local ENU coordinates
- Project 3D GPS positions to image pixels using camera parameters
- Draw GPS markers, trails, and comparison visualizations

### 2. `test_gps_projection.py`
Testing script for GPS projection:
- Test projection on single frames
- Generate GPS trail videos
- Interactive frame-by-frame navigation
- Compare with reference points (tatami, tables, windows)

## Mathematical Pipeline

```
GPS (Lat, Lon) → Local ENU (x, y, z) → Camera Optical → Image Pixels
```

1. **GPS to Local ENU**: Convert latitude/longitude to local East-North-Up coordinates
2. **World to Optical**: Transform using drone pose (position + rotation)
3. **Optical to Pixels**: Project using camera intrinsics and distortion model

### Projection Formula

```python
# 1. Get transformation from drone pose
R_world2opt, t_world2opt = compute_world2opt_transform(drone_position, drone_rotation)

# 2. Convert rotation matrix to vector for cv2
R_vec, _ = cv2.Rodrigues(R_world2opt)

# 3. Project 3D point to pixels
projected, _ = cv2.projectPoints(
    point_3d,        # GPS position in world coordinates [x, y, z]
    R_vec,           # Rotation vector
    t_world2opt,     # Translation vector
    K,               # Camera intrinsic matrix
    dist_coeffs      # Distortion coefficients
)
```

## Usage

### Basic GPS Projection Test

```bash
# Test on specific frame
python3 src/tracker/test_gps_projection.py --frame 500 --drone blue

# With reference points (tatami corners)
python3 src/tracker/test_gps_projection.py --frame 500 --show-reference-points

# Interactive mode (step through frames)
python3 src/tracker/test_gps_projection.py --interactive --frame 100
```

### Generate GPS Trail Video

```bash
# Create video with GPS trail
python3 src/tracker/test_gps_projection.py --test-trail --trail-start 0 --trail-frames 200
```

### Integration with Tracking

To add GPS visualization to tracking output:

```python
from gps_projector import GPSProjector

# Initialize projector
projector = GPSProjector(params)
projector.load_gps_track('leon')

# In frame processing loop:
gps_pos = projector.get_gps_at_frame('leon', frame_timestamp)
if gps_pos and not np.isnan(gps_pos['x']):
    # Project to pixel
    pixel = projector.project_gps_to_pixel(
        [gps_pos['x'], gps_pos['y']],
        R_world2opt, t_world2opt
    )

    # Draw on frame
    if pixel:
        projector.draw_gps_marker(frame, pixel[0], pixel[1],
                                  "GPS", (0, 255, 0),
                                  accuracy=gps_pos['h_accuracy'])
```

## Visualization Features

### GPS Marker
- Green cross marker at GPS position
- Label with person name
- Accuracy circle showing GPS uncertainty (2.5-10m typical)

### GPS Trail
- Shows path history (last 50 frames)
- Fading effect for older points
- Color-coded by person

### GPS vs Tracking Comparison
- GPS position in green
- Tracking position in blue
- Yellow line connecting them
- Distance in pixels displayed

## Data Requirements

1. **GPS Data**: `data/multi-view-dataset/gps_recordings_persons/Track_leon/Location.csv`
   - Format: Time(s), Latitude(°), Longitude(°), Height(m), Velocity(m/s), Accuracy(m)
   - Sampling: ~1 Hz

2. **Video**: Camera stream with metadata.jsonl timestamps
   - Frame rate: 20 FPS
   - Timestamps: UTC nanoseconds

3. **Drone Telemetry**: ULG file with position and attitude
   - Topics: vehicle_local_position, vehicle_attitude
   - Coordinate system: ENU after conversion

## Coordinate Systems

- **GPS**: WGS84 latitude/longitude
- **Local**: ENU (East-North-Up) with origin at first GPS point
- **Drone**: Body frame (x-forward, y-right, z-down)
- **Camera**: Optical frame (z-forward, x-right, y-down)
- **Image**: Pixels (u-right, v-down)

## Important Notes

1. **GPS Accuracy**: Smartphone GPS has 2.5-10m horizontal accuracy
2. **Time Sync**: GPS and video timestamps must be aligned (UTC)
3. **Height Assumption**: GPS positions projected at ground level (z = -0.56m)
4. **Blue Drone**: Camera mounted upside down, requires 180° rotation
5. **Interpolation**: GPS at 1Hz interpolated to match 20 FPS video

## Troubleshooting

### GPS Not Visible
- Check if GPS timestamp falls within video time range
- Verify time synchronization between GPS and video
- Ensure GPS has valid (non-NaN) coordinates

### Projection Off Target
- Verify camera calibration parameters
- Check drone pose interpolation
- Confirm coordinate system conversions (NED→ENU)
- Validate reference point (first GPS position as origin)

### Large Errors
- GPS accuracy limitations (2.5-10m)
- Time synchronization issues (use optical sync)
- Camera latency compensation (50ms default)
- Height assumption (person height vs ground level)

## Example Output

When running the test script, you'll see:

```
============================================================
GPS PROJECTION TEST - Frame 500 - BLUE Drone
============================================================

1. Initializing GPS projector...
2. Loading GPS data...
   ✓ Loaded 324 GPS points for leon
3. Loading ULG poses...
   ✓ Loaded 60981 poses
4. Loading frame timestamps...
   ✓ Loaded 2971 timestamps
5. Loading frame 500 from video...
   ✓ Applied 180° rotation (blue drone)
6. Computing drone pose and transformations...
   Drone position: [1.23, 0.45, 12.34]
7. Getting GPS position...
   GPS position: [10.23, 5.67] meters
   GPS accuracy: 3.5 meters
   ✓ Projected to pixel: (456, 234)
```

## Future Improvements

1. **Multi-Person Support**: Project GPS for both Leon and Mats
2. **3D Visualization**: Show GPS altitude variation
3. **Automatic Association**: Match GPS tracks with detected persons
4. **Confidence Visualization**: Show GPS uncertainty as heatmap
5. **Trajectory Smoothing**: Apply Kalman filter to GPS data