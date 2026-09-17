# ULG Multi-View Tracking System

## Overview

This system extends the existing object tracking pipeline to support the new multi-view dataset format that uses PX4 ULG files instead of ROS bags for telemetry data.

## New Components

### 1. `ulg_parser.py`
- **Purpose**: Extracts drone pose data (position & orientation) from PX4 ULG files
- **Key Features**:
  - Reads `vehicle_local_position` and `vehicle_attitude` topics from ULG
  - Converts NED (PX4 standard) to ENU (ROS standard) coordinate system
  - Compatible interface with existing rosbag parser functions
  - Handles timestamp interpolation for attitude data

### 2. `multi_target_tracking_ulg.py`
- **Purpose**: Main tracking script adapted for ULG data format
- **Key Features**:
  - Supports single or dual drone processing
  - Automatic 180° rotation for blue drone (camera mounted upside down)
  - Timestamp alignment between ULG and video frames
  - SORT-based multi-object tracking
  - 3D world position calculation

### 3. Test Scripts
- `test_ulg_tracking.py`: Validates ULG loading and timestamp alignment
- `quick_test_ulg.py`: Quick test with YOLO detection (50 frames)
- `visualize_frames.py`: Saves sample frames for visual inspection

## Usage

### Basic Single Drone Processing

```bash
# Process blue drone only
python3 src/tracker/multi_target_tracking_ulg.py --drone blue

# Process white drone only
python3 src/tracker/multi_target_tracking_ulg.py --drone white

# Process both drones (default)
python3 src/tracker/multi_target_tracking_ulg.py
```

### Skip Detection (Use Cached)

```bash
python3 src/tracker/multi_target_tracking_ulg.py --skip-detection
```

### Custom YOLO Model

```bash
python3 src/tracker/multi_target_tracking_ulg.py --model-path path/to/model.pt
```

## Dataset Structure

```
data/multi-view-dataset/
├── data_blue_drone/
│   ├── log_35_2025-12-17-15-40-50.ulg     # PX4 telemetry log
│   └── camera_stream_blue/
│       └── session_20251217_142847/
│           ├── frames/                     # Individual JPG frames
│           ├── metadata.jsonl              # Frame timestamps
│           └── stream.mp4                  # Video file
└── data_white_drone/
    ├── log_42_2025-12-17-15-34-42.ulg     # PX4 telemetry log
    └── camera_recordings_stream_white/
        └── session_20251217_142844/
            ├── frames/
            ├── metadata.jsonl
            └── stream.mp4
```

## Key Differences from ROS Bag Format

| Aspect | ROS Bag (Old) | ULG (New) |
|--------|---------------|-----------|
| File Format | SQLite (.db3) | Binary PX4 (.ulg) |
| Coordinate System | ENU | NED (converted to ENU) |
| Topics | `/kiss/aspnpvt` | `vehicle_local_position`, `vehicle_attitude` |
| Parser | Manual CDR parsing | pyulog library |
| Timestamp Format | Nanoseconds UTC | Microseconds from boot |

## Special Considerations

### Blue Drone Camera Rotation
The blue drone's camera is mounted upside down. The system automatically applies a 180° rotation to frames from the blue drone:

```python
if drone_config.get('rotate_180', False):
    frame = cv2.rotate(frame, cv2.ROTATE_180)
```

### Timestamp Alignment
ULG timestamps are from system boot, while video timestamps are UTC. The system automatically aligns them:

```python
time_offset = frame_timestamps[0] - pose_timestamps[0]
pose_timestamps_adjusted = pose_timestamps + time_offset
```

### Long ULG Files
The blue drone's ULG file contains ~6000 seconds of data (logging was set to "always"). The system automatically filters to the video time range.

## Testing

### 1. Test ULG Parser
```bash
python3 src/tracker/ulg_parser.py
```

### 2. Test Pipeline Components
```bash
python3 src/tracker/test_ulg_tracking.py
```

### 3. Quick Visual Test
```bash
python3 src/tracker/quick_test_ulg.py
```

### 4. Visualize Sample Frames
```bash
python3 src/tracker/visualize_frames.py
# Check output/sample_frames_* directories
```

## Output

- **Video Output**: `output/tracking_[drone_name]_drone.mp4`
- **Tracking Results**: `output/tracking_results_multi_view.npz`
- **Sample Frames**: `output/sample_frames_[drone_name]/`

## Troubleshooting

### No Detections
- Check if YOLO model is appropriate for the dataset
- Verify camera calibration parameters match the hardware
- Review sample frames in `output/sample_frames_*` directories
- Adjust confidence threshold in detection parameters

### Timestamp Mismatch
- Verify metadata.jsonl contains `server_capture_utc_ns` field
- Check ULG file has `vehicle_local_position` topic
- Review timestamp alignment in test output

### Memory Issues with Long ULG Files
- The system automatically filters poses to video time range
- Consider processing shorter segments if needed

## Dependencies

```bash
pip install pyulog numpy opencv-python ultralytics scipy matplotlib torch
```

## Future Improvements

1. **GPS Integration**: Add support for GPS tracks from people (currently not found in dataset)
2. **Multi-View Association**: Implement cross-camera track association
3. **Optical Sync**: Use takeoff detection for precise time synchronization
4. **Real-time Processing**: Optimize for streaming applications