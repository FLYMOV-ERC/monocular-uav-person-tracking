# Object Tracking System with Drone

Complete system for real-time object tracking using computer vision, integrating YOLO detection with Kalman filters for robust tracking. The system supports both single and multiple object tracking, with the capability to process videos from moving drones or stationary cameras.

## Features

- **Object detection**: Custom trained YOLO model
- **Multiple tracking methods**:
  - **SORT (Simple Online Realtime Tracking)**: Robust multi-object tracking
  - **EKF (Extended Kalman Filter)**: Tracking with velocity estimation and uncertainty
- **3D position calculation**: Calibrated transformation with camera intrinsic parameters
- **Multiple visualizations**:
  - Annotated video with color-coded trajectories by ID
  - Real-time velocity and position information
  - World reference points (tatami, windows, tables)

## Project Structure

```
src/tracker/
├── src/
│   ├── tracker/
│   │   ├── multi_target_tracking_sort.py      # Main multi-object tracking
│   │   ├── single_target_tracking.py          # Single-object tracking with drone
│   │   ├── single_target_tracking_stationary.py # Tracking with fixed camera
│   │   ├── sort_multi_tracker_implementation.py # SORT multi-tracker implementation
│   │   └── sort_tracker_implementation.py      # Basic SORT implementation
│   └── simulator/
│       ├── mot_simulator.py                    # Main MOT simulator
│       ├── yolo_simulator.py                   # YOLO detections simulator
│       ├── object_simulator.py                 # Object movement simulator
│       └── test_yolo_simulator.py              # Simulator tests
├── data/
│   ├── models/                                 # Trained YOLO models (*.pt)
│   └── Sportcomplex_hallcd_71125/             # Flight data
│       ├── flying_1/                           # Flight with movement
│       └── stationary/                         # Stationary camera
└── output/                                      # Generated videos and results
```

## Installation

### Dependencies

```bash
# Install Python dependencies
pip install numpy opencv-python ultralytics scipy matplotlib torch

# Or use virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate
pip install numpy opencv-python ultralytics scipy matplotlib torch
```

## Required Data

### 1. YOLO Model (*.pt)
Place your trained YOLO model in `data/models/`. Expected default model:
- `model_- 28 october 2025 11_48.pt`

**Note**: `.pt` files are ignored by git due to size.

### 2. Flight Data

Expected structure in `data/Sportcomplex_hallcd_71125/`:

```
flying_1/
├── recording/
│   ├── stream.mp4              # Flight video
│   └── metadata.jsonl          # Frame timestamps
└── rosbag_corrected/
    └── rosbag_corrected_0.db3  # Drone telemetry

stationary/
└── stationary_1person_22_2m/
    ├── frames/                 # Individual frames
    └── metadata.jsonl          # Timestamps
```

**Required ROS bag topics**:
- `/kiss/aspnpvt` - Drone position and orientation (ENU)

## Quick Start

### 1. Multi-Object Tracking (multi_target_tracking_sort.py)

**Run with real-time YOLO detection:**
```bash
python src/tracker/src/tracker/multi_target_tracking_sort.py
```

**Use pre-computed detections (faster):**
```bash
python src/tracker/src/tracker/multi_target_tracking_sort.py --skip-detection
```

**Specify custom detections file:**
```bash
python src/tracker/src/tracker/multi_target_tracking_sort.py \
  --skip-detection \
  --detections-file my_detections.npz
```

### 2. Single-Object Tracking with Drone (single_target_tracking.py)

```bash
# With YOLO detection
python src/tracker/src/tracker/single_target_tracking.py

# With saved detections
python src/tracker/src/tracker/single_target_tracking.py --skip-detection
```

### 3. Tracking with Stationary Camera (single_target_tracking_stationary.py)

```bash
python src/tracker/src/tracker/single_target_tracking_stationary.py
```

## Detailed Implementation

### Configuration Parameters

```python
def get_default_params():
    params = Params()
    params.sigma_acc = 3.0  # Acceleration noise (m/s²)
    params.sigma_cam = 3.0  # Camera measurement noise (pixels)
    params.object_height = 0.0  # Object height above ground
    params.origin_height_above_ground = 0.56  # ENU system offset

    # Camera intrinsic parameters (picam_gs)
    params.fx = 1592.257037
    params.fy = 1513.221924
    params.cx = 640.451350
    params.cy = 434.127426

    # Distortion coefficients (k1, k2, p1, p2, k3)
    params.dist_coeffs = np.array([-0.494101, 0.262606, 0.000923, -0.002056, 0.000000])
```

### Processing Pipeline

1. **Data Loading**
   - Frame timestamps (metadata.jsonl)
   - Drone poses from rosbag (position + quaternion in ENU)
   - YOLO model for detection

2. **Temporal Synchronization**
   - Drone pose interpolation for each frame
   - Camera latency compensation (50ms)
   - SLERP for quaternions, linear for positions

3. **Object Detection (YOLO)**
   ```python
   # Aggressive NMS parameters to avoid duplicates
   results = model(frame,
                  iou=0.25,      # Aggressive IoU threshold
                  conf=0.5,      # Minimum confidence
                  max_det=50)    # Maximum detections
   ```

4. **3D Transformation**
   - Pixel → 3D ray conversion
   - Ray-plane intersection at ground plane
   - Transformation to world coordinates (ENU)

5. **SORT Tracking**
   ```python
   sort_tracker = Sort(
       max_age=30,           # Frames without detection before deletion
       min_hits=3,           # Minimum detections to confirm track
       distance_threshold=4.0, # Maximum association distance (meters)
       dt=1.0/fps,          # Time interval
       sigma_acc=2.5,       # Acceleration noise
       sigma_pos=0.8        # Position noise
   )
   ```

### EKF Implementation

**System State:**
```python
state = [x, y, vx, vy]  # Position and velocity in world coordinates
```

**Motion Model (Predict):**
```python
def predict(self, dt):
    F = np.array([[1, 0, dt, 0],    # Constant velocity model
                  [0, 1, 0, dt],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]])
    self.state = F @ self.state
    self.covariance = F @ self.covariance @ F.T + Q
```

**Update:**
```python
def update(self, measurement, R_world2opt, t_world2opt):
    # Projection Jacobian
    H = compute_measurement_jacobian(state, camera_params)
    # Innovation
    innovation = measurement - predicted_measurement
    # Kalman gain
    K = P @ H.T @ inv(H @ P @ H.T + R)
    # Update
    state = state + K @ innovation
    P = (I - K @ H) @ P
```

### SORT Implementation

**Main Components:**

1. **KalmanBoxTracker**: Individual tracker with Kalman filter
2. **Hungarian Association**: Optimal detection-track matching
3. **Track Management**: Creation, update and removal

**Algorithm Flow:**
```python
def update(detections):
    # 1. Predict all tracks
    for tracker in trackers:
        tracker.predict()

    # 2. Associate detections-tracks
    matches = hungarian_algorithm(cost_matrix)

    # 3. Update matches
    for match in matches:
        trackers[match].update(detection)

    # 4. Create new tracks
    for unmatched_detection:
        create_new_tracker()

    # 5. Remove old tracks
    remove_old_tracks()
```

## Coordinate Systems

### Transformations

1. **Optical → Camera**: Axis rotation
2. **Camera → Body**: Pitch rotation (-10°) + translation (13.5cm forward, 9cm up)
3. **Body → World**: Drone pose (position + quaternion)
4. **Pixel → World**: Ray-plane intersection

### Reference Frames

- **Optical**: Z forward, X right, Y down
- **Camera**: X forward, Y right, Z down
- **Body**: FRD (Forward-Right-Down)
- **World**: ENU (East-North-Up)

### Camera Parameters

```python
Camera Hardware:
- Model: Raspberry Pi Camera Module (imx296 sensor)
- Type: Global Shutter
- Resolution: 1280x960

Camera Mounting:
- Offset: 13.5cm forward, 9cm up from drone body
- Orientation: 10° down from horizontal
- Pitch angle: -10° (negative = downward)
```

## Data Structures

### Detections Format (detections.npz)

```python
{
    'frame_indices': [0, 1, 2, ...],
    'detection_counts': [2, 3, 1, ...],
    'detections': [[u1,v1], [u2,v2], ...],  # Centers in pixels
    'bboxes': [[x1,y1,x2,y2], ...]          # Bounding boxes
}
```

### Multi-Track Results Format (tracking_results_multi.npz)

```python
{
    'track_ids': [1, 2, 3, ...],
    'trajectory_lengths': [100, 150, 80, ...],
    'positions': [[x1,y1,z1], [x2,y2,z2], ...]  # 3D positions in ENU
}
```

### Telemetry Format (rosbag)

- **Topic**: `/kiss/aspnpvt`
- **Message**: Position (x,y,z) + Quaternion (w,x,y,z) + Velocity
- **Frequency**: ~100Hz
- **Coordinate system**: ENU (East-North-Up)

## Simulators

### mot_simulator.py
Main simulator for testing MOT (Multi-Object Tracking) algorithms.
- Simulates multiple objects with realistic trajectories
- Generates ground truth for evaluation
- Adds noise and occlusions

### yolo_simulator.py
Simulates YOLO detections without neural network.
- Generates bounding boxes with noise
- Simulates false positives/negatives
- Useful for quick testing

### object_simulator.py
Simulates individual object movement.
- Models: linear, circular, random
- Based on real trajectories

## Tuning Parameters

### SORT Tracker
- `max_age`: Frames to maintain track without detection (30)
- `min_hits`: Minimum detections to confirm (3)
- `distance_threshold`: Maximum association distance (4m)

### EKF
- `sigma_acc`: Acceleration noise (3.0 m/s²)
- `sigma_cam`: Measurement noise (3.0 pixels)
- `covariance_init`: Initial uncertainty ([500, 500, 100, 100])

### YOLO
- `confidence`: Confidence threshold (0.5)
- `iou_threshold`: NMS threshold (0.25)
- `max_detections`: Maximum per frame (50)

## Outputs

### Videos
- **tracking_output.mp4**: Video with complete visualizations
  - Bounding boxes colored by track ID
  - Trajectories from last 50 frames
  - Velocity and position information
  - World reference points

### Data
- **tracking_results_multi.npz**: 3D trajectories of all tracks
- **detections.npz**: YOLO detections cache

## Performance

### Implemented Optimizations
- YOLO detections cache
- GPU processing when available (CUDA/MPS)
- Efficient pose interpolation
- Aggressive NMS to reduce duplicates

### Typical Benchmarks
- YOLO Detection: ~30 FPS (GPU)
- SORT Tracking: >100 FPS
- Complete Pipeline: ~25 FPS

## Troubleshooting

### Problem: Duplicate tracks
**Solution**: Reduce `iou_threshold` or increase `distance_threshold`

### Problem: Frequently lost tracks
**Solution**: Increase `max_age` or reduce `min_hits`

### Problem: Jitter in trajectories
**Solution**: Increase `sigma_cam` or reduce `sigma_acc`

### Problem: Incorrect initialization
**Solution**: Verify camera calibration and object height

### Problem: No detections
- Check if YOLO model path is correct
- Adjust confidence threshold
- Ensure video was successfully extracted

### Problem: Import errors
- Ensure all dependencies are installed
- Scripts in `src/` include automatic path adjustments
- Use virtual environment to isolate dependencies

### Problem: Model or ROS bag not found
- `.pt` and `.db3` files are not versioned in git
- You need to have these files locally
- Check relative paths when running the script

## Method Comparison

| Feature | EKF | SORT |
|---------|-----|------|
| **Tracking** | ✅ Complete 3D Kalman | ✅ Robust multi-object |
| **Association** | Hungarian + pixel distance | 3D distance + Hungarian |
| **State** | 3D position + velocity | 3D position + velocity |
| **Temporal Consistency** | ✅ Between frames w/ prediction | ✅ Between frames w/ prediction |
| **Velocity** | ✅ Direct (m/s world) | ✅ Direct (m/s world) |
| **Uncertainty** | ✅ Complete covariance matrix | ⚠️ Partial (internal Kalman) |
| **Frames without Detection** | ✅ Predicted output | ✅ Predicted output |
| **Computation** | ⚙️ Medium | ⚡ Fast |
| **Recommended Use** | Research/high precision | Real-time multi-object applications |

## Technical Details

### Ray-Plane Intersection

To convert pixel (u,v) to 3D world position:

1. **Pixel → Ray in optical frame:**
   ```python
   d_opt = [(u - cx)/fx, (v - cy)/fy, 1.0]
   ```

2. **Ray to world frame:**
   ```python
   R_opt2world = R_world2opt.T
   C_world = -R_opt2world @ t_world2opt
   ray_world = R_opt2world @ d_opt
   ```

3. **Intersection with plane Z = Z_obj:**
   ```python
   lambda = (Z_obj - C_world[2]) / ray_world[2]
   X_world = C_world + lambda * ray_world
   ```

## Conclusion

This system offers a robust and complete solution for object tracking in drone or fixed camera scenarios, combining modern detection (YOLO) with classical tracking (Kalman/SORT) and precise 3D transformations for real-world localization.