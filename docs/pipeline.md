# The pipeline, end to end

What runs, in which order, and in which file.

## The chain

```
                 ┌──────────────────────── vision branch ─────────────────────────┐
  video frame ──▶│ YOLO person detector ──▶ foot pixel ──▶ plumb-bob undistortion │──┐
                 │ uavtrack.detector         (mid-bottom    uavtrack.geometry      │  │
                 │                            of the box)   .undistort_pixels      │  │
                 └───────────────────────────────────────────────────────────────┘   │
                                                                                      ▼
                 ┌────────────────────── navigation branch ───────────────────────┐  ray / ground-plane
  rosbag ───────▶│ extract_telemetry.py ──▶ telemetry_sync.json ──▶ camera pose   │──▶  intersection
                 │  (sqlite3, no ROS)        per frame            + mount          │   uavtrack.geometry
                 │                         uavtrack.telemetry    uavtrack.frames   │   .ray_ground_intersection
                 └───────────────────────────────────────────────────────────────┘          │
                                                                                             ▼
                                        SORT association ──▶ one ground-plane EKF per track
                                        uavtrack.sort          uavtrack.ekf
                                        (IoU + Hungarian)      S = H P Hᵀ + J_ext Σ J_extᵀ + R_cam
                                                                     │
                                                                     ▼
                                              annotated video · detections JSON · states CSV
```

## Stage by stage

### 1. Detection (`uavtrack/detector.py`)

A YOLO person detector gives boxes. The measurement passed to the filter is the
foot pixel, the middle of the bottom edge of the box, `[(x1+x2)/2, y2]`. The
center of the box is not used: it moves with the apparent height of the person
and does not lie on the ground plane, so it cannot be projected onto it.

The foot pixel only approximates the point where the person touches the floor.
On correctly detected frames of the flight data the difference is 26 to 32 px,
and the ray/plane projection turns it into a ground error that grows with range.
This limits the accuracy of the method, whatever the filter does.

`MetadataMeasurementProvider` replays detections stored in a JSONL file, so the
chain also runs without the weights.

### 2. Undistortion (`uavtrack/geometry.py::undistort_pixels`)

The measurement model is the pinhole model without distortion, so every detected
pixel is undistorted first. The lens has strong barrel distortion
(`k1 = −0.494`), and [undistortion-and-geometry.md](undistortion-and-geometry.md)
explains why skipping this step costs metres near the edges of the image.

### 3. Camera pose (`uavtrack/telemetry.py`, `uavtrack/frames.py`)

`telemetry_sync.json` gives the ENU position, velocity, attitude quaternion and
height above ground of the platform, one entry per video frame.
`TelemetryPoseProvider` turns each entry into an `Extrinsics` by combining the
navigation pose with the fixed camera mount (see `docs/conventions.md`).

There are two ways to look up the pose: by frame index (`get_extrinsics`), or by
time (`get_extrinsics_at_time`), which interpolates the position linearly and the
attitude by SLERP. `scripts/track_single_target.py` uses the second one, because
the camera timestamps carry a fixed latency `tau` between capture and timestamp,
which has to be subtracted before the pose is looked up.

For the fixed-camera recordings, `StaticExtrinsicsProvider` gives the same
interface from a surveyed `position.txt`.

### 4. Projection onto the ground plane (`uavtrack/geometry.py::ray_ground_intersection`)

A single bearing does not give a 3D position. The missing constraint comes from
the task: a person stands on a floor of known height, so the target lies on the
plane `z = z_ground`. The foot pixel is back-projected and the ray is intersected
with that plane:

```
d_o = [(u−cx)/fx, (v−cy)/fy, 1]
r_w = R_wcᵀ d_o          C_w = −R_wcᵀ t_wc
λ   = (z_ground − C_w.z) / r_w.z          (requires λ > 0)
X_w = C_w + λ r_w
```

This initializes a track. Later frames go through the EKF, whose motion model
smooths the noisy single-frame projection.

### 5. Association (`uavtrack/sort.py`)

Every track is predicted forward, detections are scored against the predicted
boxes by IoU, and the assignment is solved with the Hungarian algorithm. This is
standard SORT, except that each track is a ground-plane EKF instead of a Kalman
filter on the box.

`max_age` is the open-loop horizon. After it the track is deleted, and the next
detection starts a new one, initialized by ray/plane intersection. This matters:
in an earlier version of the analysis, running the constant-velocity model
without measurements through the long detection gaps of the yaw turns produced a
median error of 4.3 m. Over a long gap, constant velocity is not a safe
assumption.

### 6. The filter (`uavtrack/ekf.py`)

The state is `[X, Y, Vx, Vy]` on the ground plane, with a constant-velocity
prediction, white-acceleration noise and a pinhole measurement. The main
difference from a standard filter is the innovation covariance:

```
S = H P Hᵀ  +  J_ext Σ J_extᵀ  +  R_cam
```

The middle term maps the 6-DoF uncertainty of the platform pose into the image,
so the gate widens when the pose is least reliable. On the flight data, without
this term and without a gate, the mean NIS is 77.8 against a consistent value of
2. Those recordings are not redistributed, so this figure cannot be reproduced
here. `sim/mot_simulator.py` shows the same effect on synthetic data, and the
README gives its results (mean NIS 1.48 with the term, 6.82 with `--pose-off`).

`EKFTracker.step` adds the two rules used on the flight data: a chi-square gate
on the NIS (`EKFConfig.gate_threshold`, 9.21), and re-initialization when no
detection was received or accepted for `EKFConfig.reinit_gap_s` (0.5 s). Both are
off by default in `EKFConfig`, and on by default in
`scripts/track_single_target.py` (`--gate`, `--reinit-gap`).

In the tracking scripts, set the pose uncertainty with `--sigma-pose` (isotropic
standard deviation, default `3.87e-3`, so that `sigma_pose² = 1.5e-5`, the
calibrated variance) or with `--extrinsics-cov` (a full 6×6 matrix).
`--pose-off` removes the term. The simulator instead derives `Σ` from the
platform-pose error it injects (`--nav-att-sigma-deg`, `--nav-pos-sigma`), so
that the model matches the truth.

## The entry points

| Script | Targets | Pose source | Use it for |
|---|---|---|---|
| `scripts/track_stationary.py` | one | `position.txt` | The simplest case: fixed camera, known distance. |
| `scripts/backproject_stationary.py` | many | `position.txt` | Same geometry with the EKF off. |
| `scripts/track_multi_target.py` | many | telemetry or `position.txt` | The full chain, with detection cache and annotated video. |
| `scripts/track_single_target.py` | one | telemetry, interpolated in time | Latency compensation, pose interpolation, gate and re-initialization. |
| `sim/mot_simulator.py` | one | synthetic | Runs with no data and no weights. A good place to start. |

## File formats

### `telemetry_sync.json` (written by `tools/rosbag/extract_telemetry.py`)

A JSON array with one entry per video frame. Read by `TelemetryPoseProvider`,
`scripts/track_multi_target.py` and `scripts/track_single_target.py`.

```json
[{"frame_id": 0,
  "timestamp": 1762520379.5999825,
  "telemetry": {"altitude_agl": 0.188,
                "position_enu": {"x": 0.886, "y": 1.437, "z": -0.107},
                "velocity_enu": {"x": 0.708, "y": 0.706, "z": -0.005},
                "quaternion":   {"x": -0.093, "y": 0.084, "z": 0.012, "w": -0.005}}}]
```

`timestamp` is in seconds. The quaternion is in `x, y, z, w` order and rotates
body to world. `altitude_agl` comes from the downward rangefinder
(`/fmu/out/distance_sensor`). Position, velocity and attitude come from the
navigation solution (`/kiss/aspnpvt`). Both topic names can be changed on the
command line.

### The detections JSON (written by `scripts/track_multi_target.py`)

Read by `tools/viz/plot_tracks_3d.py` and `tools/viz/render_annotated_video.py`.

```json
[{"frame_id": 0,
  "timestamp": 0.0,
  "drone_state": {"position_enu": {"x": 0.9, "y": 1.4, "z": 0.2},
                  "altitude_agl": 0.2},
  "detections": [{"bbox": [x1, y1, x2, y2],
                  "confidence": 0.87,
                  "foot_pixel": [u, v],
                  "position_3d": {"x": 11.4, "y": 0.1, "z": 0.0},
                  "distance": 11.5,
                  "valid": true,
                  "track_id": 1}],
  "tracks": [{"track_id": 1,
              "state": [X, Y, Vx, Vy],
              "position_3d": {"x": 11.4, "y": 0.1, "z": 0.0},
              "speed": 1.04,
              "bbox": [x1, y1, x2, y2]}]}]
```

`position_3d` is an `{x, y, z}` object in world (ENU) coordinates, not an array.
A detection whose projection onto the ground failed has `position_3d: null` and
`valid: false`. `track_id` is `-1` for a detection that was not associated with
any confirmed track.

### The states CSV (written by `scripts/track_stationary.py`)

`frame, time_s, X, Y, Vx, Vy, Pxx, Pyy, Pvxvx, Pvyvy, nis`. Rows before the
filter is initialized are `nan`. The `nis` column is the normalized innovation
squared of each update, from which the consistency of the filter is computed.
