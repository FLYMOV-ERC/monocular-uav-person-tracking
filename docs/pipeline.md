# The pipeline, end to end

What runs, in what order, and which file does it. The dissertation's Figure 6.1
is the picture; this is the code that matches it.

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

### 1. Detection — `uavtrack/detector.py`

A YOLO person detector produces boxes. The measurement handed to the filter is
the **foot pixel**: the mid-bottom of the box, `[(x1+x2)/2, y2]`. The box
centroid is not used — it floats with the target's apparent height and does not
lie on the ground plane, so it cannot be lifted.

The foot pixel is a *heuristic* stand-in for the ground-contact point, not the
thing itself. Section 6.2.2 measures the gap: on correctly detected frames it is
26–32 px, which the ray/plane lift turns into a ground error that grows with
range. That is the accuracy floor of the method, independent of the filter.

`MetadataMeasurementProvider` replays pre-computed detections from a JSONL so the
chain runs without the weights.

### 2. Undistortion — `uavtrack/geometry.py::undistort_pixels`

The measurement model is the *distortion-free* pinhole map, so every detected
pixel is rectified first. The lens is strongly barrelled (`k1 = −0.494`), and
[undistortion-and-geometry.md](undistortion-and-geometry.md) explains why
skipping this step costs metres near the image edges.

### 3. Camera pose — `uavtrack/telemetry.py`, `uavtrack/frames.py`

`telemetry_sync.json` gives the platform's ENU position, velocity, attitude
quaternion and altitude AGL, one entry per video frame.
`TelemetryPoseProvider` turns each into an `Extrinsics` by composing the
navigation pose with the fixed camera mount (`docs/conventions.md`).

Two lookup paths: by frame index (`get_extrinsics`), or by time
(`get_extrinsics_at_time`), which interpolates position linearly and attitude by
SLERP. The second is what Section 6.2.5 describes and what
`scripts/track_single_target.py` uses, because the camera timestamps carry a
fixed capture-to-timestamp latency `tau` that has to be subtracted before the
pose is looked up.

For the fixed-camera recordings, `StaticExtrinsicsProvider` supplies the same
interface from a surveyed `position.txt`.

### 4. Ground-plane lift — `uavtrack/geometry.py::ray_ground_intersection`

A single bearing does not determine a 3D position. The missing constraint is the
task's: a person stands on a floor of known height, so the target is confined to
the plane `z = z_ground`. Back-project the foot pixel, intersect with that plane:

```
d_o = [(u−cx)/fx, (v−cy)/fy, 1]
r_w = R_wcᵀ d_o          C_w = −R_wcᵀ t_wc
λ   = (z_ground − C_w.z) / r_w.z          (requires λ > 0)
X_w = C_w + λ r_w
```

This initialises a track. Subsequent frames go through the EKF recursion instead,
so the temporal model smooths the inevitably noisy single-frame lift.

### 5. Association — `uavtrack/sort.py`

Predict every track forward, score detections against predicted boxes by IoU,
solve the assignment with the Hungarian algorithm. Standard SORT, except that
what sits behind each track is the ground-plane EKF rather than a box-space
Kalman filter.

`max_age` is the open-loop horizon `tau_gap`. Past it the track is deleted and
the next detection starts a fresh one, initialised by ray/plane intersection.
That matters more than it sounds: Section 6.3.2 records that propagating a
constant-velocity model unchecked across the long detection gaps left by the
platform's yaw sweeps was what produced a superseded 4.3 m median error. Over a
long measurement outage, constant velocity is not a conservative choice.

### 6. The filter — `uavtrack/ekf.py`

State `[X, Y, Vx, Vy]` on the ground plane, constant-velocity prediction with
white-acceleration noise, pinhole measurement. The contribution is the innovation
covariance:

```
S = H P Hᵀ  +  J_ext Σ J_extᵀ  +  R_cam
```

The middle term propagates the platform's 6-DoF pose uncertainty into the
filter, so the gate widens exactly when the pose is least trustworthy. Section
6.3.3's ablation is the argument for it: on the flight data, with the term off,
the mean NIS is 3.4 × 10⁴ against a consistent value of 2 — the filter is
overconfident by four orders of magnitude. Those recordings are not
redistributed, so nothing here reproduces that figure; `sim/mot_simulator.py`
measures the same mechanism on synthetic data, and the README reports what it
actually produces (mean NIS 1.48 with the term on, 6.82 with `--pose-off`).

On the tracking scripts, set it with `--sigma-pose` (isotropic standard deviation,
default `3.87e-3`, so that `sigma_pose² = 1.5e-5`, the calibrated variance) or `--extrinsics-cov` (a real 6×6 matrix). `--pose-off`
drops the term. The simulator instead derives `Σ` from the platform-pose error it
injects (`--nav-att-sigma-deg`, `--nav-pos-sigma`), so that model and truth agree.

## The entry points

| Script | Targets | Pose source | Use it for |
|---|---|---|---|
| `scripts/track_stationary.py` | one | `position.txt` | The simplest read. Fixed camera, known standoff. |
| `scripts/backproject_stationary.py` | many | `position.txt` | The no-filter ablation: same geometry, EKF off. |
| `scripts/track_multi_target.py` | many | telemetry **or** `position.txt` | The flagship. Full chain, detection cache, annotated video. |
| `scripts/track_single_target.py` | one | telemetry, time-interpolated | Latency and SLERP synchronisation made explicit. |
| `sim/mot_simulator.py` | one | synthetic | Runs with **no data and no weights**. Start here. |

## File formats

### `telemetry_sync.json` — produced by `tools/rosbag/extract_telemetry.py`

A JSON array, one entry per video frame. Consumed by `TelemetryPoseProvider`,
`scripts/track_multi_target.py` and `scripts/track_single_target.py`.

```json
[{"frame_id": 0,
  "timestamp": 1762520379.5999825,
  "telemetry": {"altitude_agl": 0.188,
                "position_enu": {"x": 0.886, "y": 1.437, "z": -0.107},
                "velocity_enu": {"x": 0.708, "y": 0.706, "z": -0.005},
                "quaternion":   {"x": -0.093, "y": 0.084, "z": 0.012, "w": -0.005}}}]
```

`timestamp` is in seconds. The quaternion is `x, y, z, w` order and rotates body
to world. `altitude_agl` comes from the downward rangefinder
(`/fmu/out/distance_sensor`); position, velocity and attitude come from the
navigation solution (`/kiss/aspnpvt`). Both topic names are CLI-overridable.

### The detections JSON — written by `scripts/track_multi_target.py`

Consumed by `tools/viz/plot_tracks_3d.py` and
`tools/viz/render_annotated_video.py`.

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
A detection that failed the ground lift has `position_3d: null` and
`valid: false`. `track_id` is `-1` for a detection that was not associated to any
confirmed track.

### The states CSV — written by `scripts/track_stationary.py`

`frame, time_s, X, Y, Vx, Vy, Pxx, Pyy, Pvxvx, Pvyvy, nis`. Rows before the
filter initialises are `nan`. The `nis` column is the per-update normalised
innovation squared, which is what the consistency analysis of Section 6.3.3 is
computed from.
