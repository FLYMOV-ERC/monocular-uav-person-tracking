# Monocular person tracking from a moving UAV

Code of the paper *Consistent Monocular Tracking of Ground Targets from a UAV
Under Navigation Uncertainty*, by E. E. Y. de Lima, A.-S. Polz, J. P. A. Dantas,
S. S. Dias, M. Uijt de Haag and M. R. O. A. Maximo. The tracker was first
developed for Eric E. Y. de Lima's master's dissertation at ITA, *Object
Detection and Tracking Using an Unmanned Aerial Vehicle*.

A single calibrated camera on a quadrotor tracks a walking person on the ground.
There is no depth sensor and no GNSS, and the pose of the platform is itself an
estimate. The chain is: detect the person, take the bottom-center of the box as
the pixel where the feet touch the floor, undistort it, intersect its viewing ray
with the ground plane to get a metric position, and run an extended Kalman filter
on the result.

The main difference from a textbook ground-plane tracker is the innovation
covariance:

```
S = H P Hᵀ  +  J_ext Σ J_extᵀ  +  R_cam
```

The middle term maps the 6-DoF uncertainty of the camera pose into the image
through an extrinsic Jacobian. The validation gate then widens when the
navigation solution is least reliable, for example during fast yaw turns. The
filter also has a chi-square gate on the NIS (9.21) and re-initializes the track
when no detection was received or accepted for 0.5 s.

## Results on the flight data

On an indoor flight with a manual ground truth, the filter has a median
ground-plane error of 1.27 m (RMSE 2.21 m) with the target in view, close to the
1.05 m obtained by projecting hand-annotated foot pixels without any filter. Its
mean NIS is 2.01, against a consistent value of 2. Without the extrinsic term
and without the gate, the mean NIS is 77.8 and the RMSE 5.47 m. On a second
flight, with no parameter changed, the mean NIS is 1.74.

The flight data belongs to TU Berlin and is not redistributed, so these numbers
cannot be reproduced from this repository alone. The scripts that produced them
are in [`experiments/taes-paper/`](experiments/taes-paper/), with the expected
outputs. The earlier scripts of the dissertation are kept in
[`experiments/cap6-board-revision/`](experiments/cap6-board-revision/).

## The same mechanism in the simulator

The simulator injects an error in the platform pose and gives the filter a pose
that differs from the one the pixel was generated from:

| `sim/mot_simulator.py --no-plot` | mean NIS | median NIS | position RMSE |
|---|---|---|---|
| extrinsic term on (default) | 1.48 | 1.05 | 0.165 m |
| `--pose-off` | 6.82 | 4.98 | 0.191 m |

With the term on, the filter is slightly below 2, so consistent and a little
conservative. With it off, and the same pose error present, it is 3.4 times
above 2, so overconfident, and the factor grows with the navigation error (at
1.0° and 0.10 m the mean NIS without the term is 49). Both rows are the default
run with seed 0. Across seeds 0 to 11 the means stay within 1.27 to 1.78 (on) and
6.04 to 8.09 (off).

The injected error is 0.3° in attitude and 0.05 m in position (1-sigma), with a
0.2 s correlation time, and the filter is given the same covariance.
`--nav-att-sigma-deg`, `--nav-pos-sigma` and `--nav-tau` change it.

As a control, with no pose error (`--nav-att-sigma-deg 0 --nav-pos-sigma 0`) the
mean NIS is 0.93 with or without the term, because `Σ` is then zero and the two
filters are the same. So the 6.82 comes from the pose error, and the term
restores consistency instead of just inflating `S`.

---

## Who did what

Eric E. Y. de Lima wrote the tracker: the ground-plane EKF and its innovation
covariance with the extrinsic term, the ray/plane geometry and frame conventions,
the SORT-style association with one filter per track, the time synchronization,
the rosbag extraction tools that do not need ROS, the simulators, the tests and
the entry points. Also the gimbal bring-up scripts in `tools/gimbal/`, from the
same stay at TU Berlin. The gate, the re-initialization rule, the calibration of
the pose variance and the analysis scripts of the paper were added for the paper.

TU Berlin owns the flight platform, a customized Holybro X500 quadrotor of the
UBASWARM team (FF / `project_faf2`) of the Chair of Flight Guidance and Air
Transport, led by Prof. Maarten Uijt de Haag, its onboard navigation (KISS-ICP on
a Livox Mid-360 LiDAR, with the attitude of the inertial unit), and the raw flight
recordings. None of that is licensed by this repository. The UBASWARM team already
had a person detector and needed a tracker, which is how the collaboration
started.

Two products derived from those recordings are included, with permission, for
the tracker work:

- `data/telemetry/flying_1_telemetry_sync.json`, a per-frame pose series
  (`altitude_agl`, `position_enu`, `velocity_enu`, `quaternion`), the output of
  the navigation resampled onto the video frames;
- `data/stationary/*/position.txt`, the surveyed geometry of the two fixed-camera
  recordings.

Raw images, video and rosbags are not redistributed, and neither are the LiDAR
map of the hall or the manual ground-truth annotations. See `data/README.md`.

The trained detector weights are not included either. The detector is a YOLO11
small model trained on three public aerial person datasets, VisDrone, SARD and
HERIDAL (14,783 images of a single `person` class), at 1280 px for 50 epochs.
Point `--weights` at your own model, or at a stock `yolo11s.pt`, whose COCO class
0 is also person.

---

## Quick start

The simulator needs no data, no video and no model weights:

```bash
git clone https://github.com/FLYMOV-ERC/monocular-uav-person-tracking.git
cd monocular-uav-person-tracking
pip install -e ".[viz]"
python sim/mot_simulator.py --no-plot
```

```
steps                 : 600
successful updates    : 600
position RMSE         : 0.1649 m
position median error : 0.1282 m
final error           : 0.1124 m
mean NIS              : 1.477  (consistent value: 2)
median NIS            : 1.053
undistortion          : OFF (no distortion, or --no-undistort)
pose error injected   : 0.3 deg RMS attitude, 0.0494 m RMS position
extrinsic term        : ON  (Sigma from 0.3 deg / 0.05 m)
```

A target moves at constant velocity, a synthetic detector projects it through
the real intrinsics and distortion coefficients, and the same `EKFTracker` class
that the tracking scripts use consumes the pixel. The platform translates and
yaws throughout, so the extrinsic Jacobian matters at every step. Drop
`--no-plot` for figures of the trajectory, error, velocity and NIS.

Then run the tests, which also need nothing beyond the repository:

```bash
pip install -e ".[dev]"
pytest
```

They check the frame conventions, compare the analytic Jacobians with finite
differences, test the gate and the re-initialization, and run the navigation
branch on the recorded platform poses in `data/telemetry/`.

---

## Layout

```
src/uavtrack/          the library
  geometry.py          pinhole projection, viewing rays, ray/ground intersection
  frames.py            ENU / FLU / optical frames and the camera mount
  ekf.py               the ground-plane EKF, gate, re-initialization, extrinsic Jacobian
  detector.py          YOLO front end and the foot-pixel measurement
  sort.py              IoU + Hungarian association, one EKF per track
  telemetry.py         per-frame camera pose from synchronized telemetry
  static_extrinsics.py fixed camera pose from a surveyed position.txt
  pipeline.py          single-target end-to-end runner
  cli.py               shared command-line code and the calibration constants

scripts/               entry points
  track_multi_target.py     full chain, moving or fixed camera
  track_single_target.py    single target, with latency compensation and pose interpolation
  track_stationary.py       fixed camera, the simplest case
  backproject_stationary.py projection only, no filter

sim/                   runs with no data and no weights
  mot_simulator.py     closed-loop test of the EKF
  object_simulator.py  constant-velocity ground truth
  yolo_simulator.py    synthetic detector: cylinder -> projected box + noise
  test_yolo_simulator.py

tools/
  rosbag/              reads rosbags with sqlite3, no ROS needed
  viz/                 3D track animation, annotated video
  gimbal/              SIYI A8 mini bring-up over MAVLink (see its README)

tests/                 pytest, runs on the telemetry sample in data/
notebooks/             SymPy derivation of the extrinsic Jacobian
docs/                  conventions, the pipeline, undistortion, frame history
data/                  a few small non-visual files, see data/README.md
experiments/
  taes-paper/          scripts behind the results of the paper
  cap6-board-revision/ earlier scripts of the dissertation
                       (both need the flight data, see their READMEs)
```

### Where to start reading

1. `docs/pipeline.md`, the chain stage by stage, with the file formats.
2. `src/uavtrack/geometry.py`, where `ray_ground_intersection` is seventeen lines
   and the whole method rests on it.
3. `src/uavtrack/ekf.py`, the filter and `compute_extrinsics_jacobian`.
4. `docs/conventions.md`, to read before changing any rotation.

---

## Running on your own data

### Fixed camera

```bash
python scripts/track_stationary.py \
    --video    /path/to/your/stream.mp4 \
    --metadata /path/to/your/metadata.jsonl \
    --position data/stationary/11_4m/position.txt \
    --output   out/stationary \
    --skip-detection
```

`--skip-detection` replays detections from the metadata JSONL instead of running
YOLO, so this works without the weights. It writes `states.csv` (state,
covariance diagonal and NIS per frame) and an annotated video.

### Moving platform, multiple targets

```bash
python scripts/track_multi_target.py \
    --mode moving \
    --video     /path/to/your/stream.mp4 \
    --telemetry /path/to/your/telemetry_sync.json \
    --weights   /path/to/your/person.pt \
    --output    out/flight.mp4 \
    --detections-json out/flight_detections.json
```

Detections are cached per video, pose source and weights, so changing the filter
settings does not run the detector again. `--pose-off` removes the extrinsic
term. `--sigma-pose` sets the standard deviation of the isotropic pose
uncertainty (default `3.87e-3`, so that `sigma_pose² = 1.5e-5`, the variance
calibrated from the NIS). `--extrinsics-cov` takes a full 6×6 matrix if your
navigation solution publishes one.

### From a rosbag

If you have a ROS 2 bag instead of a video and a telemetry file:

```bash
python tools/rosbag/extract_telemetry.py \
    --bag /path/to/rosbag_dir --timestamps frame_timestamps.json \
    --output telemetry_sync.json

python tools/rosbag/extract_video.py --rosbag /path/to/rosbag_dir --output stream.mp4
```

Both read the `.db3` file directly with `sqlite3` and `struct`, so no ROS
installation is needed. The topic names default to the ones of this campaign
(`/kiss/aspnpvt` for position, velocity and attitude, `/fmu/out/distance_sensor`
for the height above ground) and can be changed with `--state-topic` and
`--altitude-topic`.

### Visualizing results

```bash
python tools/viz/plot_tracks_3d.py --detections out/flight_detections.json --output tracks.mp4
python tools/viz/render_annotated_video.py --video stream.mp4 --detections out/flight_detections.json \
    --output-annotated annotated.mp4 --output-map map.mp4
```

The repository has no video to run the second one on. The format of the
detections JSON is described in `docs/pipeline.md`.

---

## Conventions

The world frame is ENU (x East, y North, z Up), so `camera_center[2]` is a
height. The body frame is FLU (x forward, y left, z up), and the navigation
quaternion rotates body to world. The optical frame follows OpenCV (x right,
y down, z forward). The camera sits 0.21 m below the body origin, pitched 10°
down, and `R_body_to_optical = R_x(pitch) @ R_BODY_TO_OPTICAL_LEVEL`. Pose
perturbations are left perturbations in `se(3)`, rotation first and then
translation, which is the order a 6×6 `Σ` must follow.

The original development code used three different mount conventions.
`docs/conventions.md` reconciles them, says which constants belong to the
recordings and not to the method, and lists what is still unknown, such as the
horizontal sign convention in the hand-written `position.txt` headers, and the
fact that `Σ` was never measured, because the onboard navigation does not publish
a covariance.

`docs/coordinate-frames.md` records how the convention was settled, including a
frame bug that rejected every detection for a while. The checks that caught it
are now tests.

---

## What is not included

| Not here | Why |
|---|---|
| Flight and fixed-camera video, extracted frames | Footage of people, not redistributable. |
| ROS 2 bags (`*.db3`), the LiDAR map | TU Berlin flight data, and the bags contain the raw camera stream. Only the `metadata.yaml` manifests are included, in `data/rosbag_metadata/`. |
| Trained detector weights (`*.pt`) | Not distributed. The training data and settings are described above and in the paper. |
| Manual ground-truth annotations | They are annotations of the footage that is not distributed. |
| The homography alternative to the ray/plane projection | Tried during development, but not the method used. `docs/undistortion-and-geometry.md` explains why ray/plane was kept. |
| A second, approximate EKF, a 3D SORT variant, the older batch detection code | Older implementations from the same development trees. Only one implementation of the method is kept. |
| Code from the lab's ROS workspace outside the tracker | Not ours to publish, and not needed: the dependencies are numpy, scipy, opencv, ultralytics, matplotlib, pymavlink and the standard library. |

`data/README.md` has the full list.

---

## License

AGPL-3.0-or-later. The detector front end imports Ultralytics YOLO, which is
AGPL-3.0, and code that links against it inherits that license. See `LICENSE`
for the text and `NOTICE` for the third-party dependencies and their licenses.

The flight platform, its navigation and the raw recordings belong to TU Berlin
and are not covered by this license. The per-frame pose series and the surveyed
geometry in `data/` are published with permission for the tracker work. They are
data, not code, and the AGPL above covers the software.
