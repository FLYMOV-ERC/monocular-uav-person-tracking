# Monocular person tracking from a moving UAV

Reference implementation of Chapter 6 of Eric E. Y. de Lima's master's
dissertation at ITA: *Object Detection and Tracking Using an Unmanned Aerial
Vehicle*.

A single calibrated camera on a freely manoeuvring quadrotor tracks a walking
person on the ground. There is no depth sensor on the target and no GNSS, and the
platform's own pose is an estimate rather than a known quantity. The chain is:
detect the person, take the bottom-centre of the box as the pixel where they
contact the floor, undistort it, intersect its viewing ray with the ground plane
to recover a metric position, and run an extended Kalman filter over the result.

What distinguishes it from a textbook ground-plane tracker is the innovation
covariance:

```
S = H P Hᵀ  +  J_ext Σ J_extᵀ  +  R_cam
```

The middle term propagates the platform's 6-DoF pose uncertainty into the filter
through an *extrinsic Jacobian*, so the validation gate widens exactly when the
navigation solution is least trustworthy — during aggressive yaw manoeuvres.

On the real flight, dropping that term takes the mean normalised innovation
squared to 3.4 × 10⁴ against a consistent value of 2. That number is Section
6.3.3 of the dissertation and it belongs to the flight data, which is not
redistributed here; nothing in this repository reproduces it.

What this repository can show you is the same mechanism, measured on the
simulator, which injects a platform-pose error and then hands the filter a pose
that differs from the one the pixel was generated from:

| `sim/mot_simulator.py --no-plot` | mean NIS | median NIS | position RMSE |
|---|---|---|---|
| extrinsic term **on** (default) | **1.48** | 1.05 | 0.165 m |
| `--pose-off` | **6.82** | 4.98 | 0.191 m |

Consistent is 2. With the term on the filter sits just below it — consistent,
marginally conservative. With it off, and the identical pose error still present,
it sits 3.4× above it: overconfident, and by a factor that grows with the
assumed navigation error (at 1.0° / 0.10 m the pose-off mean NIS is 49). Both
rows are the seed-0 default run; across seeds 0–11 the on/off means stay within
1.27–1.78 and 6.04–8.09 respectively.

The injected error is 0.3° attitude and 0.05 m position, 1-sigma, drifting with a
0.2 s correlation time — a LiDAR-inertial order of magnitude, and the same
covariance the filter is given, so the term is validated against the error it
claims to model. `--nav-att-sigma-deg`, `--nav-pos-sigma` and `--nav-tau` change
it.

The control matters as much as the ablation: with the pose error removed
altogether (`--nav-att-sigma-deg 0 --nav-pos-sigma 0`) the filter sits at mean
NIS 0.93 whether the term is on or off, because `Σ` is then zero and the two
branches are the same filter. So the 6.82 is attributable to the pose error, and
the term is recovering consistency rather than padding `S`.

Measured against a LiDAR-referenced manual ground truth over a real indoor
flight, the tracker reaches a median ground-plane error of 1.43 m with the target
in view, against a floor of 1.05 m for the unfiltered single-frame lift. The full
numbers, their caveats, and the reporting regimes they depend on are in the
dissertation; this repository is the code, not the results. The scripts that
computed them are kept, as a provenance record, in
[`experiments/cap6-board-revision/`](experiments/cap6-board-revision/).

---

## What is Eric's contribution, and what is not

**Eric's, and what this repository publishes:** the tracker. The ground-plane
EKF and its extrinsic-aware innovation covariance, the ray/plane geometry and
frame conventions, the SORT-style association wrapped around one filter per
track, the temporal synchronisation, the no-ROS rosbag extraction tooling, the
simulators, the tests, and the entry points that tie them together. Also the
gimbal bring-up scripts in `tools/gimbal/`, which are equipment work from the
same stay.

**TU Berlin's:** the **UBADRON** platform, developed within the UBASWARM project
(FF / `project_faf2`) by the team at the Chair of Flight Guidance and Air
Transport, Technische Universität Berlin, led by Prof. Maarten Uijt de Haag; its
onboard LiDAR-inertial navigation stack (a Livox Avia solution); and the raw
flight recordings. None of that is this repository's to license. The UBADRON team
already had a person detector and needed a tracker, which is how the
collaboration started.

**What that means for the data here.** This repository is not free of TU Berlin
assets, and says so rather than leaving it implicit. Two derived products of
those recordings do ship, published with the author's permission and covering his
own tracker work:

- `data/telemetry/flying_1_telemetry_sync.json` — a derived **per-frame pose
  series** (`altitude_agl`, `position_enu`, `velocity_enu`, `quaternion`), the
  output of the TU Berlin navigation stack resampled onto the video frames.
- `data/stationary/*/position.txt` — hand-surveyed ground-truth geometry of the
  two fixed-camera recordings.

Raw imagery, video and rosbags are **not** redistributed; nor is the LiDAR
point-cloud map of the hall, nor the manual ground-truth annotations. See
`data/README.md` for the full accounting.

**Also not here:** the trained detector weights. The detector of Chapter 6 is a
YOLOv11-small trained on the union of three public aerial person-detection
datasets — VisDrone, SARD and HERIDAL, 14,783 labelled images of a single
`person` class, at 1280 px for 50 epochs. The datasets are public and cited in
the dissertation; the checkpoint is not distributed. Point `--weights` at your
own, or at a stock `yolo11s.pt`, which also emits COCO class 0 = person.

---

## Run something in thirty seconds

The simulator needs **no data, no video and no model weights**:

```bash
git clone <this repository>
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

A target moves at constant velocity; a synthetic detector projects it through the
real intrinsics and distortion coefficients; the **shipped** `EKFTracker` — the
same class the tracking scripts use, not a copy — consumes the resulting pixel.
The platform translates and yaws throughout, so the extrinsic Jacobian is
exercised on every step. The pose handed to the filter is a perturbed version of
the pose the pixel came from, which is what gives the extrinsic term something to
absorb. Drop `--no-plot` for trajectory, error, velocity and NIS figures.

Then run the tests, which also need nothing beyond the repository:

```bash
pip install -e ".[dev]"
pytest
```

They check the frame conventions, verify the analytic Jacobians of Eqs. (6.7)
and (6.9) against finite differences, and exercise the navigation branch on the
real recorded platform poses that ship in `data/telemetry/`.

---

## Layout

```
src/uavtrack/          the library
  geometry.py          pinhole projection, viewing rays, ray/ground intersection
  frames.py            ENU / FLU / optical frames and the camera mount
  ekf.py               the ground-plane EKF and the extrinsic Jacobian
  detector.py          YOLO front end and the foot-pixel measurement
  sort.py              IoU + Hungarian association, one EKF per track
  telemetry.py         per-frame camera pose from synchronised telemetry
  static_extrinsics.py fixed camera pose from a surveyed position.txt
  pipeline.py          single-target end-to-end runner
  cli.py               shared command-line plumbing and the calibration constants

scripts/               entry points, all with a real CLI
  track_multi_target.py     the flagship: full chain, moving or stationary
  track_single_target.py    minimal reference, with latency + SLERP sync
  track_stationary.py       fixed camera, the simplest read
  backproject_stationary.py the no-filter ablation

sim/                   runs with no data and no weights
  mot_simulator.py     closed-loop validation of the shipped EKF
  object_simulator.py  constant-velocity ground truth
  yolo_simulator.py    synthetic detector: cylinder -> projected box + noise
  test_yolo_simulator.py

tools/
  rosbag/              pure sqlite3 -- no ROS installation needed
  viz/                 3D track animation, annotated-video rendering
  gimbal/              SIYI A8 mini bring-up over MAVLink (see its README)

tests/                 pytest; runs against the shipped telemetry sample
notebooks/             SymPy derivation of the extrinsic Jacobian
docs/                  conventions, the pipeline, undistortion, frame history
data/                  a few small non-visual artefacts; see data/README.md
experiments/
  cap6-board-revision/ the scripts behind the real-flight numbers of Section 6.3;
                       need the non-redistributed flight data (see its README)
```

### Where to start reading

1. `docs/pipeline.md` — the chain, stage by stage, with the file formats.
2. `src/uavtrack/geometry.py` — `ray_ground_intersection` is seventeen lines and
   the whole method rests on it.
3. `src/uavtrack/ekf.py` — the filter and `compute_extrinsics_jacobian`.
4. `docs/conventions.md` — **read this before changing any rotation.**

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
YOLO, so this works without the weights. Outputs `states.csv` (state, covariance
diagonal, NIS per frame) and an annotated video.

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

Detections are cached per (video, pose source, weights), so re-tuning the filter
does not re-run inference. `--pose-off` reproduces the ablation; `--sigma-pose`
sets the standard deviation of the isotropic pose uncertainty (default `3.87e-3`,
so that `sigma_pose² = 1.5e-5`, the variance calibrated from the NIS); `--extrinsics-cov` takes a real 6×6 matrix if
your navigation solution publishes one.

### From a rosbag

If you have a ROS 2 bag rather than a video and a telemetry file:

```bash
python tools/rosbag/extract_telemetry.py \
    --bag /path/to/rosbag_dir --timestamps frame_timestamps.json \
    --output telemetry_sync.json

python tools/rosbag/extract_video.py --rosbag /path/to/rosbag_dir --output stream.mp4
```

Both read the `.db3` directly with `sqlite3` and `struct`. **No ROS installation
is required.** The topic names default to this campaign's
(`/kiss/aspnpvt` for position/velocity/attitude, `/fmu/out/distance_sensor` for
altitude AGL) and are overridable with `--state-topic` and `--altitude-topic`.

### Visualising results

```bash
python tools/viz/plot_tracks_3d.py --detections out/flight_detections.json --output tracks.mp4
python tools/viz/render_annotated_video.py --video stream.mp4 --detections out/flight_detections.json \
    --output-annotated annotated.mp4 --output-map map.mp4
```

The repository ships no footage to run the second one on. The detections-JSON
schema both tools consume is documented in `docs/pipeline.md`.

---

## Conventions, in one paragraph

World frame is **ENU** — x East, y North, **z Up**, so `camera_center[2]` is a
height. Body frame is **FLU** — x forward, y left, z up — and the navigation
quaternion rotates body to world. Optical frame is OpenCV — x right, y down, z
forward. The camera sits **0.21 m below the body origin, pitched 10° down**, and
`R_body_to_optical = R_x(pitch) @ R_BODY_TO_OPTICAL_LEVEL`. Pose perturbations are
`se(3)` left-perturbations ordered **rotation first, then translation**, which is
the ordering a 6×6 `Σ` must use.

Three different mount conventions appear across the original development trees;
`docs/conventions.md` reconciles them against the dissertation, states which site
constants are properties of the recordings rather than of the method, and is
explicit about what remains unknown — notably the horizontal sign convention in
the hand-written `position.txt` headers, and the fact that `Σ` was never measured
because the onboard navigation solution does not publish its covariance.

`docs/coordinate-frames.md` records how the convention was settled, including a
frame bug that rejected every detection for a while. The assertions that caught
it are tests now.

---

## What this repository deliberately does not contain

| Not here | Why |
|---|---|
| Flight and fixed-camera video, extracted frames | Person footage. Not redistributable. |
| ROS 2 bags (`*.db3`), the LiDAR map | TU Berlin flight data; the bags embed the raw camera stream. Only the `metadata.yaml` manifests are included, under `data/rosbag_metadata/`. |
| Trained detector weights (`*.pt`) | Not distributed. Training corpus and settings are in the dissertation. |
| Manual ground-truth annotations | They are annotations *of* the withheld footage. |
| The homography alternative to the ray/plane lift | Tried during development, not the chapter's method. Shipping both would leave a reader guessing which produced the results. `docs/undistortion-and-geometry.md` says why ray/plane won. |
| A second, approximate EKF; a 3D-Euclidean SORT variant; the batch detection lineage | Superseded implementations from the same trees. One method, one implementation. |
| Anything from the lab's ROS workspace outside the tracker package | Not ours to publish. Nothing here needs it: the dependency set is numpy, scipy, opencv, ultralytics, matplotlib, pymavlink, and the standard library. |

`data/README.md` has the full accounting.

---

## Licence

**AGPL-3.0-or-later.** The detector front end imports Ultralytics YOLO, which is
AGPL-3.0; code that links against it inherits that licence. See `LICENSE` for the
text and `NOTICE` for the third-party dependency list and their licences.

The UBADRON platform, its LiDAR-inertial navigation stack and the raw recordings
belong to TU Berlin and are not covered by this licence. The derived per-frame
pose series and the surveyed geometry under `data/` are published with the
author's permission for his own tracker work; they are data, not code, and the
AGPL above governs the software.
