# Coordinate frames and the camera mount

**This file is normative.** Every number and rotation in this repository follows
it. The reference implementation is `src/uavtrack/frames.py`; if the two ever
disagree, that is a bug in one of them.

Three different camera-mount conventions appear across the original development
trees. They are reconciled here, once, against Chapter 6 of the dissertation
("Experimental Platform"), which is the record of what was actually flown.

---

## 1. The three frames

### World, `W` — ENU

| axis | direction | index |
|---|---|---|
| `x` | East | `[0]` |
| `y` | North | `[1]` |
| **`z`** | **Up** | **`[2]`** |

`z` is the vertical. `camera_center[2]` is a height. This is laboured because it
was got wrong once (see [coordinate-frames.md](coordinate-frames.md)), and
`tests/test_frames.py` asserts it.

The ground plane is the horizontal plane `z = z_ground`. What `z_ground` is
depends on where the vertical origin was put — see §4.

### Body, `B` — FLU

| axis | direction |
|---|---|
| `x` | forward |
| `y` | left |
| `z` | up |

This is the ROS/ENU-referenced body convention. The navigation solution's
quaternion is the **body-to-world** rotation, and
`uavtrack.frames.quaternion_to_rotation_matrix(qx, qy, qz, qw)` returns exactly
that (note the `x, y, z, w` component order).

### Optical, `O` — OpenCV

| axis | direction |
|---|---|
| `x` | right in the image |
| `y` | down in the image |
| `z` | forward, along the optical axis |

Pixels come out as `u = fx·X/Z + cx`, `v = fy·Y/Z + cy`, which is the pinhole
model of Eq. (6.3). Depth is `Z`, and it must be positive for a point to be in
front of the camera.

---

## 2. The camera mount

From Chapter 6, "Experimental Platform":

> The camera is rigidly mounted in an underslung pod, **0.21 m below the body
> origin** and **pitched 10° downward** from the horizontal.

In the FLU body frame that is

```python
offset_body = (0.0, 0.0, -0.21)   # metres, z is up, so "below" is negative
pitch_deg   = 10.0                # positive looks down
```

These are `uavtrack.frames.DEFAULT_CAMERA_DROP_M` and
`DEFAULT_CAMERA_PITCH_DEG`, and they are the defaults of
`uavtrack.frames.CameraMount`.

### The rotation chain, exactly

A level FLU body maps onto the optical axes by

```
R_BODY_TO_OPTICAL_LEVEL = [[ 0, -1,  0],
                           [ 0,  0, -1],
                           [ 1,  0,  0]]
```

which sends body `x` (forward) to optical `z` (forward), body `y` (left) to
optical `−x`, and body `z` (up) to optical `−y` (down is `+y` in the image).

The downward tilt is applied **in the optical frame**, about its `x` axis
(pointing right), so a positive angle rotates the optical `z` axis downward:

```
R_body_to_optical = R_x(pitch) @ R_BODY_TO_OPTICAL_LEVEL
```

Check: with `pitch = 10°`, the optical axis expressed back in body coordinates is
`R_body_to_optical.T @ [0,0,1] = (cos 10°, 0, −sin 10°) = (0.985, 0, −0.174)` —
forward and down. `tests/test_frames.py::test_mount_pitches_the_optical_axis_downward`
pins this.

### Composing with the platform pose

With `p_body` the body origin in the world frame and `R_bw` the body-to-world
rotation:

```
camera_center = p_body + R_bw @ offset_body
R_wc          = R_body_to_optical @ R_bw.T          # world -> optical
t_wc          = -R_wc @ camera_center
```

so that `p_optical = R_wc @ X_world + t_wc`. That is
`uavtrack.frames.camera_extrinsics`, and everything downstream — the ray/plane
lift, the measurement Jacobian, the extrinsic Jacobian — consumes `(R_wc, t_wc,
camera_center)` and nothing else.

### What was reconciled

Three conventions existed in the source trees. All are superseded by the above:

| Source | Said | Verdict |
|---|---|---|
| `tracker/ekf_tracker.py` | `t_cam2body = [-0.21, 0, 0]`, comment "camera mounted 21 cm below drone body" | Right magnitude, wrong axis: 0.21 m along body `x` is *forward*, not below. |
| `multi-target-tracking.py` | `t_cam2body = [0.135, 0, 0.09]`, `alpha = −10°`, with an FRD-style optical chain | A different offset entirely, and an FRD body frame inconsistent with the ENU-referenced quaternion. |
| `tracker.ipynb` | `T_body2cam` with translation `[−0.1, 0, 0]` | Placeholder used while developing the symbolic derivation. |
| `tracker/geometry.py` | `pitch_deg = 10.0`, no offset at all | Correct tilt, missing the pod. |

The offset is small — 0.21 m against ground-plane errors of order a metre
(Table 6.1) — so this is a correctness fix rather than a change that would move
the published numbers.

### Where the mount does *not* apply

The fixed-camera recordings (`data/stationary/`) were not flown. Their
`position.txt` records the **camera** position directly, so
`StaticExtrinsicsProvider` defaults to a mount with **zero** body offset and
takes the tilt from the file. Same rotation chain, no pod.

---

## 3. Pose perturbations

The pose uncertainty `Sigma` is a 6×6 covariance in `se(3)` coordinates
`xi = [delta_theta (3), delta_t (3)]` — **rotation first, translation second** —
under the *left* perturbation `T~ = exp(xi^) T`. With that convention

```
d p_optical / d xi = [ -[p_optical]_x   I_3 ]      (Eq. 6.8)
J_ext = J_pi @ [ -[p_optical]_x   I_3 ]            (Eq. 6.9)
```

`uavtrack.ekf.compute_extrinsics_jacobian` implements it; the block order is
part of the contract, so a `Sigma` loaded from a file with the opposite ordering
will be silently wrong. `notebooks/ekf_jacobian_derivation.ipynb` derives it and
shows how it differs from the naive Euler-angle derivative;
`tests/test_pipeline_numeric.py` checks it against finite differences.

---

## 4. Site constants

These are properties of the recordings, not of the method. They are named
explicitly here because they leaked into defaults all over the original code.

**`z_ground = −0.56` m.** The TU Berlin navigation origin sits 0.56 m above the
sports-hall floor, so in the navigation frame's own coordinates the floor is at
`z = −0.56`. This only applies when you use `position_enu['z']` as the vertical
coordinate. The default path uses `altitude_agl` instead — a height above the
ground measured by the downward rangefinder — in which case the floor is at
`z = 0` and the constant does not appear. `TelemetryPoseProvider(...,
use_altitude_agl=True)` is the default; `--no-altitude-agl` on the scripts
selects the other.

**Camera height 1 m, fixed-camera recordings.** `position.txt` says
`position: x = 0, y = 0, z = -1` in a down-positive frame, so the camera was one
metre above the floor and `z_ground = 0`.

Both of the above cases therefore put the floor at `z = 0`, and that is what
`EKFConfig.z_ground` and every script's `--z-ground` default to. `−0.56` is
needed only on the `--no-altitude-agl` path. Set it explicitly all the same: it
is a property of the recording, and a wrong value is a silent metre-scale bias
rather than an error.

**Person height 1.7 m.** Recorded in `position.txt` as the surveyed target size.
The tracker itself does not use it: the foot pixel is lifted to the floor plane,
not the target's mid-height. It matters for the simulators, where the target is a
cylinder, and for reading the ground truth.

**Intrinsics.** `fx = 1592.257037`, `fy = 1513.221924`, `cx = 640.451350`,
`cy = 434.127426`, at 1280×960 (Chapter 6 quotes these rounded to `1592.3`,
`1513.2`, `640.5`, `434.1`). Plumb-bob distortion
`[k1, k2, p1, p2, k3] = [−0.494101, 0.262606, 0.000923, −0.002056, 0]`. Both are
in `uavtrack.cli` as `DEFAULT_INTRINSICS` and `DEFAULT_DIST_COEFFS`. The camera
is a Raspberry Pi Global Shutter module (Sony IMX296) with a 6 mm C-mount lens.

---

## 5. Known inconsistencies, stated rather than papered over

**The `position.txt` header is self-contradictory.** It reads

```
frame: x forward, y left, z down (body frame)
```

which is not a right-handed frame: `y` left implies `z` up. What the numbers
unambiguously encode is a **downward-positive `z`** (`z = -1` is one metre up),
and that is all `PositionTxtParser` relies on. The horizontal sign convention for
`y` in those files is **unknown**; both surveyed targets have `y ≥ 0`, so nothing
in the repository depends on it. It is exposed rather than guessed.

**NED appears in one place.** `tools/rosbag/rosbag_sqlite.py` decodes PX4's
`vehicle_local_position`, which is NED (x North, y East, z Down) — *not* the ENU
used everywhere else. That reader is a generic bag utility; the telemetry path
that actually feeds the tracker (`tools/rosbag/extract_telemetry.py`) reads the
ASPN topic, which is already ENU. Do not mix the two without converting.

**`Sigma` was never measured.** Section 6.2.4 is explicit: the onboard
LiDAR-inertial solution publishes a pose but no covariance, so `Sigma` is modelled
as constant and isotropic, `sigma_pose² · I₆`, with the single variance calibrated a
posteriori from the NIS (`sigma_pose² = 1.5e-5`). The isotropy is a modelling convenience, not a
claim about the navigation system. The source scripts disagreed on the value
(0.5, 0.1, and an arbitrary matrix from a CLI flag). `--sigma-pose` takes the
standard deviation and defaults to `3.87e-3`, the square root of the calibrated
variance, and `--extrinsics-cov` accepts a real 6×6 matrix for anyone whose
estimator does publish one.
