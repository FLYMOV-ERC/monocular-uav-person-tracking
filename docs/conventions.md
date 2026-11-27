# Coordinate frames and the camera mount

Every number and rotation in this repository follows this file. The reference
implementation is `src/uavtrack/frames.py`. If the two disagree, one of them has
a bug.

The original development code used three different camera-mount conventions.
They are reconciled here against the description of the experimental platform
in the dissertation, which records what was actually flown.

---

## 1. The three frames

### World frame `W` (ENU)

| axis | direction | index |
|---|---|---|
| `x` | East | `[0]` |
| `y` | North | `[1]` |
| `z` | Up | `[2]` |

`z` is the vertical, so `camera_center[2]` is a height. This was once got wrong
(see [coordinate-frames.md](coordinate-frames.md)), and `tests/test_frames.py`
now checks it.

The ground plane is the horizontal plane `z = z_ground`. The value of `z_ground`
depends on where the vertical origin is (see section 4).

### Body frame `B` (FLU)

| axis | direction |
|---|---|
| `x` | forward |
| `y` | left |
| `z` | up |

This is the usual ROS body convention with an ENU world. The quaternion of the
navigation solution is the body-to-world rotation, and
`uavtrack.frames.quaternion_to_rotation_matrix(qx, qy, qz, qw)` returns that
rotation (note the `x, y, z, w` order of the components).

### Optical frame `O` (OpenCV)

| axis | direction |
|---|---|
| `x` | right in the image |
| `y` | down in the image |
| `z` | forward, along the optical axis |

Pixels are `u = fx·X/Z + cx` and `v = fy·Y/Z + cy`, the pinhole model. The depth
is `Z`, and it must be positive for a point to be in front of the camera.

---

## 2. The camera mount

From the description of the platform in the dissertation:

> The camera is rigidly mounted in an underslung pod, 0.21 m below the body
> origin and pitched 10° downward from the horizontal.

In the FLU body frame:

```python
offset_body = (0.0, 0.0, -0.21)   # metres, z is up, so "below" is negative
pitch_deg   = 10.0                # positive looks down
```

These are `uavtrack.frames.DEFAULT_CAMERA_DROP_M` and
`DEFAULT_CAMERA_PITCH_DEG`, the defaults of `uavtrack.frames.CameraMount`.

### The rotation chain

A level FLU body maps onto the optical axes by

```
R_BODY_TO_OPTICAL_LEVEL = [[ 0, -1,  0],
                           [ 0,  0, -1],
                           [ 1,  0,  0]]
```

which sends body `x` (forward) to optical `z` (forward), body `y` (left) to
optical `−x`, and body `z` (up) to optical `−y` (in the image, down is `+y`).

The downward tilt is applied in the optical frame, about its `x` axis (pointing
right), so a positive angle turns the optical `z` axis downward:

```
R_body_to_optical = R_x(pitch) @ R_BODY_TO_OPTICAL_LEVEL
```

Check: with `pitch = 10°`, the optical axis in body coordinates is
`R_body_to_optical.T @ [0,0,1] = (cos 10°, 0, −sin 10°) = (0.985, 0, −0.174)`,
forward and down. `tests/test_frames.py::test_mount_pitches_the_optical_axis_downward`
tests this.

### Composing with the platform pose

With `p_body` the body origin in the world frame and `R_bw` the body-to-world
rotation:

```
camera_center = p_body + R_bw @ offset_body
R_wc          = R_body_to_optical @ R_bw.T          # world -> optical
t_wc          = -R_wc @ camera_center
```

so that `p_optical = R_wc @ X_world + t_wc`. This is
`uavtrack.frames.camera_extrinsics`. Everything after it (the ray/plane
projection, the measurement Jacobian and the extrinsic Jacobian) uses only
`(R_wc, t_wc, camera_center)`.

### What was reconciled

The three conventions found in the original code, all replaced by the above:

| Source | What it said | Problem |
|---|---|---|
| `tracker/ekf_tracker.py` | `t_cam2body = [-0.21, 0, 0]`, comment "camera mounted 21 cm below drone body" | Right size, wrong axis: 0.21 m along body `x` is forward, not below. |
| `multi-target-tracking.py` | `t_cam2body = [0.135, 0, 0.09]`, `alpha = −10°`, with an FRD-style optical chain | A different offset, and an FRD body frame that does not match the ENU-referenced quaternion. |
| `tracker.ipynb` | `T_body2cam` with translation `[−0.1, 0, 0]` | Placeholder used while developing the symbolic derivation. |
| `tracker/geometry.py` | `pitch_deg = 10.0`, no offset | Correct tilt, but the pod offset is missing. |

The offset is small, 0.21 m against ground-plane errors of about a metre, so this
corrects the geometry without changing the reported results in any visible way.

### Where the mount does not apply

The fixed-camera recordings (`data/stationary/`) were not flown. Their
`position.txt` gives the camera position directly, so `StaticExtrinsicsProvider`
uses a mount with zero body offset by default and takes the tilt from the file.
The rotation chain is the same, without the pod.

---

## 3. Pose perturbations

The pose uncertainty `Sigma` is a 6×6 covariance in `se(3)` coordinates
`xi = [delta_theta (3), delta_t (3)]`, rotation first and translation second,
under the left perturbation `T~ = exp(xi^) T`. With this convention

```
d p_optical / d xi = [ -[p_optical]_x   I_3 ]
J_ext = J_pi @ [ -[p_optical]_x   I_3 ]
```

`uavtrack.ekf.compute_extrinsics_jacobian` implements it. The order of the blocks
matters: a `Sigma` loaded from a file with the opposite order gives wrong results
without any error. `notebooks/ekf_jacobian_derivation.ipynb` derives the Jacobian
and shows how it differs from a naive Euler-angle derivative, and
`tests/test_pipeline_numeric.py` checks it against finite differences.

---

## 4. Site constants

These belong to the recordings, not to the method. They are listed here because
they had spread into defaults all over the original code.

`z_ground = −0.56` m. The origin of the TU Berlin navigation sits 0.56 m above
the floor of the sports hall, so in navigation coordinates the floor is at
`z = −0.56`. This applies only when `position_enu['z']` is used as the vertical
coordinate. By default the code uses `altitude_agl` instead, the height above the
ground measured by the downward rangefinder, and then the floor is at `z = 0`.
`TelemetryPoseProvider(..., use_altitude_agl=True)` is the default, and
`--no-altitude-agl` on the scripts selects the other option.

Camera height of 1 m in the fixed-camera recordings. `position.txt` says
`position: x = 0, y = 0, z = -1` in a frame with `z` down, so the camera was one
metre above the floor and `z_ground = 0`.

In both cases the floor is at `z = 0`, which is the default of
`EKFConfig.z_ground` and of `--z-ground` in every script. `−0.56` is needed only
with `--no-altitude-agl`. Still, set it explicitly: it depends on the recording,
and a wrong value gives a bias of up to a metre without any error message.

Person height of 1.7 m. `position.txt` records it as the surveyed target size.
The tracker does not use it, since the foot pixel is projected onto the floor and
not onto the middle of the person. It is used by the simulators, where the target
is a cylinder, and when reading the ground truth.

Intrinsics. `fx = 1592.257037`, `fy = 1513.221924`, `cx = 640.451350`,
`cy = 434.127426`, at 1280×960 (rounded in the dissertation to `1592.3`,
`1513.2`, `640.5`, `434.1`). Plumb-bob distortion
`[k1, k2, p1, p2, k3] = [−0.494101, 0.262606, 0.000923, −0.002056, 0]`. Both are
in `uavtrack.cli` as `DEFAULT_INTRINSICS` and `DEFAULT_DIST_COEFFS`. The camera
is a Raspberry Pi Global Shutter module (Sony IMX296) with a 6 mm C-mount lens.

---

## 5. Known inconsistencies

The `position.txt` header contradicts itself. It reads

```
frame: x forward, y left, z down (body frame)
```

which is not a right-handed frame, since `y` left implies `z` up. What the
numbers clearly encode is a `z` that is positive downward (`z = -1` is one metre
up), and that is all `PositionTxtParser` relies on. The horizontal sign of `y` in
those files is unknown. Both surveyed targets have `y ≥ 0`, so nothing in the
repository depends on it, and the code does not guess it.

NED appears in one place. `tools/rosbag/rosbag_sqlite.py` decodes PX4's
`vehicle_local_position`, which is NED (x North, y East, z Down), not the ENU used
everywhere else. That reader is a generic bag tool. The telemetry path that feeds
the tracker (`tools/rosbag/extract_telemetry.py`) reads the ASPN topic, which is
already ENU. Do not mix the two without converting.

`Sigma` was never measured. The onboard navigation publishes a pose but no
covariance, so `Sigma` is modelled as constant and isotropic,
`sigma_pose² · I₆`, with the single variance calibrated afterwards from the NIS
(`sigma_pose² = 1.5e-5`). The isotropy is a modelling choice, not a claim about
the navigation system. The original scripts disagreed on the value (0.5, 0.1,
and an arbitrary matrix from a CLI flag). `--sigma-pose` takes the standard
deviation and defaults to `3.87e-3`, the square root of the calibrated variance,
and `--extrinsics-cov` accepts a full 6×6 matrix for navigation systems that do
publish one.
