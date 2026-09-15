# Undistortion, and why the geometry is a ray/plane intersection

Two decisions in the measurement path that are easy to skip and expensive to get
wrong. Rewritten from a development note in the original tree, reconciled with
the code that actually ships.

## 1. Undistortion is not optional

The measurement model (Eq. 6.3) is the **distortion-free** pinhole map. The
detector, however, reports pixels in the raw image, which the lens has bent. If
the raw pixel is fed straight into the model, the model is being asked to invert
a projection that never happened.

This camera is strongly barrelled: `k1 = −0.494`. The displacement is small near
the principal point and grows toward the edges, and after the ray/plane lift it
becomes a metric error that also grows with range. Skipping the step costs on the
order of a metre for a target near the image border, which is the same size as
the entire error budget the method achieves (Table 6.1: a median of 1.05 m for
the unfiltered lift). It is not a refinement.

So every measurement is rectified before it enters the filter, and everything
downstream — `H`, `J_ext`, the ray/plane intersection — operates in the rectified
image.

### The model

The plumb-bob (Brown–Conrady) model maps ideal normalised coordinates
`(x_u, y_u)` to distorted ones:

```
r² = x_u² + y_u²
x_d = x_u (1 + k1 r² + k2 r⁴ + k3 r⁶) + 2 p1 x_u y_u + p2 (r² + 2 x_u²)
y_d = y_u (1 + k1 r² + k2 r⁴ + k3 r⁶) + p1 (r² + 2 y_u²) + 2 p2 x_u y_u
```

with `[k1, k2, p1, p2, k3] = [−0.494101, 0.262606, 0.000923, −0.002056, 0]` for
this calibration (`uavtrack.cli.DEFAULT_DIST_COEFFS`).

What we need is the *inverse*: given the distorted pixel the detector reported,
recover the ideal one. There is no closed form, so it is solved iteratively.

### What actually runs

`uavtrack.geometry.undistort_pixels` wraps `cv2.undistortPoints` with `P=K`,
which returns the result in pixel units rather than normalised coordinates.
OpenCV solves the inversion by fixed-point iteration internally.

An earlier version of this note described a hand-written five-iteration
fixed-point solver. That implementation is not what ships and is not carried
over: OpenCV's is the same algorithm, better tested, and already a dependency.
The two agree to well under a pixel on this calibration. The note is kept because
the *model* above is what you need to understand either of them.

Only the foot pixel is undistorted, not the whole frame. Rectifying every image
would cost a resample per frame and buy nothing: the filter consumes one point
per detection.

## 2. Ray/plane intersection, not homography

A ground plane and a pinhole camera admit two ways to get from a pixel to a
metric position.

**Homography.** Fit the 3×3 plane-to-image homography and invert it. One matrix
multiply per point, and it is the traditional answer.

**Ray/plane intersection.** Back-project the pixel to a ray in the world frame
and intersect it with `z = z_ground`:

```
d_o = K⁻¹ [u, v, 1]ᵀ            ray in the optical frame
r_w = R_wcᵀ d_o                 ray in the world frame
C_w = −R_wcᵀ t_wc               camera centre in the world frame
λ   = (z_ground − C_w.z) / r_w.z
X_w = C_w + λ r_w               valid when |r_w.z| > 0 and λ > 0
```

This repository uses the second, exclusively
(`uavtrack.geometry.ray_ground_intersection`, Eq. 6.4). The reasons:

- **The homography has to be rebuilt every frame.** It depends on the camera
  pose, and this camera is on a freely manoeuvring quadrotor. Whatever is saved
  per point is spent re-deriving the matrix per frame.
- **The degenerate cases are explicit.** `r_w.z ≈ 0` means the ray is parallel to
  the floor; `λ ≤ 0` means the intersection is behind the camera, which is what a
  detection above the horizon produces. Both are single readable conditions with
  a clear geometric meaning, and both return `None` rather than a plausible wrong
  number. Inverting a near-singular homography does not fail as legibly.
- **It generalises.** Intersecting a different plane, or a mesh, is a change of
  one line. The homography is tied to one plane by construction.
- **It is the same seventeen lines the reader can check by hand.** The whole
  method rests on this step, so it should be inspectable.

That last point is the real argument. The homography route was tried during
development and is not carried over; keeping both would leave a reader guessing
which one produced the results.

### Rejecting a bad lift

A lift can succeed arithmetically and still be nonsense. `scripts/track_multi_target.py`
applies two cheap checks before a detection is allowed to start or update a
track:

- the lifted point must be within `--max-distance` of the camera (default 50 m);
- it must lie on the constrained plane to within 20 cm — which it does by
  construction, so this catches numerical trouble rather than modelling error.

Section 6.3.2 describes a third and much sharper test, used when *reporting*
accuracy rather than when tracking: a detection counts as a view of the target
only if its ray meets the floor ahead of the camera, lands no more than 2 m
outside the surveyed mat, and at least one surveyed corner of the mat projects
inside the image. That test needs the surveyed room geometry, which is not
shipped here, so it lives in the dissertation's analysis rather than in this
code.

## 3. Reprojection as a sanity check

The cheapest available check on a calibration is the round trip: lift a pixel to
the ground plane, project it back, compare. `uavtrack.geometry.project_point` is
the return leg, and
`tests/test_frames.py::test_projection_and_ray_lift_are_inverse_on_the_ground_plane`
asserts the round trip closes to 1e-6 m.

On real data the round trip will not close exactly, and the residual is
informative: a few pixels means the intrinsics and the pose are consistent;
tens of pixels means one of them is not, and the usual culprit is the camera
pose — the mount convention, or the temporal synchronisation of
Section 6.2.5 — rather than the intrinsics.
