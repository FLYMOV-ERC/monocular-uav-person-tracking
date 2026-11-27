# Undistortion, and why the geometry is a ray/plane intersection

Two choices in the measurement path that are easy to skip and costly to get
wrong. Rewritten from a development note in the original code and checked
against the code in this repository.

## 1. Undistortion is needed

The measurement model is the pinhole model without distortion. The detector,
however, reports pixels in the raw image, which the lens has distorted. If the
raw pixel goes straight into the model, the model is asked to invert a projection
that never happened.

This lens has strong barrel distortion, `k1 = −0.494`. The displacement is small
near the principal point and grows toward the edges, and after the ray/plane
projection it becomes a metric error that also grows with range. Skipping the
step costs about a metre for a target near the edge of the image, which is the
size of the whole error of the method (projecting hand-annotated foot pixels
without a filter gives a median of 1.05 m on the flight data). So it is not a
small refinement.

Every measurement is therefore undistorted before it enters the filter, and
everything after that (`H`, `J_ext` and the ray/plane intersection) works in the
undistorted image.

### The model

The plumb-bob (Brown–Conrady) model maps ideal normalized coordinates
`(x_u, y_u)` to distorted ones:

```
r² = x_u² + y_u²
x_d = x_u (1 + k1 r² + k2 r⁴ + k3 r⁶) + 2 p1 x_u y_u + p2 (r² + 2 x_u²)
y_d = y_u (1 + k1 r² + k2 r⁴ + k3 r⁶) + p1 (r² + 2 y_u²) + 2 p2 x_u y_u
```

with `[k1, k2, p1, p2, k3] = [−0.494101, 0.262606, 0.000923, −0.002056, 0]` for
this calibration (`uavtrack.cli.DEFAULT_DIST_COEFFS`).

We need the inverse: from the distorted pixel reported by the detector, recover
the ideal one. There is no closed form, so it is solved iteratively.

### What the code does

`uavtrack.geometry.undistort_pixels` calls `cv2.undistortPoints` with `P=K`,
which returns the result in pixels instead of normalized coordinates. OpenCV
solves the inversion internally by fixed-point iteration.

An earlier version of this note described a hand-written solver with five
fixed-point iterations. It is not included: OpenCV uses the same algorithm, is
better tested, and is already a dependency. The two agree to well under a pixel
on this calibration. The model above is kept because it is what you need to
understand either one.

Only the foot pixel is undistorted, not the whole image. Undistorting every image
would cost a resampling per frame and gain nothing, since the filter uses one
point per detection.

## 2. Ray/plane intersection, not homography

With a ground plane and a pinhole camera, there are two ways to go from a pixel
to a metric position.

Homography: fit the 3×3 homography between the plane and the image and invert
it. One matrix product per point, and the traditional choice.

Ray/plane intersection: back-project the pixel to a ray in the world frame and
intersect it with `z = z_ground`:

```
d_o = K⁻¹ [u, v, 1]ᵀ            ray in the optical frame
r_w = R_wcᵀ d_o                 ray in the world frame
C_w = −R_wcᵀ t_wc               camera center in the world frame
λ   = (z_ground − C_w.z) / r_w.z
X_w = C_w + λ r_w               valid when |r_w.z| > 0 and λ > 0
```

This repository uses only the second one
(`uavtrack.geometry.ray_ground_intersection`), for these reasons:

- The homography would have to be rebuilt at every frame. It depends on the
  camera pose, and the camera is on a quadrotor that moves freely. What is saved
  per point is spent rebuilding the matrix per frame.
- The degenerate cases are explicit. `r_w.z ≈ 0` means the ray is parallel to
  the floor, and `λ ≤ 0` means the intersection is behind the camera, which is
  what a detection above the horizon gives. Both are simple conditions with a
  clear geometric meaning, and both return `None` instead of a plausible but
  wrong number. Inverting a nearly singular homography does not fail as clearly.
- It extends easily. Intersecting another plane, or a mesh, changes one line. The
  homography is tied to one plane.
- It is seventeen lines that a reader can check by hand. The whole method rests
  on this step, so it should be easy to inspect.

The last point is the main one. The homography was tried during development and
is not included, because keeping both would leave a reader unsure which one
produced the results.

### Rejecting a bad projection

A projection can be correct arithmetically and still make no sense.
`scripts/track_multi_target.py` applies two simple checks before a detection can
start or update a track:

- the projected point must be within `--max-distance` of the camera (default
  50 m);
- it must lie on the plane to within 20 cm. It always does by construction, so
  this only catches numerical problems.

A third and much stricter test is used to report accuracy, not to track: a
detection counts as a view of the target only if its ray meets the floor in front
of the camera, lands no more than 2 m outside the surveyed mat, and at least one
surveyed corner of the mat projects inside the image. It needs the surveyed
geometry of the hall, so it is not part of the library. It is
`visibility_mask` in `experiments/cap6-board-revision/cap6_figs_v2.py`.

## 3. Reprojection as a check

The simplest check on a calibration is the round trip: project a pixel onto the
ground plane, project it back, and compare. `uavtrack.geometry.project_point`
does the way back, and
`tests/test_frames.py::test_projection_and_ray_lift_are_inverse_on_the_ground_plane`
checks that the round trip closes to 1e-6 m.

On real data the round trip will not close exactly, and the residual tells you
something. A few pixels means the intrinsics and the pose agree. Tens of pixels
means one of them is wrong, and the usual cause is the camera pose (the mount
convention, or the time synchronization) rather than the intrinsics.
