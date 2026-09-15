# How the frame convention was settled

A short history. The normative statement of the conventions is
[conventions.md](conventions.md); this file records how they were arrived at,
because the reasoning is the useful part and because the bug it documents is the
kind that comes back.

Merged and translated from two Portuguese development notes in the original
tracker tree (`CORREÇÕES_APLICADAS.md` and `REFATORAÇÃO_ENU_PURO.md`). The
originals are not carried over: accented filenames travel badly, and the first of
the two describes a state that the second reverted.

## The bug

Two modules disagreed about which array index was vertical, and neither said so.

- `coordinate_transforms.py` built the camera pose in a frame it did not name,
  in which the vertical was index `[1]`.
- `multi_target_tracker_moving.py` assumed a plain ENU frame and indexed `[2]`
  as vertical throughout: in the ray/plane intersection, in the plane-membership
  check, and in the altitude readout.

So the ray/plane intersection solved for the wrong component, and the sanity
check that a lifted point should lie near the floor compared a *northing* against
a height. The observable symptom was total: **every detection was rejected**, and
the altitude drawn on the overlay was a horizontal coordinate.

## The evidence

A one-off probe printed the camera centre next to the raw telemetry for frame 0:

```
camera_center[0] = 0.886     <- East
camera_center[1] = 0.188     <- ?
camera_center[2] = 1.437     <- ?

raw telemetry: altitude_agl = 0.188 m
```

`camera_center[1]` matched `altitude_agl` exactly. The builder was emitting
`[East, Up, North]`, not `[East, North, Up]`. That single equality is the whole
diagnosis.

## The wrong fix, and then the right one

The first response was to make the consumer match the producer: index `[1]` as
vertical everywhere, rename `ground_z` to `ground_y`, and document the frame as a
bespoke "Tracker World" with Y up. It worked — detections started passing — and
it was the wrong call. It left the repository using a non-standard frame that
disagreed with the telemetry it was fed, with the surrounding robotics
ecosystem, and with the notation of Chapter 2 of the dissertation.

The second pass reverted that and fixed the producer instead. ENU with **Z up**
became the one frame in the codebase:

```
X = East   [0]
Y = North  [1]
Z = Up     [2]     <- the vertical, and the altitude
```

The conversion layer disappeared with it. In the old design the telemetry was ENU,
the tracker was "Tracker World", and every boundary needed a transform. With one
frame the mapping is the identity and there is no boundary to get wrong. Fewer
conversions, fewer places to be inconsistent.

## What holds it in place

The assertion that caught it is a test now:

- `tests/test_frames.py::test_altitude_lands_on_index_two_not_index_one` —
  builds extrinsics from a telemetry sample with a known altitude and asserts it
  comes back at index `[2]`, and explicitly *not* at `[1]`.
- `tests/test_pipeline_numeric.py::test_camera_height_equals_the_recorded_altitude_with_no_mount_offset`
  — the same check against the real recorded telemetry, across several frames.
- `tests/test_frames.py::test_mount_pitches_the_optical_axis_downward` — the
  camera looks below the horizon, which fails loudly if the optical rotation
  chain is rebuilt incorrectly.

The rest of the suite leans on this: the ray/plane round trip, the finite-
difference Jacobian checks and the filter-convergence test all silently assume
the frame is right, and all fail if it is not.

## The lesson worth keeping

The failure was not in any one line of arithmetic. Both modules were internally
consistent; what was missing was a written statement of which index meant what,
and a test that asserted it. [conventions.md](conventions.md) is the first half of
that, and `tests/test_frames.py` is the second.
