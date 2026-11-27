# How the frame convention was settled

A short history. The conventions themselves are in [conventions.md](conventions.md).
This file records how they were reached, because the reasoning is useful and
because this kind of bug tends to come back.

It merges and translates two development notes, written in Portuguese, from the
original tracker code (`CORREÇÕES_APLICADAS.md` and `REFATORAÇÃO_ENU_PURO.md`).
The originals are not included: file names with accents cause trouble on some
systems, and the first note describes a state that the second one reverted.

## The bug

Two modules disagreed about which array index was the vertical, and neither one
said so.

- `coordinate_transforms.py` built the camera pose in a frame it did not name,
  in which the vertical was index `[1]`.
- `multi_target_tracker_moving.py` assumed a plain ENU frame and used `[2]` as
  the vertical everywhere: in the ray/plane intersection, in the check that a
  point lies on the plane, and in the altitude shown on screen.

So the ray/plane intersection solved for the wrong component, and the check that
a projected point should lie near the floor compared a northing with a height.
The result was that every detection was rejected, and the altitude drawn on the
video was a horizontal coordinate.

## The evidence

A quick test printed the camera center next to the raw telemetry for frame 0:

```
camera_center[0] = 0.886     <- East
camera_center[1] = 0.188     <- ?
camera_center[2] = 1.437     <- ?

raw telemetry: altitude_agl = 0.188 m
```

`camera_center[1]` was equal to `altitude_agl`. The code was producing
`[East, Up, North]`, not `[East, North, Up]`. That one equality was enough for
the diagnosis.

## The wrong fix, then the right one

The first fix made the consumer match the producer: index `[1]` as the vertical
everywhere, `ground_z` renamed to `ground_y`, and the frame documented as a custom
"Tracker World" with Y up. Detections started to pass, but it was the wrong
choice. The repository was left with a non-standard frame that disagreed with the
telemetry it received, with the usual robotics conventions, and with the notation
of the dissertation.

The second pass reverted that and fixed the producer instead. ENU with Z up
became the only frame in the code:

```
X = East   [0]
Y = North  [1]
Z = Up     [2]     <- the vertical, and the altitude
```

The conversion layer went away with it. In the old design the telemetry was ENU,
the tracker used "Tracker World", and every boundary needed a transform. With a
single frame the mapping is the identity, and there is no boundary to get wrong.

## What keeps it in place

The check that found the bug is now a test:

- `tests/test_frames.py::test_altitude_lands_on_index_two_not_index_one` builds
  the extrinsics from a telemetry sample with a known altitude and checks that it
  comes back at index `[2]`, and not at `[1]`.
- `tests/test_pipeline_numeric.py::test_camera_height_equals_the_recorded_altitude_with_no_mount_offset`
  does the same with the real recorded telemetry, over several frames.
- `tests/test_frames.py::test_mount_pitches_the_optical_axis_downward` checks that
  the camera looks below the horizon, which fails if the optical rotation chain is
  rebuilt the wrong way.

The other tests depend on this too. The ray/plane round trip, the finite-difference
checks of the Jacobians and the filter convergence test all assume that the frame
is right, and all of them fail if it is not.

## What we learned

No single line of arithmetic was wrong. Each module was consistent with itself.
What was missing was a written statement of which index meant what, and a test
that checked it. [conventions.md](conventions.md) is the first part, and
`tests/test_frames.py` is the second.
