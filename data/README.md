# Data shipped with this repository

Almost nothing. This directory holds the few small, non-visual artefacts that
the code needs in order to be readable and testable.

## Provenance

Stated plainly, because these files are derived from someone else's flights and
the repository should not leave that implicit.

The **UBADRON** platform, its **LiDAR-inertial navigation stack** and the **raw
recordings** belong to **TU Berlin** — the Chair of Flight Guidance and Air
Transport, UBASWARM project, internal designation FF / `project_faf2`. They are
not this repository's to license.

What ships here is:

- a **derived per-frame pose series** (`altitude_agl`, `position_enu`,
  `velocity_enu`, `quaternion`) computed from those recordings by the navigation
  stack and resampled onto the video frames;
- **hand-surveyed ground-truth geometry** of the two fixed-camera recordings;
- the **rosbag2 manifests** of the two flight recordings — topic names, message
  types and counts, no payloads.

These are published with the author's permission, covering his own tracker work.
**Raw imagery, video and rosbags are not redistributed**, nor is the LiDAR
point-cloud map of the hall, nor the manual ground-truth annotations.

## What is here

```
data/
├── stationary/11_4m/position.txt        195 B   surveyed ground truth
├── stationary/22_2m/position.txt        261 B   surveyed ground truth
├── rosbag_metadata/flying_1/metadata.yaml  5 KB rosbag2 manifest
├── rosbag_metadata/flying_2/metadata.yaml  5 KB rosbag2 manifest
└── telemetry/flying_1_telemetry_sync.json  1.1 MB  platform pose, per frame
```

### `stationary/*/position.txt`

The on-site record of the two fixed-camera recordings, verbatim. Four lines of
plain text each:

```
frame: x forward, y left, z down (body frame)
cam: 10 degrees tilted downwards (from forward perspective)
position: x = 0, y = 0, z = -1

person: x = 11.4, y = 0, z= -1 to 0.7 (1.7m person size)
```

`position` is the **camera** position in a frame whose `z` points down, so
`z = -1` means one metre above the floor. `person` is the surveyed target: this
is the number the ray/plane lift is checked against, and the 1.7 m size is the
known-height assumption the monocular geometry rests on. The 22.2 m file adds a
second target (`person corner: x = 22.2, y = 5.7`), which is the ground truth for
multi-target association.

They are kept verbatim because they *are* the primary record. Parsed by
`uavtrack.static_extrinsics.PositionTxtParser`.

A caveat on the first line, repeated from `docs/conventions.md`: "x forward, y
left, z down" is not a right-handed convention as written. What the numbers
unambiguously encode is a downward-positive `z`, and that is all the parser
relies on. The horizontal sign convention for `y` in these files is **unknown**;
both surveyed targets have `y >= 0`, so nothing here currently depends on it.

### `rosbag_metadata/*/metadata.yaml`

The rosbag2 manifests of the two flight recordings: topic names, message types,
message counts, start time and duration. No payloads. They are included because
they document what the campaign actually recorded — including which topics
`tools/rosbag/extract_telemetry.py` decodes (`/kiss/aspnpvt` for
position/velocity/attitude, `/fmu/out/distance_sensor` for altitude AGL) — and
because they let you check a bag of your own against the layout the extractor
expects.

### `telemetry/flying_1_telemetry_sync.json`

The derived per-frame platform pose for the `flying_1` recording: 3,038 frames,
one entry per video frame, as produced by `tools/rosbag/extract_telemetry.py`
and consumed by `uavtrack.telemetry.TelemetryPoseProvider`.

```json
{"frame_id": 0,
 "timestamp": 1762520379.5999825,
 "telemetry": {"altitude_agl": 0.188,
               "position_enu": {"x": 0.886, "y": 1.437, "z": -0.107},
               "velocity_enu": {"x": 0.708, "y": 0.706, "z": -0.005},
               "quaternion":   {"x": -0.093, "y": 0.084, "z": 0.012, "w": -0.005}}}
```

It is **drone pose only** — position, velocity, attitude quaternion and altitude
above ground. It contains no imagery, no target positions and nothing about any
person. It was filtered down to exactly those four fields from the extractor's
output; the redundant roll/pitch/yaw fields, which are just the quaternion
re-expressed, were dropped.

It is here so that `tests/test_pipeline_numeric.py` can exercise the navigation
branch on real recorded poses rather than on synthetic ones, and so that
`scripts/track_multi_target.py --mode moving` has something to run against if
you supply your own video.

## What is deliberately not here

| Not shipped | Why |
|---|---|
| The flight and fixed-camera videos (`stream.mp4`, ~530 MB) | Person footage. Not redistributable, and the repository bars video and person imagery outright. |
| Extracted frames (`frames/*.jpg`, ~17,700 files) | Same. |
| The rosbags themselves (`*.db3`, 27 MB+) | They embed the raw camera stream, and they are TU Berlin flight data. Only the manifests are included. |
| The LiDAR point-cloud map of the hall (`*.lvxraw`) | Lab sensor data, outside the scope of the tracker code. |
| The trained detector weights (`*.pt`, 51 MB) | See the README: the weights are not distributed. Training recipe and datasets are named in Chapter 6. |
| The manual ground-truth annotations behind Table 6.1 | 135 hand-annotated frames of a person walking; they are annotations *of* the withheld footage. |
| Detection caches, rendered outputs, `.npz`/`.npy` run artefacts | Regenerable, and derived from the withheld imagery. |

If you need the recordings, that is a conversation with the UBADRON team at the
Chair of Flight Guidance and Air Transport, TU Berlin — not something this
repository can grant.

To run something end to end with no data at all, use `sim/mot_simulator.py`.
