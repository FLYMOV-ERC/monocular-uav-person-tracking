# Data included in this repository

Very little. This folder holds a few small, non-visual files that the code needs
to be readable and testable.

## Where the data comes from

These files are derived from flights that belong to someone else, so this is
stated here.

The flight platform (a customized Holybro X500 quadrotor), its LiDAR-inertial
navigation and the raw recordings belong to TU Berlin (Chair of Flight Guidance
and Air Transport, UBASWARM team, internal designation FF / `project_faf2`).
They are not licensed by this repository.

What is included:

- a per-frame pose series (`altitude_agl`, `position_enu`, `velocity_enu`,
  `quaternion`) computed from those recordings by the navigation and resampled
  onto the video frames;
- the surveyed ground-truth geometry of the two fixed-camera recordings;
- the rosbag2 manifests of the two flight recordings (topic names, message types
  and counts, no message contents).

They are published with permission, for the tracker work. Raw images, video and
rosbags are not redistributed, and neither are the LiDAR map of the hall or the
manual ground-truth annotations.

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

The notes taken on site for the two fixed-camera recordings, unchanged. Four
lines of plain text each:

```
frame: x forward, y left, z down (body frame)
cam: 10 degrees tilted downwards (from forward perspective)
position: x = 0, y = 0, z = -1

person: x = 11.4, y = 0, z= -1 to 0.7 (1.7m person size)
```

`position` is the camera position in a frame whose `z` points down, so `z = -1`
means one metre above the floor. `person` is the surveyed target, the value the
ray/plane projection is checked against. The 22.2 m file adds a second target
(`person corner: x = 22.2, y = 5.7`), the ground truth for the multi-target
association.

They are kept unchanged because they are the original record. They are read by
`uavtrack.static_extrinsics.PositionTxtParser`.

A note on the first line, also in `docs/conventions.md`: "x forward, y left,
z down" is not a right-handed frame as written. What the numbers clearly encode
is a `z` that is positive downward, and that is all the parser relies on. The
horizontal sign of `y` in these files is unknown. Both surveyed targets have
`y >= 0`, so nothing here depends on it for now.

### `rosbag_metadata/*/metadata.yaml`

The rosbag2 manifests of the two flight recordings: topic names, message types,
message counts, start time and duration, without the messages. They show what was
recorded in the campaign, including the topics that
`tools/rosbag/extract_telemetry.py` decodes (`/kiss/aspnpvt` for position,
velocity and attitude, `/fmu/out/distance_sensor` for the height above ground).
They also let you compare a bag of your own with the layout the extractor
expects.

### `telemetry/flying_1_telemetry_sync.json`

The per-frame platform pose of the `flying_1` recording: 3,038 frames, one entry
per video frame, written by `tools/rosbag/extract_telemetry.py` and read by
`uavtrack.telemetry.TelemetryPoseProvider`.

```json
{"frame_id": 0,
 "timestamp": 1762520379.5999825,
 "telemetry": {"altitude_agl": 0.188,
               "position_enu": {"x": 0.886, "y": 1.437, "z": -0.107},
               "velocity_enu": {"x": 0.708, "y": 0.706, "z": -0.005},
               "quaternion":   {"x": -0.093, "y": 0.084, "z": 0.012, "w": -0.005}}}
```

It holds only the pose of the drone: position, velocity, attitude quaternion and
height above ground. There are no images, no target positions and nothing about
any person. The extractor output was reduced to these four fields. The roll,
pitch and yaw fields were dropped, since they are the quaternion written another
way.

It is here so that `tests/test_pipeline_numeric.py` can test the navigation
branch on real recorded poses instead of synthetic ones, and so that
`scripts/track_multi_target.py --mode moving` has something to run on if you
provide your own video.

## What is not here

| Not included | Why |
|---|---|
| The flight and fixed-camera videos (`stream.mp4`, ~530 MB) | Footage of people. Not redistributable, and the repository does not hold video or images of people. |
| Extracted frames (`frames/*.jpg`, ~17,700 files) | Same reason. |
| The rosbags (`*.db3`, 27 MB+) | They contain the raw camera stream, and they are TU Berlin flight data. Only the manifests are included. |
| The LiDAR point-cloud map of the hall (`*.lvxraw`) | Lab sensor data, outside the scope of the tracker code. |
| The trained detector weights (`*.pt`, 51 MB) | Not distributed (see the main README for the training data and settings). |
| The manual ground-truth annotations of flight 1 | 135 hand-annotated frames of a person walking, made on the footage that is not distributed. |
| Detection caches, rendered outputs, `.npz`/`.npy` files from runs | Can be regenerated, and are derived from the images that are not distributed. |

For access to the recordings, contact the UBASWARM team at the Chair of Flight
Guidance and Air Transport, TU Berlin. This repository cannot grant it.

To run something end to end with no data at all, use `sim/mot_simulator.py`.
