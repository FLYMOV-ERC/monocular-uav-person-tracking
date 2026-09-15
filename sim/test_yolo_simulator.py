"""Smoke test for the synthetic detector.

Worked example: a level camera at the origin, a target 5 m along the optical
axis, no distortion and no pixel noise.  The projected box must be centred on
the principal point, and its height must bracket the analytic pinhole
prediction ``f * H / depth``.

Run with ``pytest sim/test_yolo_simulator.py``, or directly as a script.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_simulator import YOLOSimulator  # noqa: E402

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
FOCAL = 600.0
OBJECT_HEIGHT = 1.5
OBJECT_RADIUS = 0.5
DEPTH = 5.0

# World-to-optical rotation for a level camera whose optical axis points along
# world +x (the R_BODY_TO_OPTICAL_LEVEL convention of uavtrack.frames).
R_WORLD_TO_OPTICAL = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ]
)

# Target mid-height point, on the optical axis at DEPTH metres.
TARGET = np.array([DEPTH, 0.0, 0.0])


def _simulator(noise_std: float = 0.0) -> YOLOSimulator:
    K = np.array(
        [
            [FOCAL, 0.0, IMAGE_WIDTH / 2.0],
            [0.0, FOCAL, IMAGE_HEIGHT / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return YOLOSimulator(
        object_radius=OBJECT_RADIUS,
        object_height=OBJECT_HEIGHT,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        K=K,
        dist_coeffs=np.zeros(5),
        noise_std=noise_std,
        rng=np.random.default_rng(0),
    )


def test_box_is_centred_on_the_principal_point():
    detections = _simulator().detect([TARGET], R_WORLD_TO_OPTICAL, np.zeros(3))
    assert len(detections) == 1
    centre = detections[0]["center"]
    assert abs(centre[0] - IMAGE_WIDTH / 2.0) < 1e-3
    assert abs(centre[1] - IMAGE_HEIGHT / 2.0) < 1e-3


def test_box_height_brackets_the_pinhole_prediction():
    x1, y1, x2, y2 = _simulator().detect(
        [TARGET], R_WORLD_TO_OPTICAL, np.zeros(3)
    )[0]["bbox"]

    # The nearest rim points sit at depth (DEPTH - OBJECT_RADIUS) and the
    # farthest at (DEPTH + OBJECT_RADIUS), so the box height falls between the
    # two pinhole predictions.
    far = FOCAL * OBJECT_HEIGHT / (DEPTH + OBJECT_RADIUS)
    near = FOCAL * OBJECT_HEIGHT / (DEPTH - OBJECT_RADIUS)
    assert far <= (y2 - y1) <= near

    # Width comes from the cylinder's apparent diameter.
    assert 0.0 < (x2 - x1) <= FOCAL * 2.0 * OBJECT_RADIUS / (DEPTH - OBJECT_RADIUS)


def test_bottom_center_is_on_the_lower_edge():
    detection = _simulator().detect([TARGET], R_WORLD_TO_OPTICAL, np.zeros(3))[0]
    assert detection["bottom_center"][1] == detection["bbox"][3]
    assert detection["bottom_center"][0] == detection["center"][0]


if __name__ == "__main__":
    test_box_is_centred_on_the_principal_point()
    test_box_height_brackets_the_pinhole_prediction()
    test_bottom_center_is_on_the_lower_edge()
    print("sim/test_yolo_simulator.py: all checks passed")
