"""Validation gate and re-initialization of ``EKFTracker.step``.

The camera sits 1.5 m above the floor, looks along +X and is pitched 10 degrees
down. Pixels are produced by projecting floor points, so a detection of the
predicted point has an NIS near zero and one of a point 5 m to the side is far
outside the gate.
"""

from __future__ import annotations

import numpy as np

from uavtrack.ekf import EKFConfig, EKFTracker
from uavtrack.geometry import CameraIntrinsics, Extrinsics, project_point

INTRINSICS = CameraIntrinsics(
    fx=1592.257037, fy=1513.221924, cx=640.451350, cy=434.127426
)


def camera() -> Extrinsics:
    pitch = np.deg2rad(10.0)
    z_c = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    x_c = np.array([0.0, -1.0, 0.0])
    y_c = np.cross(z_c, x_c)
    R_wc = np.vstack([x_c, y_c, z_c])
    center = np.array([0.0, 0.0, 1.5])
    return Extrinsics(R_wc=R_wc, t_wc=-R_wc @ center)


def pixel(x: float, y: float) -> tuple:
    uv = project_point(np.array([x, y, 0.0]), INTRINSICS, camera())
    assert uv is not None
    return float(uv[0]), float(uv[1])


def make_tracker(**kw) -> EKFTracker:
    cfg = EKFConfig(z_ground=0.0, sigma_init_pos=0.2, sigma_init_vel=0.1, **kw)
    return EKFTracker(INTRINSICS, cfg)


def test_without_gate_every_detection_updates():
    trk = make_tracker()
    extr = camera()
    assert trk.step(pixel(10.0, 0.0), extr, 0.0) == "init"
    trk.predict(0.1)
    assert trk.step(pixel(10.0, 5.0), extr, 0.1) == "update"
    trk.predict(5.0)
    assert trk.step(pixel(10.0, 0.0), extr, 5.1) == "update"


def test_nis_does_not_change_the_state():
    trk = make_tracker()
    extr = camera()
    trk.step(pixel(10.0, 0.0), extr, 0.0)
    state, cov = trk.state.copy(), trk.covariance.copy()
    near = trk.nis(pixel(10.0, 0.0), extr)
    far = trk.nis(pixel(10.0, 5.0), extr)
    assert near is not None and near < 1e-6
    assert far is not None and far > 100.0
    assert np.array_equal(trk.state, state)
    assert np.array_equal(trk.covariance, cov)


def test_gate_rejects_an_outlier():
    trk = make_tracker(gate_threshold=9.21)
    extr = camera()
    trk.step(pixel(10.0, 0.0), extr, 0.0)
    trk.predict(0.1)
    assert trk.step(pixel(10.0, 0.0), extr, 0.1) == "update"
    state = trk.state.copy()
    trk.predict(0.1)
    predicted = trk.state.copy()
    assert trk.step(pixel(10.0, 5.0), extr, 0.2) == "reject"
    assert trk.last_action == "reject"
    assert np.array_equal(trk.state, predicted)
    assert np.allclose(predicted[:2], state[:2], atol=0.05)
    assert trk.last_debug["nis"] > 9.21


def test_reinit_after_rejections_longer_than_the_gap():
    trk = make_tracker(gate_threshold=9.21, reinit_gap_s=0.5)
    extr = camera()
    trk.step(pixel(10.0, 0.0), extr, 0.0)
    actions = []
    for k in range(1, 8):
        trk.predict(0.1)
        actions.append(trk.step(pixel(10.0, 5.0), extr, 0.1 * k))
    assert actions[:5] == ["reject"] * 5
    assert actions[5] == "reinit"
    assert np.allclose(trk.state[:2], [10.0, 5.0], atol=1e-6)
    assert actions[6] == "update"


def test_reinit_after_no_detection_for_longer_than_the_gap():
    trk = make_tracker(gate_threshold=9.21, reinit_gap_s=0.5)
    extr = camera()
    trk.step(pixel(10.0, 0.0), extr, 0.0)
    trk.predict(0.8)
    assert trk.step(pixel(12.0, 3.0), extr, 0.8) == "init"
    assert np.allclose(trk.state[:2], [12.0, 3.0], atol=1e-6)
    assert np.allclose(trk.state[2:], 0.0)


def test_short_gap_keeps_the_track():
    trk = make_tracker(gate_threshold=9.21, reinit_gap_s=0.5)
    extr = camera()
    trk.step(pixel(10.0, 0.0), extr, 0.0)
    trk.predict(0.4)
    assert trk.step(pixel(10.0, 0.0), extr, 0.4) == "update"
