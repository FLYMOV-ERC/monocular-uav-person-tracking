#!/usr/bin/env python3
"""Closed-loop validation of the ground-plane EKF with no data and no weights.

This is the one executable in the repository that a reader without the flight
recordings, without the trained detector and without a GPU can run to see the
estimator of Chapter 6 actually work.  It wires

    ObjectSimulator  ->  YOLOSimulator  ->  uavtrack.EKFTracker

into a loop: a target moves at constant velocity, a synthetic detector projects
it through the real intrinsics and distortion coefficients, and the shipped EKF
consumes the resulting pixel.  The filter under test is the *same class* the
tracking scripts use -- ``uavtrack.ekf.EKFTracker`` -- not a re-implementation,
so what the simulation validates is what ships.

The platform is deliberately not static: it translates and yaws, so the
world-to-optical transform changes every step and the extrinsic Jacobian
(Eq. 6.9) is exercised.

Platform-pose error
-------------------
The pose the filter is given is *not* the pose the measurement was generated
from.  The simulator keeps a true platform pose, projects the target through it
to synthesise the pixel, and hands the filter a separately perturbed pose -- the
"navigation solution".  Without that separation there is no pose error for the
extrinsic term to absorb and the ablation below measures nothing.

The perturbation is an ``se(3)`` left-perturbation of the world-to-optical
transform, ordered rotation first then translation, matching
``uavtrack.ekf.compute_extrinsics_jacobian``.  It is drawn from a first-order
Gauss-Markov process (correlation time ``--nav-tau``) rather than white noise,
because a navigation error drifts rather than resampling every frame.  Its
stationary covariance is exactly the ``Sigma`` the filter is given, so the
extrinsic term is being validated against the error it claims to model.

Examples
--------
Default run, printing the error and NIS summary::

    python sim/mot_simulator.py --no-plot

The "pose off" ablation of Section 6.3.3, which drops the middle term of
Eq. (6.10) while leaving the pose error in place::

    python sim/mot_simulator.py --no-plot --pose-off
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running this file directly from a checkout without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from object_simulator import ObjectSimulator  # noqa: E402
from yolo_simulator import YOLOSimulator  # noqa: E402

from uavtrack.ekf import EKFConfig, EKFTracker  # noqa: E402
from uavtrack.frames import CameraMount, camera_extrinsics  # noqa: E402
from uavtrack.geometry import (  # noqa: E402
    CameraIntrinsics,
    Extrinsics,
    rotation_matrix_x,
    rotation_matrix_y,
    rotation_matrix_z,
    undistort_pixels,
)


def rotation_matrix_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Body-to-world rotation from roll/pitch/yaw, aeronautical Z-Y-X order."""
    return (
        rotation_matrix_z(yaw) @ rotation_matrix_y(pitch) @ rotation_matrix_x(roll)
    )


def rotation_from_rotvec(v: np.ndarray) -> np.ndarray:
    """Rodrigues: rotation matrix of the rotation vector ``v`` (axis * angle)."""
    v = np.asarray(v, dtype=float).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3)
    k = v / theta
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=float
    )
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def perturb_extrinsics(extr: Extrinsics, xi: np.ndarray) -> Extrinsics:
    """Apply the ``se(3)`` left-perturbation ``xi`` to a world-to-optical pose.

    ``xi`` is ``[delta_theta (3), delta_t (3)]`` -- rotation first, the ordering
    a 6x6 ``Sigma`` must use.  The transform becomes ``exp(xi^) T``, so

        R' = dR R,      t' = dR t + delta_t,

    and the optical-frame point moves as ``p' = dR p + delta_t``, whose
    first-order form ``p - [p]_x delta_theta + delta_t`` is precisely the
    ``dp/dxi`` that ``compute_extrinsics_jacobian`` differentiates.
    """
    xi = np.asarray(xi, dtype=float).reshape(6)
    dR = rotation_from_rotvec(xi[:3])
    return Extrinsics(R_wc=dR @ extr.R_wc, t_wc=dR @ extr.t_wc + xi[3:])


def navigation_error_covariance(att_sigma_rad: float, pos_sigma_m: float) -> np.ndarray:
    """Diagonal 6x6 ``Sigma``: attitude block first, then position.

    Separate scales rather than one isotropic number, because the two channels
    have different units and very different magnitudes in a real LiDAR-inertial
    solution.
    """
    return np.diag(
        np.array(
            [att_sigma_rad**2] * 3 + [pos_sigma_m**2] * 3,
            dtype=float,
        )
    )


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Closed-loop EKF validation against a simulated target and a "
            "simulated detector. Runs with no data and no model weights."
        )
    )
    # Scenario
    parser.add_argument("--steps", type=int, default=600, help="Number of steps.")
    parser.add_argument("--dt", type=float, default=1.0 / 30.0, help="Step, seconds.")
    parser.add_argument(
        "--target-state",
        type=float,
        nargs=4,
        default=[8.0, 0.0, 0.4, 0.3],
        metavar=("X", "Y", "VX", "VY"),
        help="Initial target state [x y vx vy] (m, m/s).",
    )
    parser.add_argument(
        "--object-height", type=float, default=1.7, help="Target height, m."
    )
    parser.add_argument(
        "--object-radius", type=float, default=0.3, help="Target radius, m."
    )
    # Platform
    parser.add_argument(
        "--platform-position",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 6.0],
        metavar=("X", "Y", "Z"),
        help="Initial platform position in the world frame, m.",
    )
    parser.add_argument(
        "--platform-velocity",
        type=float,
        nargs=3,
        default=[0.1, 0.1, 0.0],
        metavar=("VX", "VY", "VZ"),
        help="Platform velocity, m/s.",
    )
    parser.add_argument(
        "--platform-attitude",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("ROLL", "PITCH", "YAW"),
        help="Initial platform attitude, degrees.",
    )
    parser.add_argument(
        "--yaw-rate",
        type=float,
        default=2.0,
        help="Platform yaw rate, deg/s (Chapter 6's yaw sweeps in miniature).",
    )
    parser.add_argument(
        "--camera-pitch-deg",
        type=float,
        default=25.0,
        help=(
            "Downward tilt of the camera mount, degrees. The flight platform "
            "used 10; a larger value keeps the target in frame in this "
            "short-range scenario."
        ),
    )
    # Camera
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument(
        "--dist-coeffs",
        type=float,
        nargs=5,
        default=[0.0, 0.0, 0.0, 0.0, 0.0],
        metavar=("K1", "K2", "P1", "P2", "K3"),
        help="Plumb-bob distortion coefficients used by the simulated detector.",
    )
    # Filter
    parser.add_argument(
        "--noise-std", type=float, default=2.0, help="Detector pixel noise sigma."
    )
    parser.add_argument(
        "--sigma-acc", type=float, default=0.5, help="EKF acceleration intensity."
    )
    # Platform-pose error: the gap between the pose the pixel was generated
    # from and the pose the filter is given.  These same two numbers build the
    # Sigma the filter uses, so model and truth agree by construction.
    parser.add_argument(
        "--nav-att-sigma-deg",
        type=float,
        default=0.3,
        help=(
            "Attitude error of the simulated navigation solution, 1-sigma "
            "degrees. The default is the order of magnitude of a LiDAR-inertial "
            "solution."
        ),
    )
    parser.add_argument(
        "--nav-pos-sigma",
        type=float,
        default=0.05,
        help="Position error of the simulated navigation solution, 1-sigma metres.",
    )
    parser.add_argument(
        "--nav-tau",
        type=float,
        default=0.2,
        help=(
            "Correlation time of the navigation error, seconds. The error is a "
            "first-order Gauss-Markov drift, not white noise. The default is a "
            "couple of LiDAR scan intervals. Raising it makes more of the error "
            "absorbable into the target position, which costs accuracy instead "
            "of consistency; 0 makes the error white."
        ),
    )
    parser.add_argument(
        "--pose-off",
        action="store_true",
        help=(
            "Drop the extrinsic term from S, keeping the pose error itself "
            "(the Section 6.3.3 ablation)."
        ),
    )
    parser.add_argument(
        "--no-undistort",
        action="store_true",
        help=(
            "Feed the raw simulated pixel to the filter instead of undistorting "
            "it first. With non-zero --dist-coeffs this shows what the "
            "plumb-bob step of Section 6.2.2 is worth."
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed.")
    # Output
    parser.add_argument("--no-plot", action="store_true", help="Do not open figures.")
    parser.add_argument(
        "--save-plot", type=Path, help="Write the summary figure to this path."
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict:
    """Run the closed loop; returns a dict of summary statistics."""
    rng = np.random.default_rng(args.seed)

    intr = CameraIntrinsics(
        fx=args.fx,
        fy=args.fy,
        cx=args.image_width / 2.0,
        cy=args.image_height / 2.0,
    )
    mount = CameraMount(pitch_deg=args.camera_pitch_deg, offset_body=np.zeros(3))

    target = ObjectSimulator(
        np.array(args.target_state, dtype=float), args.object_height, args.dt
    )
    detector = YOLOSimulator(
        object_radius=args.object_radius,
        object_height=args.object_height,
        image_width=args.image_width,
        image_height=args.image_height,
        K=intr.matrix(),
        dist_coeffs=np.array(args.dist_coeffs, dtype=float),
        noise_std=args.noise_std,
        rng=rng,
    )

    # The measurement is the box centre, so the constrained plane is the
    # target's mid-height plane rather than the floor.
    z_plane = args.object_height / 2.0
    att_sigma = float(np.deg2rad(args.nav_att_sigma_deg))
    pos_sigma = float(args.nav_pos_sigma)
    nav_cov = navigation_error_covariance(att_sigma, pos_sigma)
    config = EKFConfig(
        sigma_acc=args.sigma_acc,
        sigma_meas_u=args.noise_std,
        sigma_meas_v=args.noise_std,
        sigma_init_pos=5.0,
        sigma_init_vel=1.0,
        z_ground=z_plane,
        extrinsics_cov=None if args.pose_off else nav_cov,
    )
    tracker = EKFTracker(intr, config)

    position = np.array(args.platform_position, dtype=float)
    velocity = np.array(args.platform_velocity, dtype=float)
    roll, pitch, yaw = np.deg2rad(np.array(args.platform_attitude, dtype=float))
    yaw_rate = np.deg2rad(args.yaw_rate)

    def true_extrinsics_now():
        """The pose the target is actually seen from."""
        R_bw = rotation_matrix_zyx(roll, pitch, yaw)
        return camera_extrinsics(position, R_bw, mount)

    # First-order Gauss-Markov navigation error, stationary covariance nav_cov.
    nav_sigma = np.sqrt(np.diag(nav_cov))
    decay = float(np.exp(-args.dt / args.nav_tau)) if args.nav_tau > 0.0 else 0.0
    driving = np.sqrt(max(1.0 - decay * decay, 0.0))
    xi = nav_sigma * rng.standard_normal(6)

    def step_navigation_error():
        """Advance the drift one step and return the current error vector."""
        nonlocal xi
        xi = decay * xi + driving * nav_sigma * rng.standard_normal(6)
        return xi

    def reported_extrinsics(true_extr):
        """What the navigation system publishes: the true pose, perturbed."""
        return perturb_extrinsics(true_extr, xi)

    dist_coeffs = np.array(args.dist_coeffs, dtype=float)
    undistort = (not args.no_undistort) and bool(np.any(dist_coeffs))

    def measurement(detection) -> tuple:
        """Foot/centre pixel fed to the filter, undistorted unless disabled."""
        uv = np.asarray(detection["center"], dtype=float).reshape(1, 2)
        if undistort:
            uv = undistort_pixels(uv, intr, dist_coeffs)
        return float(uv[0, 0]), float(uv[0, 1])

    true_extr = true_extrinsics_now()
    detections = detector.detect(
        [target.get_position_3d()], true_extr.R_wc, true_extr.t_wc
    )
    if not tracker.reset(measurement(detections[0]), reported_extrinsics(true_extr)):
        raise SystemExit(
            "Initialisation failed: the target does not project in front of the "
            "camera. Adjust --platform-position / --camera-pitch-deg."
        )

    n = int(args.steps)
    gt_hist = np.zeros((n, 4))
    est_hist = np.zeros((n, 4))
    plat_hist = np.zeros((n, 3))
    nis_hist = np.full(n, np.nan)
    pose_err_hist = np.zeros((n, 6))
    updates = 0

    for i in range(n):
        target.update()
        position = position + velocity * args.dt
        yaw += yaw_rate * args.dt

        tracker.predict(args.dt)
        true_extr = true_extrinsics_now()
        # The pixel comes from the true pose; the filter is told the perturbed one.
        detections = detector.detect(
            [target.get_position_3d()], true_extr.R_wc, true_extr.t_wc
        )
        step_navigation_error()
        if tracker.update(measurement(detections[0]), reported_extrinsics(true_extr)):
            updates += 1
            nis_hist[i] = tracker.last_debug["nis"]

        gt_hist[i] = target.state
        est_hist[i] = tracker.state
        plat_hist[i] = position
        pose_err_hist[i] = xi

    error = np.linalg.norm(est_hist[:, :2] - gt_hist[:, :2], axis=1)
    finite_nis = nis_hist[np.isfinite(nis_hist)]
    stats = {
        "steps": n,
        "updates": updates,
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "median_error_m": float(np.median(error)),
        "final_error_m": float(error[-1]),
        "mean_nis": float(finite_nis.mean()) if finite_nis.size else float("nan"),
        "median_nis": float(np.median(finite_nis)) if finite_nis.size else float("nan"),
        "undistort": undistort,
        "nav_att_rms_deg": float(
            np.rad2deg(np.sqrt(np.mean(pose_err_hist[:, :3] ** 2)))
        ),
        "nav_pos_rms_m": float(np.sqrt(np.mean(pose_err_hist[:, 3:] ** 2))),
        "history": {
            "ground_truth": gt_hist,
            "estimate": est_hist,
            "platform": plat_hist,
            "error": error,
            "nis": nis_hist,
            "pose_error": pose_err_hist,
        },
    }
    return stats


def plot(stats: dict, args: argparse.Namespace) -> None:
    import matplotlib

    # Writing a file is a headless operation: select a non-interactive backend
    # whenever --save-plot is given, with or without --no-plot.  Selecting an
    # interactive one here and then calling plt.show() blocks forever on a
    # machine with no display, and blocks until the window is closed on one
    # with a display.
    headless = args.save_plot is not None or args.no_plot
    if headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = stats["history"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.plot(h["ground_truth"][:, 0], h["ground_truth"][:, 1], label="ground truth")
    ax.plot(h["estimate"][:, 0], h["estimate"][:, 1], "--", label="EKF estimate")
    ax.plot(h["platform"][:, 0], h["platform"][:, 1], ":", label="platform")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Trajectories")
    ax.legend()
    ax.axis("equal")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(h["error"])
    ax.set_xlabel("step")
    ax.set_ylabel("position error [m]")
    ax.set_title(f"Error (RMSE {stats['rmse_m']:.3f} m)")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(h["estimate"][:, 2], label="estimated vx")
    ax.plot(h["estimate"][:, 3], label="estimated vy")
    ax.plot(h["ground_truth"][:, 2], "--", label="true vx")
    ax.plot(h["ground_truth"][:, 3], "--", label="true vy")
    ax.set_xlabel("step")
    ax.set_ylabel("velocity [m/s]")
    ax.set_title("Velocity")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.semilogy(h["nis"], ".", markersize=2)
    ax.axhline(2.0, color="tab:green", label="consistent value 2")
    ax.set_xlabel("step")
    ax.set_ylabel("NIS")
    ax.set_title(f"NIS (mean {stats['mean_nis']:.3g})")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if args.save_plot is not None:
        args.save_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save_plot, dpi=140)
        print(f"Figure written to {args.save_plot}")
    if not headless:
        plt.show()
    plt.close(fig)


def main(argv=None) -> int:
    args = parse_args(argv)
    stats = run(args)
    print(f"steps                 : {stats['steps']}")
    print(f"successful updates    : {stats['updates']}")
    print(f"position RMSE         : {stats['rmse_m']:.4f} m")
    print(f"position median error : {stats['median_error_m']:.4f} m")
    print(f"final error           : {stats['final_error_m']:.4f} m")
    print(f"mean NIS              : {stats['mean_nis']:.4g}  (consistent value: 2)")
    print(f"median NIS            : {stats['median_nis']:.4g}")
    print(
        "undistortion          : "
        + ("ON" if stats["undistort"] else "OFF (no distortion, or --no-undistort)")
    )
    print(
        f"pose error injected   : {stats['nav_att_rms_deg']:.3g} deg RMS attitude, "
        f"{stats['nav_pos_rms_m']:.3g} m RMS position"
    )
    if args.pose_off:
        print("extrinsic term        : OFF (Sigma = 0; pose error still present)")
    else:
        print(
            "extrinsic term        : ON  (Sigma from "
            f"{args.nav_att_sigma_deg:g} deg / {args.nav_pos_sigma:g} m)"
        )
    if not args.no_plot or args.save_plot is not None:
        plot(stats, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
