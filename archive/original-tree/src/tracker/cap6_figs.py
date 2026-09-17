"""Generate the corrected Chapter-6 trajectory and error figures.

Uses the gap-reset filter (verify_ekf.main(reset_gap_s=...)) on the recorded
detections + poses, scored against the independent floorplan GT. Same visual
style as the existing dissertation figures (continuous track colored by flight
time, surveyed tatami perimeter, green GT).
"""
import os, sys, json, io, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_ekf as V
from verify_projection import load, evaluate, project_foot
from single_target_tracking import (
    get_default_params, get_intrinsic_matrix, load_rosbag_poses,
    load_frame_timestamps, sync_frame_to_pose, quaternion_to_rotation_matrix,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "output", "e1b")
DISS = os.path.expanduser("~/dissertation/Cap6")
RESET = 0.5

# surveyed tatami corners (world frame, m)
TATAMI = np.array([[8.918, -1.396], [8.629, 10.628], [19.585, 10.709],
                   [19.900, -1.127], [8.918, -1.396]])


def main():
    params = get_default_params(); K = get_intrinsic_matrix(params)
    with contextlib.redirect_stdout(io.StringIO()):
        (nE, rE, mE, xE), (nP, rP, mP, xP), ekf, proj, gt, upd, updt = \
            V.main(reset_gap_s=RESET)
        pt, pos, quat, frames = load()
        # geometry-only floor: project GT foot directly
        cfg = dict(yaw=0.0, pitch=-10*np.pi/180, roll=0.0, t_cam2body=[0.135, 0, 0.09],
                   ground_z=params.ground_z, latency_ns=int(0.05e9))
        sgeo, egeo, _ = evaluate(cfg, pt, pos, quat, frames, flip=False)
        fts = load_frame_timestamps(os.path.join(ROOT,
              "data/Sportcomplex_hallcd_71125/flying_1/recording/metadata.jsonl"))

    # ---- continuous corrected trajectory (only accepted-update states) ----
    fr_sorted = sorted(upd)
    t0 = fts[fr_sorted[0]]
    traj = np.array([[ (fts[f]-t0)/1e9, upd[f][0], upd[f][1] ] for f in fr_sorted])

    # ---- GT (ordered by frame) ----
    gtfr = sorted(f["frame_idx"] for f in frames)
    gmap = {f["frame_idx"]: (np.array(f["world_xy"]), f["timestamp_ns"]) for f in frames}
    gt_xy = np.array([gmap[f][0] for f in gtfr])
    gt_t = np.array([(gmap[f][1]-t0)/1e9 for f in gtfr])

    # ---- errors: match each GT to nearest corrected estimate within 0.5 s ----
    est_t = traj[:, 0]; est_xy = traj[:, 1:]
    errs = []; et = []
    for f in gtfr:
        tg = (gmap[f][1]-t0)/1e9
        j = int(np.argmin(np.abs(est_t - tg)))
        if abs(est_t[j]-tg) <= 0.5:
            errs.append(np.linalg.norm(est_xy[j]-gmap[f][0])); et.append(tg)
    errs = np.array(errs); et = np.array(et)
    # robust RMSE excluding the two fast-yaw false-positive episodes
    fp = ((et >= 28) & (et <= 45)) | ((et >= 62) & (et <= 78))
    stats = dict(n=int(len(errs)), rmse=float(np.sqrt(np.mean(errs**2))),
                 mean=float(errs.mean()), median=float(np.median(errs)),
                 p90=float(np.percentile(errs, 90)), p95=float(np.percentile(errs, 95)),
                 max=float(errs.max()),
                 rmse_excl_fp=float(np.sqrt(np.mean(errs[~fp]**2))),
                 median_excl_fp=float(np.median(errs[~fp])), n_excl_fp=int((~fp).sum()),
                 geom_rmse=float(sgeo["rmse"]), geom_median=float(sgeo["median"]),
                 geom_max=float(sgeo["max"]))

    # ---- yaw rate over flight time ----
    yaw = np.degrees(np.array([np.arctan2(
        quaternion_to_rotation_matrix(q)[1, 0], quaternion_to_rotation_matrix(q)[0, 0]) for q in quat]))
    pts = (pt - t0)/1e9
    yaw_un = np.unwrap(np.radians(yaw))
    yr = np.abs(np.gradient(np.degrees(yaw_un), pts))
    m = (pts >= traj[0, 0]-1) & (pts <= traj[-1, 0]+1)

    # ---- separate the smooth track from detector false-positive excursions ----
    # physical inlier pass: a person cannot move faster than VMAX; points that
    # imply a higher speed from the last accepted point are detector false
    # positives and are not part of the trajectory.
    VMAX = 4.0
    inl = np.zeros(len(traj), bool); inl[0] = True
    lx, ly, lt = traj[0, 1], traj[0, 2], traj[0, 0]
    for i in range(1, len(traj)):
        dd = np.hypot(traj[i, 1]-lx, traj[i, 2]-ly); ddt = traj[i, 0]-lt
        if ddt > 0 and dd/ddt <= VMAX:
            inl[i] = True; lx, ly, lt = traj[i, 1], traj[i, 2], traj[i, 0]
    tin = traj[inl]; tout = traj[~inl]

    # ============ FIG 1: trajectory ============
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    ax.plot(TATAMI[:, 0], TATAMI[:, 1], "--", color="0.5", lw=1.3, label="Tatami perimeter (surveyed)")
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "-", color="forestgreen", lw=1.0, alpha=0.55, zorder=2)
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "o", color="forestgreen", ms=3.0, label="ground truth (manual)", zorder=3)
    # continuous estimate line through inliers, broken across time gaps / jumps
    seg = np.concatenate([tin[:-1, 1:][:, None], tin[1:, 1:][:, None]], axis=1)
    step = np.linalg.norm(tin[1:, 1:] - tin[:-1, 1:], axis=1)
    dgap = tin[1:, 0] - tin[:-1, 0]
    keep = (step < 1.2) & (dgap < 1.0)
    lc = LineCollection(seg[keep], cmap="autumn_r", norm=plt.Normalize(traj[0, 0], traj[-1, 0]), lw=1.8, zorder=4)
    lc.set_array(tin[:-1, 0][keep]); ax.add_collection(lc)
    ax.scatter(tin[:, 1], tin[:, 2], c=tin[:, 0], cmap="autumn_r", s=7, zorder=5,
               label="EKF estimate (track)")
    if len(tout):
        ax.scatter(tout[:, 1], tout[:, 2], s=9, facecolor="0.75", edgecolor="none",
                   alpha=0.6, zorder=3, label="detector false positives")
    ax.plot(tin[0, 1], tin[0, 2], "^", color="k", ms=10, label="estimate start", zorder=6)
    ax.plot(tin[-1, 1], tin[-1, 2], "s", color="k", ms=8, label="estimate end", zorder=6)
    cb = fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.03); cb.set_label("flight time [s]")
    ax.set_xlabel("East $x$ [m]"); ax.set_ylabel("North $y$ [m]")
    ax.set_title("Estimated track vs. ground truth (raw filter output)")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=7.5)
    ax.set_xlim(5.5, 22.5); ax.set_ylim(-3.5, 12.5)
    fig.tight_layout(); fig.savefig(os.path.join(DISS, "tracking_traj.pdf")); plt.close(fig)

    # ============ FIG 2: errors ============
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a = ax[0]; a.plot(et, errs, "-", color="firebrick", lw=1.5, label="horizontal error")
    a.set_xlabel("flight time [s]"); a.set_ylabel("horizontal error [m]", color="firebrick")
    a.tick_params(axis="y", labelcolor="firebrick"); a.grid(alpha=0.3)
    a.axhline(stats["rmse"], ls="--", color="firebrick", alpha=0.5)
    a2 = a.twinx(); a2.plot(pts[m], yr[m], "-", color="steelblue", lw=1.0, alpha=0.8, label="platform yaw rate")
    a2.fill_between(pts[m], yr[m], color="steelblue", alpha=0.15)
    a2.set_ylabel("platform yaw rate [deg/s]", color="steelblue"); a2.tick_params(axis="y", labelcolor="steelblue")
    a.set_title(f"(a) Error vs. platform rotation (RMSE {stats['rmse']:.2f} m)")
    a.set_zorder(a2.get_zorder()+1); a.patch.set_visible(False)

    b = ax[1]; se = np.sort(errs); cdf = np.arange(1, len(se)+1)/len(se)
    b.plot(se, cdf, "-", color="firebrick", lw=1.8)
    b.axvline(stats["median"], ls=":", color="k", lw=1)
    b.text(stats["median"], 0.05, f" median = {stats['median']:.2f} m", rotation=90, va="bottom", fontsize=8)
    b.axvline(stats["p90"], ls=":", color="k", lw=1)
    b.text(stats["p90"], 0.05, f" 90th pct = {stats['p90']:.2f} m", rotation=90, va="bottom", fontsize=8)
    b.set_xlabel("horizontal error [m]"); b.set_ylabel("empirical CDF"); b.set_title("(b) Error distribution"); b.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(DISS, "tracking_errors.pdf")); plt.close(fig)

    json.dump(stats, open(os.path.join(OUT, "cap6_stats_corrected.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print("active frames:", len(fr_sorted))


if __name__ == "__main__":
    main()
