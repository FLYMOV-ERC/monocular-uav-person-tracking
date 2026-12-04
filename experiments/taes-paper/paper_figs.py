"""Plotting module for Figures 3 and 4 of the paper (flight 1).  Run it through
fig_paper.py.

The statistics are computed exactly as in ../cap6-board-revision/cap6_figs_v2.py,
including the visibility test described in that folder's README.  Only the
plotting differs: figure sizes for the printed column, fonts and legends.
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
    compute_world2opt_transform,
)

from _paths import BP, OUT, DISS
RESET = 0.5
CAMLAT = int(0.05e9)
MATCH_S = 0.5          # GT-to-estimate temporal association window
MARGIN = 2.0           # metres a floor point may fall outside the tatami

# surveyed tatami corners (world frame, m)
TATAMI = np.array([[8.918, -1.396], [8.629, 10.628], [19.585, 10.709],
                   [19.900, -1.127], [8.918, -1.396]])
CORNERS3 = np.array([[8.918, -1.396, -0.489], [8.629, 10.628, -0.477],
                     [19.900, -1.127, -0.650], [19.585, 10.709, -0.566]])
TAT_X = (8.629, 19.900)
TAT_Y = (-1.396, 10.709)


def _spans(t, flag):
    """Contiguous [t_start, t_end] intervals where flag is True."""
    out = []; cur = None
    for ti, fl in zip(t, flag):
        if fl:
            cur = [ti, ti] if cur is None else [cur[0], ti]
        elif cur is not None:
            out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return [c for c in out if c[1] > c[0]]


def outside_tatami(xy):
    dx = max(TAT_X[0] - xy[0], 0.0, xy[0] - TAT_X[1])
    dy = max(TAT_Y[0] - xy[1], 0.0, xy[1] - TAT_Y[1])
    return float(np.hypot(dx, dy))


def corner_in_image(K, R_w2o, t_w2o, W, H):
    for Xw in CORNERS3:
        Pc = R_w2o @ Xw + t_w2o
        if Pc[2] <= 1e-6:
            continue
        u = K[0, 0] * Pc[0] / Pc[2] + K[0, 2]
        v = K[1, 1] * Pc[1] / Pc[2] + K[1, 2]
        if 0 <= u < W and 0 <= v < H:
            return True
    return False


def visibility_mask(params, K, pt, pos, quat, fts, dets, cfg):
    """Per-frame physical validity of the primary detection.

    Returns {frame_idx: (ok, reason, floor_xy_or_None)}.
    """
    mask = {}
    for fidx in sorted(dets):
        if fidx >= len(fts) or len(dets[fidx]) == 0:
            continue
        ts = fts[fidx]
        p, Rb = sync_frame_to_pose(ts - CAMLAT, pt, pos, quat)
        _, R_w2o, t_w2o = compute_world2opt_transform(p, Rb)
        u, v = float(dets[fidx][0, 0]), float(dets[fidx][0, 1])
        xy, lam = project_foot(u, v, K, params.dist_coeffs * 0, Rb, p, cfg)
        if xy is None:
            mask[fidx] = (False, "ray_never_hits_floor", None)
            continue
        if outside_tatami(xy) > MARGIN:
            mask[fidx] = (False, "outside_tatami", xy)
            continue
        if not corner_in_image(K, R_w2o, t_w2o, params.image_width, params.image_height):
            mask[fidx] = (False, "no_tatami_corner_in_image", xy)
            continue
        mask[fidx] = (True, None, xy)
    return mask


def main():
    os.makedirs(DISS, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    params = get_default_params()
    K = get_intrinsic_matrix(params)
    cfg = dict(yaw=0.0, pitch=-10 * np.pi / 180, roll=0.0,
               t_cam2body=[0.135, 0, 0.09], ground_z=params.ground_z,
               latency_ns=CAMLAT)

    with contextlib.redirect_stdout(io.StringIO()):
        (nE, rE, mE, xE), (nP, rP, mP, xP), ekf, proj, gt, upd, updt = \
            V.main(reset_gap_s=RESET)
        pt, pos, quat, frames = load()
        sgeo, egeo, dgeo = evaluate(cfg, pt, pos, quat, frames, flip=False)
        fts = load_frame_timestamps(os.path.join(BP, "recording/metadata.jsonl"))
        dets = V.per_frame_dets()
        mask = visibility_mask(params, K, pt, pos, quat, fts, dets, cfg)

    # ---- trajectory in flight time ----
    fr_sorted = sorted(upd)
    t0 = fts[fr_sorted[0]]
    traj = np.array([[(fts[f] - t0) / 1e9, upd[f][0], upd[f][1]] for f in fr_sorted])
    vis = np.array([mask.get(f, (False, "no_detection", None))[0] for f in fr_sorted])

    # ---- GT ----
    gmap = {f["frame_idx"]: (np.array(f["world_xy"]), f["timestamp_ns"]) for f in frames}
    gtfr = sorted(gmap)
    gt_xy = np.array([gmap[f][0] for f in gtfr])

    # ---- match each GT sample to the nearest estimate in time ----
    est_t = traj[:, 0]
    est_xy = traj[:, 1:]
    errs, et, inview = [], [], []
    for f in gtfr:
        tg = (gmap[f][1] - t0) / 1e9
        j = int(np.argmin(np.abs(est_t - tg)))
        if abs(est_t[j] - tg) <= MATCH_S:
            errs.append(float(np.linalg.norm(est_xy[j] - gmap[f][0])))
            et.append(tg)
            inview.append(bool(vis[j]))
    errs = np.array(errs); et = np.array(et); inview = np.array(inview)

    def q(e):
        e = np.asarray(e, float)
        return dict(n=int(e.size), rmse=float(np.sqrt(np.mean(e ** 2))),
                    mean=float(e.mean()), median=float(np.median(e)),
                    p90=float(np.percentile(e, 90)), p95=float(np.percentile(e, 95)),
                    max=float(e.max()))

    nbad = sum(1 for v in mask.values() if not v[0])
    reasons = {}
    for ok, why, _ in mask.values():
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1

    stats = dict(
        all=q(errs), in_view=q(errs[inview]),
        geom=dict(n=sgeo["n"], rmse=sgeo["rmse"], median=sgeo["median"],
                  mae=sgeo["mae"], p90=sgeo["p90"], max=sgeo["max"]),
        n_gt=len(gtfr), n_active_frames=len(fr_sorted),
        n_frames_with_detection=len(mask), n_frames_rejected=nbad,
        reject_fraction=nbad / len(mask), reject_reasons=reasons,
        range_corr=float(np.corrcoef(dgeo, egeo)[0, 1]),
        match_window_s=MATCH_S, margin_m=MARGIN,
    )

    # ============ FIG 1: trajectory ============
    # small canvas, so that the fonts stay readable at about 0.7 of the
    # column width
    plt.rcParams.update({"font.family": "serif", "font.size": 6.5,
                         "legend.fontsize": 6, "axes.titlesize": 7})
    tin = traj[vis]; tout = traj[~vis]
    fig, ax = plt.subplots(figsize=(2.45, 2.35))
    ax.plot(TATAMI[:, 0], TATAMI[:, 1], "--", color="0.45", lw=1.0,
            label="mat edge")
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "-", color="forestgreen", lw=0.8, alpha=0.55, zorder=2)
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "o", color="forestgreen", ms=2.2,
            label="ground truth", zorder=3)
    seg = np.concatenate([tin[:-1, 1:][:, None], tin[1:, 1:][:, None]], axis=1)
    step = np.linalg.norm(tin[1:, 1:] - tin[:-1, 1:], axis=1)
    dgap = tin[1:, 0] - tin[:-1, 0]
    keep = (step < 1.2) & (dgap < 1.0)
    lc = LineCollection(seg[keep], cmap="autumn_r",
                        norm=plt.Normalize(traj[0, 0], traj[-1, 0]), lw=1.4, zorder=4)
    lc.set_array(tin[:-1, 0][keep]); ax.add_collection(lc)
    ax.scatter(tin[:, 1], tin[:, 2], c=tin[:, 0], cmap="autumn_r", s=4, zorder=5)
    ax.plot([], [], "-", color="orangered", lw=1.4, label="estimate (in view)")
    n_off = 0
    if len(tout):
        ax.scatter(tout[:, 1], tout[:, 2], s=7, facecolor="0.6", edgecolor="none",
                   alpha=0.7, zorder=3, label="estimate (not in view)")
        n_off = int(((tout[:, 1] < 5.5) | (tout[:, 1] > 22.5) |
                     (tout[:, 2] < -3.5) | (tout[:, 2] > 12.5)).sum())
    ax.plot(tin[0, 1], tin[0, 2], "^", color="k", ms=4.5, label="start", zorder=6)
    ax.plot(tin[-1, 1], tin[-1, 2], "s", color="k", ms=3.8, label="end", zorder=6)
    cb = fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.03); cb.set_label("flight time [s]")
    ax.set_xlabel("East $x$ [m]"); ax.set_ylabel("North $y$ [m]")
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlim(5.5, 22.5); ax.set_ylim(-3.5, 12.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=5.8,
              frameon=False, handletextpad=0.3, columnspacing=0.7, handlelength=1.4)
    fig.savefig(os.path.join(DISS, "tracking_traj.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7.5, "axes.titlesize": 8.5})
    stats["n_excluded_offaxes"] = n_off
    stats["n_excluded"] = int(len(tout))

    # ============ FIG 2: errors ============
    yawm = np.array([quaternion_to_rotation_matrix(qq) for qq in quat])
    yaw_un = np.unwrap(np.arctan2(yawm[:, 1, 0], yawm[:, 0, 0]))
    pts = (pt - t0) / 1e9
    yr = np.abs(np.gradient(np.degrees(yaw_un), pts))
    m = (pts >= traj[0, 0] - 1) & (pts <= traj[-1, 0] + 1)

    # (a) error over time, (b) its distribution, (c) error of the
    # manual-annotation baseline against range
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4),
                           gridspec_kw=dict(width_ratios=[1.5, 0.82, 0.9]))
    a = ax[0]
    # all samples: thick gray line underneath; it shows only where it differs
    # from the in-view curve, that is, inside the out-of-view intervals.
    # Lines are broken where consecutive annotations are more than GAP_S apart,
    # so that no straight segment is drawn across a gap in the annotations.
    GAP_S = 2.0
    brk = np.r_[False, np.diff(et) > GAP_S]
    e_all = np.asarray(errs, float)
    e_in = np.where(inview, errs, np.nan)
    ins = np.where(brk)[0]
    xs = np.insert(et.astype(float), ins, np.nan)
    a.plot(xs, np.insert(e_all, ins, np.nan), "-", color="0.55", lw=2.2, zorder=2,
           label="all samples")
    a.plot(xs, np.insert(e_in, ins, np.nan), "-", color="firebrick", lw=0.8, zorder=3)
    a.plot(et[inview], errs[inview], "o", color="firebrick", ms=2.4, zorder=4,
           label="target in view")
    for i, (lo, hi) in enumerate(_spans(et, ~inview)):
        a.axvspan(lo, hi, color="0.72", alpha=0.6, zorder=0, lw=0,
                  label="target out of view" if i == 0 else None)
    a.axhline(stats["in_view"]["rmse"], ls="--", color="firebrick", lw=0.9, alpha=0.7,
              label=f"RMSE in view ({stats['in_view']['rmse']:.2f} m)")
    a.set_xlabel("flight time [s]")
    a.set_ylabel("ground-plane error [m]", color="firebrick")
    a.tick_params(axis="y", labelcolor="firebrick"); a.grid(alpha=0.3)
    a2 = a.twinx()
    a2.plot(pts[m], yr[m], "-", color="steelblue", lw=0.8, alpha=0.8)
    a2.fill_between(pts[m], yr[m], color="steelblue", alpha=0.15)
    a2.set_ylabel("yaw rate [deg/s]", color="steelblue")
    a2.tick_params(axis="y", labelcolor="steelblue")
    a.set_title("(a) Error and yaw rate over time")
    a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
    a.set_ylim(-0.4, 15.5)
    a.legend(loc="upper right", ncol=2, framealpha=0.9, fontsize=6)

    b = ax[1]
    # the two curves almost coincide, so the in-view one is drawn thick and the
    # all-samples one dashed on top of it, to keep both visible
    for e, c, ls, lw, z, lab in ((errs[inview], "firebrick", "-", 2.0, 2, "in view"),
                                 (errs, "k", "--", 0.9, 3, "all")):
        se = np.sort(e); cdf = np.arange(1, len(se) + 1) / len(se)
        b.plot(se, cdf, ls, color=c, lw=lw, zorder=z,
               label=f"{lab} ($n={len(se)}$)")
    b.plot([], [], ":", color="k", lw=0.8,
           label=f"median in view\n({stats['in_view']['median']:.2f} m)")
    b.axvline(stats["in_view"]["median"], ls=":", color="k", lw=0.8)
    b.set_xscale("log")
    b.set_xlabel("ground-plane error [m]"); b.set_ylabel("empirical CDF")
    b.set_title("(b) Error distribution"); b.grid(alpha=0.3)
    b.set_ylim(-0.03, 1.5); b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])   # room for the legend
    b.legend(loc="upper left", fontsize=6, framealpha=0.9, ncol=1)

    c = ax[2]
    c.plot(dgeo, egeo, "o", ms=2.0, color="steelblue", alpha=0.6, label="annotated frame")
    edges_c = np.array([9, 11, 13, 15, 17, 19, 21, 24.5])
    ctr_c, med_c, lo_c, hi_c = [], [], [], []
    for i in range(len(edges_c) - 1):
        mm = (dgeo >= edges_c[i]) & (dgeo < edges_c[i + 1])
        if mm.sum() >= 3:
            ctr_c.append(0.5 * (edges_c[i] + edges_c[i + 1]))
            med_c.append(np.median(egeo[mm]))
            lo_c.append(np.percentile(egeo[mm], 25))
            hi_c.append(np.percentile(egeo[mm], 75))
    c.fill_between(ctr_c, lo_c, hi_c, color="firebrick", alpha=0.18, label="25th to 75th pct.")
    c.plot(ctr_c, med_c, "-o", color="firebrick", lw=1.4, ms=3.0, label="median per bin")
    c.set_xlabel("ground range [m]"); c.set_ylabel("baseline error [m]")
    c.set_title("(c) Baseline vs. range"); c.grid(alpha=0.3)
    c.set_ylim(0, 3.6)
    c.legend(loc="upper left", fontsize=6, framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(DISS, "tracking_errors.pdf")); plt.close(fig)

    # ============ FIG 3: error vs range ============
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(dgeo, egeo, "o", ms=2.5, color="steelblue", alpha=0.6,
            label="annotated frame")
    edges = np.array([9, 11, 13, 15, 17, 19, 21, 24.5])
    ctr, med, lo, hi = [], [], [], []
    for i in range(len(edges) - 1):
        mm = (dgeo >= edges[i]) & (dgeo < edges[i + 1])
        if mm.sum() >= 3:
            ctr.append(0.5 * (edges[i] + edges[i + 1]))
            med.append(np.median(egeo[mm]))
            lo.append(np.percentile(egeo[mm], 25))
            hi.append(np.percentile(egeo[mm], 75))
    ctr = np.array(ctr); med = np.array(med)
    ax.fill_between(ctr, lo, hi, color="firebrick", alpha=0.18,
                    label="25th to 75th percentile")
    ax.plot(ctr, med, "-o", color="firebrick", lw=1.4, ms=3.5, label="median per bin")
    ax.set_xlabel("ground range from camera to target [m]")
    ax.set_ylabel("error without filter [m]")
    ax.grid(alpha=0.3); ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(DISS, "error_vs_range.pdf")); plt.close(fig)

    # ---- binned table for the text ----
    stats["range_bins"] = [
        dict(lo=float(edges[i]), hi=float(edges[i + 1]),
             n=int(((dgeo >= edges[i]) & (dgeo < edges[i + 1])).sum()),
             median=float(np.median(egeo[(dgeo >= edges[i]) & (dgeo < edges[i + 1])]))
             if ((dgeo >= edges[i]) & (dgeo < edges[i + 1])).sum() else None)
        for i in range(len(edges) - 1)]

    json.dump(stats, open(os.path.join(OUT, "cap6_stats_v2.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
