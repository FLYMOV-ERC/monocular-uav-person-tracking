"""Regenerate the Chapter-6 monocular-tracker figures for the corrected
dissertation (examining-board revision, Aug 2026).

Changes with respect to cap6_figs.py:

* The ad-hoc heuristics used to separate the target track from detector false
  positives (a VMAX = 4 m/s speed test for the figure, and two hard-coded time
  windows for the "excluding false positives" statistics) are replaced by a
  single physical visibility test, applied identically to the figure and to the
  statistics.  A detection is accepted only if its back-projected ray actually
  intersects the ground plane in front of the camera, if the resulting floor
  point lies within MARGIN metres of the surveyed tatami, and if at least one
  surveyed tatami corner projects inside the image.  This is the test the
  examining board asked for: frames in which the camera is not looking at the
  target (during the platform's 360-degree yaw sweeps) are excluded on physical
  grounds rather than on a tuned speed threshold.
* The mask is applied to the *metric*, not to the filter.  The EKF is run
  exactly as before, so the "all frames" row remains directly comparable with
  the previously reported numbers.
* Axis labels say "ground-plane error", matching the terminology used in the
  text.
* The error figure now shows both regimes (target in view / all frames), so it
  reflects both rows of Table 6.1.
* error_vs_range.pdf is regenerated here as well (its original generator was
  not kept).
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BP = os.path.join(ROOT, "data/Sportcomplex_hallcd_71125/flying_1")
OUT = os.path.join(ROOT, "output", "e1b")
DISS = os.environ.get("DISS_CAP6", os.path.expanduser("~/dissertation/Cap6"))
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
    tin = traj[vis]; tout = traj[~vis]
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    ax.plot(TATAMI[:, 0], TATAMI[:, 1], "--", color="0.5", lw=1.3,
            label="Tatami perimeter (surveyed)")
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "-", color="forestgreen", lw=1.0, alpha=0.55, zorder=2)
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "o", color="forestgreen", ms=3.0,
            label="ground truth (manual)", zorder=3)
    seg = np.concatenate([tin[:-1, 1:][:, None], tin[1:, 1:][:, None]], axis=1)
    step = np.linalg.norm(tin[1:, 1:] - tin[:-1, 1:], axis=1)
    dgap = tin[1:, 0] - tin[:-1, 0]
    keep = (step < 1.2) & (dgap < 1.0)
    lc = LineCollection(seg[keep], cmap="autumn_r",
                        norm=plt.Normalize(traj[0, 0], traj[-1, 0]), lw=1.8, zorder=4)
    lc.set_array(tin[:-1, 0][keep]); ax.add_collection(lc)
    ax.scatter(tin[:, 1], tin[:, 2], c=tin[:, 0], cmap="autumn_r", s=7, zorder=5,
               label="EKF estimate (target in view)")
    n_off = 0
    if len(tout):
        # plotted at their true coordinates; excursions that leave the window are
        # counted in the annotation rather than clipped onto the frame edge, which
        # would suggest positions the filter never produced.
        ax.scatter(tout[:, 1], tout[:, 2], s=9, facecolor="0.75", edgecolor="none",
                   alpha=0.6, zorder=3, label="target not in view (excluded)")
        n_off = int(((tout[:, 1] < 5.5) | (tout[:, 1] > 22.5) |
                     (tout[:, 2] < -3.5) | (tout[:, 2] > 12.5)).sum())
    ax.plot(tin[0, 1], tin[0, 2], "^", color="k", ms=10, label="estimate start", zorder=6)
    ax.plot(tin[-1, 1], tin[-1, 2], "s", color="k", ms=8, label="estimate end", zorder=6)
    cb = fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.03); cb.set_label("flight time [s]")
    ax.set_xlabel("East $x$ [m]"); ax.set_ylabel("North $y$ [m]")
    ax.set_title("Estimated track vs. ground truth")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=7.5)
    ax.set_xlim(5.5, 22.5); ax.set_ylim(-3.5, 12.5)
    if n_off:
        ax.text(0.985, 0.015, f"{n_off} of {len(tout)} excluded estimates fall\n"
                              f"outside the plotted area", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="0.35")
    fig.tight_layout(); fig.savefig(os.path.join(DISS, "tracking_traj.pdf")); plt.close(fig)
    stats["n_excluded_offaxes"] = n_off

    # ============ FIG 2: errors ============
    yawm = np.array([quaternion_to_rotation_matrix(qq) for qq in quat])
    yaw_un = np.unwrap(np.arctan2(yawm[:, 1, 0], yawm[:, 0, 0]))
    pts = (pt - t0) / 1e9
    yr = np.abs(np.gradient(np.degrees(yaw_un), pts))
    m = (pts >= traj[0, 0] - 1) & (pts <= traj[-1, 0] + 1)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a = ax[0]
    a.plot(et, errs, "-", color="0.6", lw=1.1, zorder=2, label="all frames")
    # NaN-break the in-view curve so it is not drawn straight across the
    # intervals in which the target is out of the field of view
    e_in = np.where(inview, errs, np.nan)
    a.plot(et, e_in, "-", color="firebrick", lw=1.5, zorder=3, label="target in view")
    a.plot(et[inview], errs[inview], "o", color="firebrick", ms=2.5, zorder=4)
    for i, (lo, hi) in enumerate(_spans(et, ~inview)):
        a.axvspan(lo, hi, color="0.8", alpha=0.6, zorder=0, lw=0,
                  label="target out of view" if i == 0 else None)
    a.set_xlabel("flight time [s]")
    a.set_ylabel("Ground-plane error [m]", color="firebrick")
    a.tick_params(axis="y", labelcolor="firebrick"); a.grid(alpha=0.3)
    a.axhline(stats["in_view"]["rmse"], ls="--", color="firebrick", alpha=0.5)
    a2 = a.twinx()
    a2.plot(pts[m], yr[m], "-", color="steelblue", lw=1.0, alpha=0.8)
    a2.fill_between(pts[m], yr[m], color="steelblue", alpha=0.15)
    a2.set_ylabel("platform yaw rate [deg/s]", color="steelblue")
    a2.tick_params(axis="y", labelcolor="steelblue")
    a.set_title("(a) Error vs. platform rotation "
                f"(RMSE {stats['in_view']['rmse']:.2f} m in view, "
                f"{stats['all']['rmse']:.2f} m overall)")
    a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
    a.legend(loc="upper left", fontsize=8)

    b = ax[1]
    for e, c, lab in ((errs, "0.6", "all frames"),
                      (errs[inview], "firebrick", "target in view")):
        se = np.sort(e); cdf = np.arange(1, len(se) + 1) / len(se)
        b.plot(se, cdf, "-", color=c, lw=1.8, label=f"{lab} ($n={len(se)}$)")
    b.axvline(stats["in_view"]["median"], ls=":", color="k", lw=1)
    b.text(stats["in_view"]["median"], 0.05,
           f" median (in view) = {stats['in_view']['median']:.2f} m",
           rotation=90, va="bottom", fontsize=8)
    b.axvline(stats["all"]["median"], ls=":", color="0.5", lw=1)
    b.text(stats["all"]["median"], 0.40,
           f" median (all) = {stats['all']['median']:.2f} m",
           rotation=90, va="bottom", fontsize=8, color="0.4")
    b.set_xscale("log")
    b.set_xlabel("Ground-plane error [m]"); b.set_ylabel("empirical CDF")
    b.set_title("(b) Error distribution"); b.grid(alpha=0.3)
    b.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(DISS, "tracking_errors.pdf")); plt.close(fig)

    # ============ FIG 3: error vs range ============
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(dgeo, egeo, "o", ms=4, color="steelblue", alpha=0.65,
            label="per-frame geometric lift")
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
                    label="interquartile range")
    ax.plot(ctr, med, "-o", color="firebrick", lw=1.8, ms=5, label="binned median")
    cq = np.polyfit(dgeo, egeo, 2)
    xq = np.linspace(dgeo.min(), dgeo.max(), 200)
    ax.plot(xq, np.polyval(cq, xq), "--", color="k", lw=1.4, alpha=0.8,
            label="quadratic trend")
    stats["range_quadratic"] = [float(c) for c in cq]
    ax.set_xlabel("Ground range camera-to-target [m]")
    ax.set_ylabel("Ground-plane localization error [m]")
    ax.set_title(f"Geometric localization error vs. range "
                 f"($r={stats['range_corr']:.2f}$, $n={len(egeo)}$)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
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
