"""Full analysis pack: Umeyama alignment + temporal anomalies + error vs distance.

Inputs:
  output/e1b/target_traj_flying_1_200frames.json
  output/flying_1/tracking_results.npz
  + drone pose at each GT frame is already inside the JSON
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Load the FULL target JSON with drone_pose to get camera-target distances
# (we kept that in the original 200-frame upload; let's load that one)
def load_full_gt(path):
    with open(path) as f:
        d = json.load(f)
    rows = []
    for fr in d["frames"]:
        if fr.get("skipped") or fr.get("world_xy") is None:
            continue
        rows.append(fr)
    return rows


def umeyama_2d(src, dst, with_scale=False):
    """Find (s, R, t) such that dst ≈ s * R @ src.T + t (rigid or similarity)."""
    n = len(src)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    cov = src_c.T @ dst_c / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = (Vt.T @ D @ U.T)
    if with_scale:
        var_src = (src_c ** 2).sum() / n
        s = (S * np.diag(D)).sum() / var_src
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_transform(src, s, R, t):
    return (s * (R @ src.T)).T + t


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    gt_path = os.path.join(root, "output/e1b/target_traj_flying_1_200frames.json")
    tracker_path = os.path.join(root, "output/flying_1/tracking_results.npz")

    gt = load_full_gt(gt_path)
    print(f"GT samples: {len(gt)}")

    td = np.load(tracker_path)
    tracker_ts = td["timestamps"]
    tracker_xy = td["states"][:, :2]
    tracker_frames = td["frame_indices"]

    # Match each GT to nearest tracker estimate
    matched = []
    for g in gt:
        idx = int(np.argmin(np.abs(tracker_ts - g["timestamp_ns"])))
        dt_s = (tracker_ts[idx] - g["timestamp_ns"]) / 1e9
        if abs(dt_s) > 0.5:
            continue
        matched.append({
            "frame_idx": g["frame_idx"],
            "ts_ns": g["timestamp_ns"],
            "gt_xy": np.array(g["world_xy"]),
            "tracker_xy": tracker_xy[idx].copy(),
        })
    print(f"Matched: {len(matched)}")

    gt_xys = np.array([m["gt_xy"] for m in matched])
    tk_xys = np.array([m["tracker_xy"] for m in matched])

    err_raw = np.linalg.norm(tk_xys - gt_xys, axis=1)
    print(f"\nRAW RMSE: {np.sqrt(np.mean(err_raw**2)):.3f} m, MAE: {err_raw.mean():.3f} m")

    # ---- 1. UMEYAMA: rigid (rotation + translation) ----
    s_r, R_r, t_r = umeyama_2d(tk_xys, gt_xys, with_scale=False)
    tk_rigid = apply_transform(tk_xys, s_r, R_r, t_r)
    err_rigid = np.linalg.norm(tk_rigid - gt_xys, axis=1)
    yaw_correction = np.rad2deg(np.arctan2(R_r[1, 0], R_r[0, 0]))
    print(f"\nUMEYAMA RIGID (R + t):")
    print(f"  yaw correction = {yaw_correction:+.2f}°")
    print(f"  translation    = ({t_r[0]:+.3f}, {t_r[1]:+.3f}) m")
    print(f"  RMSE: {np.sqrt(np.mean(err_rigid**2)):.3f} m   (era {np.sqrt(np.mean(err_raw**2)):.3f})")
    print(f"  MAE:  {err_rigid.mean():.3f} m")

    # ---- 2. UMEYAMA: similarity (R + t + scale) ----
    s_s, R_s, t_s = umeyama_2d(tk_xys, gt_xys, with_scale=True)
    tk_sim = apply_transform(tk_xys, s_s, R_s, t_s)
    err_sim = np.linalg.norm(tk_sim - gt_xys, axis=1)
    print(f"\nUMEYAMA SIMILARITY (s + R + t):")
    print(f"  scale          = {s_s:.4f}")
    print(f"  yaw            = {np.rad2deg(np.arctan2(R_s[1,0], R_s[0,0])):+.2f}°")
    print(f"  translation    = ({t_s[0]:+.3f}, {t_s[1]:+.3f}) m")
    print(f"  RMSE: {np.sqrt(np.mean(err_sim**2)):.3f} m")

    # ---- 3. Temporal analysis: find big-error frames ----
    big = sorted(matched, key=lambda m: np.linalg.norm(m["tracker_xy"] - m["gt_xy"]), reverse=True)[:5]
    print(f"\nTop-5 worst frames (raw error):")
    for i, m in enumerate(big):
        e = np.linalg.norm(m["tracker_xy"] - m["gt_xy"])
        print(f"  {i+1}. frame {m['frame_idx']}: err = {e:.2f} m, gt={m['gt_xy'].round(2)}, tracker={m['tracker_xy'].round(2)}")

    # ---- 4. Erro vs distance to drone ----
    # Load drone poses from rosbag and interpolate at each GT timestamp
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from single_target_tracking import load_rosbag_poses, sync_frame_to_pose
    rosbag_dir = os.path.join(root, "data/Sportcomplex_hallcd_71125/flying_1/rosbag_corrected")
    pose_ts, positions, quats = load_rosbag_poses(rosbag_dir)
    CAMERA_LATENCY_NS = 0.05e9

    dist_per_match = []
    err_per_match = []
    for m in matched:
        actual_ts = m["ts_ns"] - CAMERA_LATENCY_NS
        if pose_ts[0] <= actual_ts <= pose_ts[-1]:
            dp, _ = sync_frame_to_pose(actual_ts, pose_ts, positions, quats)
            d = float(np.linalg.norm(m["gt_xy"] - dp[:2]))
            dist_per_match.append(d)
            err_per_match.append(float(np.linalg.norm(m["tracker_xy"] - m["gt_xy"])))
    dist_per_match = np.array(dist_per_match)
    err_per_match = np.array(err_per_match)

    print(f"\nDistance to drone range: {dist_per_match.min():.1f} to {dist_per_match.max():.1f} m")

    # ---- PLOTS ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 1. Trajectory raw
    ax = axes[0, 0]
    ax.plot(gt_xys[:,0], gt_xys[:,1], 'o-', label="GT", color="#3a3", lw=1, ms=3)
    ax.plot(tk_xys[:,0], tk_xys[:,1], 's-', label=f"Tracker (RMSE={np.sqrt(np.mean(err_raw**2)):.1f}m)",
            color="#a33", lw=1, ms=3, alpha=0.7)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_aspect("equal")
    ax.set_title("Trajetória RAW"); ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    # 2. Trajectory after rigid alignment
    ax = axes[0, 1]
    ax.plot(gt_xys[:,0], gt_xys[:,1], 'o-', label="GT", color="#3a3", lw=1, ms=3)
    ax.plot(tk_rigid[:,0], tk_rigid[:,1], 's-',
            label=f"Tracker alinhado (RMSE={np.sqrt(np.mean(err_rigid**2)):.2f}m)",
            color="#a33", lw=1, ms=3, alpha=0.7)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_aspect("equal")
    ax.set_title(f"Após Umeyama rigid (yaw={yaw_correction:+.1f}°, t=({t_r[0]:+.1f},{t_r[1]:+.1f}))")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    # 3. Trajectory after similarity
    ax = axes[0, 2]
    ax.plot(gt_xys[:,0], gt_xys[:,1], 'o-', label="GT", color="#3a3", lw=1, ms=3)
    ax.plot(tk_sim[:,0], tk_sim[:,1], 's-',
            label=f"Tracker similarity (RMSE={np.sqrt(np.mean(err_sim**2)):.2f}m)",
            color="#a33", lw=1, ms=3, alpha=0.7)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_aspect("equal")
    ax.set_title(f"Após Umeyama similarity (s={s_s:.3f})")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    # 4. Error over time
    ax = axes[1, 0]
    frames_x = [m["frame_idx"] for m in matched]
    ax.plot(frames_x, err_raw, '-', color="#a33", label="raw", lw=1)
    ax.plot(frames_x, err_rigid, '-', color="#3a3", label="rigid aligned", lw=1)
    ax.plot(frames_x, err_sim, '--', color="#33a", label="similarity", lw=1)
    ax.set_xlabel("frame_idx"); ax.set_ylabel("erro 2D (m)")
    ax.set_title("Erro temporal"); ax.grid(True, alpha=0.3); ax.legend()

    # 5. CDF
    ax = axes[1, 1]
    for arr, name, c in [(err_raw, "raw", "#a33"),
                          (err_rigid, "rigid", "#3a3"),
                          (err_sim, "similarity", "#33a")]:
        e = np.sort(arr); cdf = np.arange(1, len(e)+1)/len(e)
        ax.plot(e, cdf, '-', lw=2, label=f"{name} (median {np.median(arr):.2f}m)", color=c)
    ax.set_xlabel("erro 2D (m)"); ax.set_ylabel("CDF")
    ax.set_title("CDF do erro"); ax.grid(True, alpha=0.3); ax.legend(); ax.set_ylim(0,1)

    # 6. Error vs distance to drone
    ax = axes[1, 2]
    ax.scatter(dist_per_match, err_per_match, s=18, alpha=0.6, color="#a33", label="raw")
    # Bin and mean
    bins = np.linspace(dist_per_match.min(), dist_per_match.max(), 8)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_means, bin_stds = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (dist_per_match >= b0) & (dist_per_match < b1)
        if mask.sum() > 2:
            bin_means.append(err_per_match[mask].mean())
            bin_stds.append(err_per_match[mask].std())
        else:
            bin_means.append(np.nan); bin_stds.append(np.nan)
    bin_means = np.array(bin_means); bin_stds = np.array(bin_stds)
    ax.errorbar(bin_centers, bin_means, yerr=bin_stds, fmt='o-',
                color='black', lw=2, label='media ± std por bin')
    ax.set_xlabel("distância drone↔alvo (m)"); ax.set_ylabel("erro 2D (m)")
    ax.set_title("Erro vs distância"); ax.grid(True, alpha=0.3); ax.legend()

    plt.tight_layout()
    out = os.path.join(root, "output/e1b/tracker_vs_gt_FULL.png")
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\nSaved plot: {out}")

    # Summary JSON
    summary = {
        "n_matched": len(matched),
        "raw":        {"rmse": float(np.sqrt(np.mean(err_raw**2))), "mae": float(err_raw.mean()),
                       "median": float(np.median(err_raw)), "max": float(err_raw.max())},
        "rigid":      {"rmse": float(np.sqrt(np.mean(err_rigid**2))), "mae": float(err_rigid.mean()),
                       "median": float(np.median(err_rigid)), "max": float(err_rigid.max()),
                       "yaw_deg": float(yaw_correction),
                       "translation_m": t_r.tolist()},
        "similarity": {"rmse": float(np.sqrt(np.mean(err_sim**2))), "mae": float(err_sim.mean()),
                       "median": float(np.median(err_sim)), "max": float(err_sim.max()),
                       "scale": float(s_s),
                       "yaw_deg": float(np.rad2deg(np.arctan2(R_s[1,0], R_s[0,0]))),
                       "translation_m": t_s.tolist()},
        "worst_frames": [{"frame_idx": int(m["frame_idx"]),
                          "err_m": float(np.linalg.norm(m["tracker_xy"] - m["gt_xy"])),
                          "gt_xy": m["gt_xy"].tolist(),
                          "tracker_xy": m["tracker_xy"].tolist()} for m in big],
        "error_vs_distance": {
            "dist_m": dist_per_match.tolist(),
            "err_m": err_per_match.tolist(),
            "bins_m": bin_centers.tolist(),
            "bin_mean_err_m": [float(x) if not np.isnan(x) else None for x in bin_means],
        },
    }
    out_json = os.path.join(root, "output/e1b/tracker_vs_gt_FULL.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved JSON: {out_json}")


if __name__ == "__main__":
    main()
