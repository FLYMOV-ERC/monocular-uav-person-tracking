"""Compare tracker output against human-annotated GT trajectory.

Loads:
  - output/e1b/target_traj_flying_1_200frames.json  (GT humano)
  - output/flying_1/tracking_results.npz             (tracker output)

For each GT annotation, finds the tracker estimate closest in time and
computes 2D error in XY. Reports:
  - RMSE / MAE / std / CDF
  - Bias (mean Δx, Δy) — reveals frame mismatch between LIDAR and drone ENU
  - After Umeyama 2D alignment (just translation): residual error
  - Plots: trajectory overlay, error over time
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_gt(path):
    with open(path) as f:
        d = json.load(f)
    rows = []
    for fr in d["frames"]:
        if fr.get("skipped") or fr.get("world_xy") is None:
            continue
        rows.append({
            "frame_idx": fr["frame_idx"],
            "ts_ns": fr["timestamp_ns"],
            "world_xy": np.array(fr["world_xy"]),
        })
    return rows


def find_nearest(ts_array, t):
    """Returns index of nearest element in ts_array to t."""
    return int(np.argmin(np.abs(ts_array - t)))


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    gt_path = os.path.join(project_root, "output/e1b/target_traj_flying_1_200frames.json")
    tracker_path = os.path.join(project_root, "output/flying_1/tracking_results.npz")

    print(f"Loading GT: {gt_path}")
    gt = load_gt(gt_path)
    print(f"  GT samples (non-skipped): {len(gt)}")

    print(f"Loading tracker: {tracker_path}")
    td = np.load(tracker_path)
    tracker_ts = td["timestamps"]   # ns
    tracker_xy = td["states"][:, :2]  # (N, 2)
    tracker_frames = td["frame_indices"]
    print(f"  Tracker estimates: {len(tracker_ts)}")
    print(f"  Tracker time range: {tracker_ts[0]/1e9:.3f} to {tracker_ts[-1]/1e9:.3f}")
    print(f"  GT time range:      {gt[0]['ts_ns']/1e9:.3f} to {gt[-1]['ts_ns']/1e9:.3f}")

    # Match each GT to closest tracker estimate
    matched = []
    for g in gt:
        idx = find_nearest(tracker_ts, g["ts_ns"])
        dt_s = (tracker_ts[idx] - g["ts_ns"]) / 1e9
        if abs(dt_s) > 0.5:  # >500ms apart, skip
            continue
        matched.append({
            "frame_idx": g["frame_idx"],
            "ts_ns": g["ts_ns"],
            "gt_xy": g["world_xy"],
            "tracker_xy": tracker_xy[idx].copy(),
            "tracker_frame": int(tracker_frames[idx]),
            "dt_s": float(dt_s),
        })
    print(f"\nMatched pairs (within 500ms): {len(matched)} / {len(gt)}")

    if len(matched) == 0:
        print("ERROR: no matched pairs. Check timestamps.")
        return

    # Compute errors
    gt_xys = np.array([m["gt_xy"] for m in matched])
    tk_xys = np.array([m["tracker_xy"] for m in matched])
    err_vec = tk_xys - gt_xys                   # tracker - GT
    err_norm = np.linalg.norm(err_vec, axis=1)

    print(f"\n{'=' * 60}")
    print("ERRO DIRETO (sem alinhamento de frames)")
    print('=' * 60)
    print(f"  N:        {len(matched)}")
    print(f"  RMSE:     {np.sqrt(np.mean(err_norm**2)):.3f} m")
    print(f"  MAE:      {err_norm.mean():.3f} m")
    print(f"  Std:      {err_norm.std():.3f} m")
    print(f"  Median:   {np.median(err_norm):.3f} m")
    print(f"  Min/Max:  {err_norm.min():.3f} / {err_norm.max():.3f} m")
    print(f"  Bias (Δx, Δy):  ({err_vec[:,0].mean():+.3f}, {err_vec[:,1].mean():+.3f}) m")
    print(f"  P50/90/95/99:   {np.percentile(err_norm, 50):.2f} / "
          f"{np.percentile(err_norm, 90):.2f} / "
          f"{np.percentile(err_norm, 95):.2f} / "
          f"{np.percentile(err_norm, 99):.2f} m")

    # Apply 2D translation (mean bias) — remove constant offset between frames
    bias_xy = err_vec.mean(axis=0)
    err_vec_centered = err_vec - bias_xy
    err_norm_centered = np.linalg.norm(err_vec_centered, axis=1)
    print(f"\n{'=' * 60}")
    print(f"APÓS REMOVER BIAS CONSTANTE ({bias_xy[0]:+.3f}, {bias_xy[1]:+.3f}) m")
    print('=' * 60)
    print(f"  RMSE:     {np.sqrt(np.mean(err_norm_centered**2)):.3f} m  (sem viés de frame)")
    print(f"  MAE:      {err_norm_centered.mean():.3f} m")
    print(f"  P50/90/95: {np.percentile(err_norm_centered, 50):.2f} / "
          f"{np.percentile(err_norm_centered, 90):.2f} / "
          f"{np.percentile(err_norm_centered, 95):.2f} m")

    # Save summary JSON
    out_dir = os.path.join(project_root, "output/e1b")
    summary = {
        "n_matched": len(matched),
        "n_gt": len(gt),
        "rmse_m": float(np.sqrt(np.mean(err_norm**2))),
        "mae_m": float(err_norm.mean()),
        "median_m": float(np.median(err_norm)),
        "bias_xy_m": bias_xy.tolist(),
        "rmse_after_bias_m": float(np.sqrt(np.mean(err_norm_centered**2))),
        "percentiles_m": {
            "p50": float(np.percentile(err_norm, 50)),
            "p90": float(np.percentile(err_norm, 90)),
            "p95": float(np.percentile(err_norm, 95)),
        },
    }
    with open(os.path.join(out_dir, "tracker_vs_gt_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {os.path.join(out_dir, 'tracker_vs_gt_summary.json')}")

    # ----- Plots -----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Trajectory overlay
    ax = axes[0, 0]
    ax.plot(gt_xys[:, 0], gt_xys[:, 1], 'o-', label="GT (humano)", color="#3a3", lw=1, ms=4)
    ax.plot(tk_xys[:, 0], tk_xys[:, 1], 's-', label="Tracker", color="#a33", lw=1, ms=4, alpha=0.7)
    for g, t in zip(gt_xys, tk_xys):
        ax.plot([g[0], t[0]], [g[1], t[1]], '-', color="#888", alpha=0.3, lw=0.5)
    ax.set_xlabel("X (m, East)"); ax.set_ylabel("Y (m, North)")
    ax.set_title("Trajetória — GT humano vs Tracker (XY)")
    ax.set_aspect("equal"); ax.legend(); ax.grid(True, alpha=0.3)

    # 2. Trajectory overlay AFTER bias removal
    ax = axes[0, 1]
    tk_xys_corrected = tk_xys - bias_xy
    ax.plot(gt_xys[:, 0], gt_xys[:, 1], 'o-', label="GT", color="#3a3", lw=1, ms=4)
    ax.plot(tk_xys_corrected[:, 0], tk_xys_corrected[:, 1], 's-',
            label="Tracker (após remover bias)", color="#a33", lw=1, ms=4, alpha=0.7)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title(f"Trajetória após remover bias ({bias_xy[0]:+.2f}, {bias_xy[1]:+.2f}) m")
    ax.set_aspect("equal"); ax.legend(); ax.grid(True, alpha=0.3)

    # 3. Erro over time (vs frame_idx)
    ax = axes[1, 0]
    frames_x = [m["frame_idx"] for m in matched]
    ax.plot(frames_x, err_norm, '-', color="#a33", label=f"erro (RMSE={np.sqrt(np.mean(err_norm**2)):.2f} m)")
    ax.plot(frames_x, err_norm_centered, '--', color="#3a3",
            label=f"erro após bias (RMSE={np.sqrt(np.mean(err_norm_centered**2)):.2f} m)")
    ax.set_xlabel("frame_idx"); ax.set_ylabel("erro 2D (m)")
    ax.set_title("Erro de posição ao longo do voo"); ax.grid(True, alpha=0.3); ax.legend()

    # 4. CDF
    ax = axes[1, 1]
    e_sorted = np.sort(err_norm); cdf = np.arange(1, len(e_sorted)+1) / len(e_sorted)
    e_sorted_c = np.sort(err_norm_centered); cdf_c = np.arange(1, len(e_sorted_c)+1) / len(e_sorted_c)
    ax.plot(e_sorted, cdf, '-', color="#a33", lw=2, label="direto")
    ax.plot(e_sorted_c, cdf_c, '--', color="#3a3", lw=2, label="após bias")
    ax.set_xlabel("erro 2D (m)"); ax.set_ylabel("CDF")
    ax.set_title("CDF do erro de posição"); ax.grid(True, alpha=0.3)
    ax.legend(); ax.set_ylim(0, 1)

    plt.tight_layout()
    out_png = os.path.join(out_dir, "tracker_vs_gt_flying_1.png")
    plt.savefig(out_png, dpi=120)
    plt.close()
    print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()
