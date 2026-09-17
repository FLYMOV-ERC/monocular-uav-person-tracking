"""E1b evaluation: reprojection error of physical markers.

Loads output/e1b/annotations_<scene>.json (produced by the web annotator),
computes:
  - per-marker pixel error
  - per-frame pixel error (RMSE)
  - aggregated bias (Δu, Δv) — reveals systematic miscalibration
  - per-marker 3D back-projection error (m) via ray-plane to the marker's
    known plane (Z = marker_z), giving an "equivalent" metric error
  - plots: scatter of (projected vs clicked), histogram of error vector

Usage:
    python src/tracker/evaluate_e1b.py
    python src/tracker/evaluate_e1b.py --scene 22_2m
"""
import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from single_target_tracking_stationary import (
    get_default_params,
    get_static_drone_pose,
    compute_world2opt_transform,
    get_intrinsic_matrix,
    undistort_points,
)

# Same MARKERS as build_annotation_web.py
MARKERS = {
    "T1_tatami_NW": np.array([8.918,  -1.396, 0.0]),
    "T2_tatami_SW": np.array([8.629,  10.628, 0.0]),
    "T3_tatami_NE": np.array([19.900, -1.127, 0.0]),
    "T4_tatami_SE": np.array([19.585, 10.709, 0.0]),
    "W1_window_BL": np.array([-1.783, 11.847, 0.756]),
    "W2_window_BR": np.array([1.219,  11.999, 0.623]),
    "W3_window_TR": np.array([1.157,  11.979, 3.215]),
    "Tab1_table_BL": np.array([16.370, -4.410, 0.95]),
    "Tab2_table_BR": np.array([22.258, -4.158, 0.92]),
}


def pixel_to_world_at_plane(u, v, K, dist_coeffs, R_world2opt, t_world2opt, Z_world):
    """Back-project a (possibly distorted) pixel to a 3D point at plane Z=Z_world."""
    pt_undist = undistort_points(np.array([[u, v]]), K, dist_coeffs)[0]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    d_opt = np.array([(pt_undist[0] - cx) / fx, (pt_undist[1] - cy) / fy, 1.0])
    R_opt2world = R_world2opt.T
    C_world = -R_opt2world @ t_world2opt
    ray_world = R_opt2world @ d_opt
    if abs(ray_world[2]) < 1e-9:
        return None
    lam = (Z_world - C_world[2]) / ray_world[2]
    if lam <= 0:
        return None
    return C_world + lam * ray_world


def evaluate(scene, project_root):
    ann_path = os.path.join(project_root, "output", "e1b", f"annotations_{scene}.json")
    if not os.path.exists(ann_path):
        raise FileNotFoundError(ann_path)
    with open(ann_path) as f:
        data = json.load(f)

    params = get_default_params()
    K = get_intrinsic_matrix(params)
    drone_position, drone_rotation = get_static_drone_pose()
    _, R_world2opt, t_world2opt = compute_world2opt_transform(
        drone_position, drone_rotation
    )

    rows = []
    for fr in data["frames"]:
        fidx = fr["frame_idx"]
        for name, m in fr["markers"].items():
            if m["skipped"] or m["clicked_px"] is None:
                continue
            px_proj = np.array(m["projected_px"])
            px_click = np.array(m["clicked_px"])
            err_vec = px_click - px_proj
            err_norm = float(np.linalg.norm(err_vec))
            # Back-project the clicked pixel to the marker's plane
            Z_marker = float(MARKERS[name][2])
            world_from_click = pixel_to_world_at_plane(
                px_click[0], px_click[1], K, params.dist_coeffs,
                R_world2opt, t_world2opt, Z_marker
            )
            world_from_proj = pixel_to_world_at_plane(
                px_proj[0], px_proj[1], K, params.dist_coeffs,
                R_world2opt, t_world2opt, Z_marker
            )
            err_3d_m = None
            if world_from_click is not None:
                err_3d_m = float(np.linalg.norm(world_from_click - MARKERS[name]))
            rows.append({
                "frame": fidx,
                "marker": name,
                "marker_3d": MARKERS[name].tolist(),
                "projected_px": px_proj.tolist(),
                "clicked_px": px_click.tolist(),
                "err_vec_px": err_vec.tolist(),
                "err_norm_px": err_norm,
                "world_back_from_click": world_from_click.tolist() if world_from_click is not None else None,
                "err_3d_m": err_3d_m,
            })

    return rows, data


def summarize(rows):
    err_norms = np.array([r["err_norm_px"] for r in rows])
    err_vecs = np.array([r["err_vec_px"] for r in rows])
    err_3d = np.array([r["err_3d_m"] for r in rows if r["err_3d_m"] is not None])

    s = {
        "n_samples": len(rows),
        "rmse_px": float(np.sqrt(np.mean(err_norms ** 2))),
        "mae_px": float(np.mean(err_norms)),
        "median_px": float(np.median(err_norms)),
        "std_px": float(np.std(err_norms)),
        "bias_u_px": float(err_vecs[:, 0].mean()),
        "bias_v_px": float(err_vecs[:, 1].mean()),
        "min_px": float(err_norms.min()),
        "max_px": float(err_norms.max()),
        "p90_px": float(np.percentile(err_norms, 90)),
        "p95_px": float(np.percentile(err_norms, 95)),
        "rmse_3d_m": float(np.sqrt(np.mean(err_3d ** 2))) if len(err_3d) else None,
        "mae_3d_m": float(np.mean(err_3d)) if len(err_3d) else None,
    }
    return s


def by_marker(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["marker"], []).append(r)
    out = {}
    for nm, rs in groups.items():
        errs_px = np.array([r["err_norm_px"] for r in rs])
        vecs = np.array([r["err_vec_px"] for r in rs])
        errs_3d = np.array([r["err_3d_m"] for r in rs if r["err_3d_m"] is not None])
        out[nm] = {
            "n": len(rs),
            "rmse_px": float(np.sqrt(np.mean(errs_px ** 2))),
            "bias_uv_px": [float(vecs[:, 0].mean()), float(vecs[:, 1].mean())],
            "rmse_3d_m": float(np.sqrt(np.mean(errs_3d ** 2))) if len(errs_3d) else None,
        }
    return out


def make_plots(rows, output_dir, scene):
    os.makedirs(output_dir, exist_ok=True)
    # 1. Scatter of error vectors (Δu, Δv) — reveals bias direction
    vecs = np.array([r["err_vec_px"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 7))
    for r in rows:
        ax.plot(r["err_vec_px"][0], r["err_vec_px"][1], "o", alpha=0.7,
                label=f"{r['marker'][:3]}_f{r['frame']}")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    mu = vecs.mean(axis=0)
    ax.plot(mu[0], mu[1], "r*", ms=20, label=f"mean bias ({mu[0]:.0f}, {mu[1]:.0f}) px")
    ax.set_xlabel("Δu = clicked - projected  (pixels)")
    ax.set_ylabel("Δv = clicked - projected  (pixels)")
    ax.set_title(f"E1b — error vectors for {scene}\nN={len(rows)} marker observations")
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"error_vectors_{scene}.png"), dpi=120)
    plt.close()

    # 2. Per-marker bar chart (RMSE px)
    bm = by_marker(rows)
    names = list(bm.keys())
    rmses = [bm[n]["rmse_px"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(len(names)), rmses, color="steelblue")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("RMSE (pixels)")
    ax.set_title(f"E1b — Reprojection RMSE por marcador ({scene})")
    ax.grid(True, alpha=0.3, axis="y")
    for b, v in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width()/2, v + 2, f"{v:.0f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"per_marker_rmse_{scene}.png"), dpi=120)
    plt.close()

    return [os.path.join(output_dir, f) for f in
            (f"error_vectors_{scene}.png", f"per_marker_rmse_{scene}.png")]


def write_report(rows, summary, per_marker, output_dir, scene):
    txt = []
    txt.append("=" * 72)
    txt.append(f"E1b — REPROJECTION ERROR — scene {scene}")
    txt.append("=" * 72)
    txt.append(f"\nN amostras: {summary['n_samples']}")
    txt.append("\n--- Erro em pixels ---")
    txt.append(f"RMSE:    {summary['rmse_px']:>7.1f} px")
    txt.append(f"MAE:     {summary['mae_px']:>7.1f} px")
    txt.append(f"Mediana: {summary['median_px']:>7.1f} px")
    txt.append(f"Std:     {summary['std_px']:>7.1f} px")
    txt.append(f"Bias (Δu, Δv): ({summary['bias_u_px']:+.1f}, {summary['bias_v_px']:+.1f}) px")
    txt.append(f"Min:     {summary['min_px']:>7.1f} px")
    txt.append(f"P90:     {summary['p90_px']:>7.1f} px")
    txt.append(f"P95:     {summary['p95_px']:>7.1f} px")
    txt.append(f"Max:     {summary['max_px']:>7.1f} px")
    if summary["rmse_3d_m"] is not None:
        txt.append("\n--- Erro em metros (back-projection ao plano do marcador) ---")
        txt.append(f"RMSE 3D: {summary['rmse_3d_m']:.3f} m")
        txt.append(f"MAE 3D:  {summary['mae_3d_m']:.3f} m")

    txt.append("\n--- Por marcador ---")
    txt.append(f"{'marker':<16} {'N':>3} {'RMSE_px':>9} {'bias_u':>8} {'bias_v':>8} {'RMSE_3D_m':>11}")
    for nm, pm in per_marker.items():
        rmse_m = f"{pm['rmse_3d_m']:.3f}" if pm['rmse_3d_m'] is not None else "—"
        txt.append(f"{nm:<16} {pm['n']:>3} {pm['rmse_px']:>9.1f} "
                   f"{pm['bias_uv_px'][0]:>+8.1f} {pm['bias_uv_px'][1]:>+8.1f} {rmse_m:>11}")

    txt.append("\n" + "=" * 72)
    report = "\n".join(txt)
    out_txt = os.path.join(output_dir, f"summary_{scene}.txt")
    out_json = os.path.join(output_dir, f"summary_{scene}.json")
    with open(out_txt, "w") as f:
        f.write(report + "\n")
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "per_marker": per_marker,
                   "rows": rows}, f, indent=2)
    print(report)
    print(f"\nReport written: {out_txt}")
    print(f"Detailed JSON: {out_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="22_2m")
    args = parser.parse_args()
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rows, _ = evaluate(args.scene, project_root)
    if not rows:
        print(f"No non-skipped annotations found for scene {args.scene}")
        return
    summary = summarize(rows)
    per_marker = by_marker(rows)
    out_dir = os.path.join(project_root, "output", "e1b")
    write_report(rows, summary, per_marker, out_dir, args.scene)
    plots = make_plots(rows, out_dir, args.scene)
    print("\nPlots:")
    for p in plots:
        print(f"  {p}")


if __name__ == "__main__":
    main()
