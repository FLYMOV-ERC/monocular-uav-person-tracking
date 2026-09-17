"""E1 evaluation: static benchmark vs position.txt ground truth.

Loads tracking_results.npz from output/e1/<scene>/, compares estimated
(x, y) against the ground-truth position of the stationary person, and
writes RMSE, MAE, bias, std, CDF, and time-series plots.

The drone is fixed at (0, 0, 1) m in ENU, looking along +X.
The person's GT position comes from position.txt:
  - 11_4m: person at (11.4, 0, 0)   (z=0 because we measure foot/ground)
  - 22_2m: person at (22.2, 0, 0)
"""
import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCENES = {
    "11_4m": {"gt_xy": np.array([11.4, 0.0]), "label": "11.4 m"},
    "22_2m": {"gt_xy": np.array([22.2, 0.0]), "label": "22.2 m"},
}


def percentiles(arr, qs=(50, 75, 90, 95, 99)):
    return {f"p{q}": float(np.percentile(arr, q)) for q in qs}


def evaluate_scene(scene, project_root):
    npz_path = os.path.join(project_root, "output", "e1", scene, "tracking_results.npz")
    if not os.path.exists(npz_path):
        print(f"  [skip] {npz_path} not found")
        return None

    data = np.load(npz_path)
    states = data["states"]            # (N, 4)  [x, y, vx, vy]
    frame_indices = data["frame_indices"]
    timestamps = data["timestamps"]

    est_xy = states[:, :2]
    gt_xy = SCENES[scene]["gt_xy"]
    err_vec = est_xy - gt_xy[None, :]
    err_norm = np.linalg.norm(err_vec, axis=1)
    err_x = err_vec[:, 0]
    err_y = err_vec[:, 1]

    metrics = {
        "scene": scene,
        "gt_xy": gt_xy.tolist(),
        "n_frames_with_track": int(len(err_norm)),
        "rmse_m": float(np.sqrt(np.mean(err_norm ** 2))),
        "mae_m": float(np.mean(err_norm)),
        "std_m": float(np.std(err_norm)),
        "bias_x_m": float(np.mean(err_x)),
        "bias_y_m": float(np.mean(err_y)),
        "min_err_m": float(np.min(err_norm)),
        "max_err_m": float(np.max(err_norm)),
        "percentiles_m": percentiles(err_norm),
    }

    # Also: bias-corrected RMSE (subtract mean bias) — pure noise component
    err_vec_centered = err_vec - err_vec.mean(axis=0, keepdims=True)
    err_centered_norm = np.linalg.norm(err_vec_centered, axis=1)
    metrics["rmse_noise_only_m"] = float(np.sqrt(np.mean(err_centered_norm ** 2)))

    return {
        "metrics": metrics,
        "frame_indices": frame_indices,
        "timestamps": timestamps,
        "err_norm": err_norm,
        "err_vec": err_vec,
        "est_xy": est_xy,
    }


def write_report(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "summary.json")
    txt_path = os.path.join(output_dir, "summary.txt")

    summary = {scene: r["metrics"] for scene, r in results.items() if r}
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    lines = []
    lines.append("=" * 72)
    lines.append("E1 — STATIC BENCHMARK RESULTS")
    lines.append("=" * 72)
    for scene, r in results.items():
        if r is None:
            continue
        m = r["metrics"]
        lines.append(f"\n[{SCENES[scene]['label']}]   GT = {m['gt_xy']} m")
        lines.append(f"  Frames com track:   {m['n_frames_with_track']}")
        lines.append(f"  RMSE total:         {m['rmse_m']:.3f} m")
        lines.append(f"  MAE:                {m['mae_m']:.3f} m")
        lines.append(f"  Std:                {m['std_m']:.3f} m")
        lines.append(f"  Bias (x, y):        ({m['bias_x_m']:+.3f}, {m['bias_y_m']:+.3f}) m")
        lines.append(f"  RMSE só-ruido:      {m['rmse_noise_only_m']:.3f} m  (após subtrair bias)")
        lines.append(f"  Min / Max:          {m['min_err_m']:.3f} / {m['max_err_m']:.3f} m")
        lines.append(f"  Percentis (m):")
        for q, v in m["percentiles_m"].items():
            lines.append(f"    {q}: {v:.3f}")
    lines.append("\n" + "=" * 72)

    txt = "\n".join(lines)
    with open(txt_path, "w") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"\nWrote {summary_path}")
    print(f"Wrote {txt_path}")


def plot_results(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. Erro vs frame ---
    fig, axes = plt.subplots(len([r for r in results.values() if r]), 1,
                             figsize=(10, 4 * sum(1 for r in results.values() if r)),
                             squeeze=False)
    i = 0
    for scene, r in results.items():
        if r is None:
            continue
        ax = axes[i, 0]
        ax.plot(r["frame_indices"], r["err_norm"], lw=1)
        ax.axhline(r["metrics"]["mae_m"], color="orange", ls="--", lw=1,
                   label=f"MAE = {r['metrics']['mae_m']:.2f} m")
        ax.axhline(r["metrics"]["rmse_m"], color="red", ls="--", lw=1,
                   label=f"RMSE = {r['metrics']['rmse_m']:.2f} m")
        ax.set_title(f"E1 — {SCENES[scene]['label']}: erro de localização por frame")
        ax.set_xlabel("frame"); ax.set_ylabel("erro 3D (m)")
        ax.grid(True, alpha=0.3); ax.legend(loc="upper right")
        i += 1
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_vs_frame.png"), dpi=120)
    plt.close()

    # --- 2. CDF do erro ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for scene, r in results.items():
        if r is None:
            continue
        e = np.sort(r["err_norm"])
        cdf = np.arange(1, len(e) + 1) / len(e)
        ax.plot(e, cdf, lw=2, label=SCENES[scene]["label"])
    ax.set_xlabel("erro (m)"); ax.set_ylabel("CDF")
    ax.set_title("E1 — CDF do erro de localização")
    ax.grid(True, alpha=0.3); ax.legend(); ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_cdf.png"), dpi=120)
    plt.close()

    # --- 3. Scatter X-Y das estimativas vs GT ---
    fig, axes = plt.subplots(1, len([r for r in results.values() if r]),
                             figsize=(6 * sum(1 for r in results.values() if r), 6),
                             squeeze=False)
    j = 0
    for scene, r in results.items():
        if r is None:
            continue
        ax = axes[0, j]
        ax.scatter(r["est_xy"][:, 0], r["est_xy"][:, 1], s=4, alpha=0.4, label="estimado")
        gx, gy = r["metrics"]["gt_xy"]
        ax.scatter([gx], [gy], s=150, marker="X", c="red", label=f"GT ({gx}, {gy})", zorder=5)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_title(f"E1 — {SCENES[scene]['label']}: dispersão das estimativas")
        ax.grid(True, alpha=0.3); ax.legend()
        j += 1
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "scatter_xy.png"), dpi=120)
    plt.close()

    print(f"Plots em {output_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", choices=list(SCENES), default=list(SCENES))
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(project_root, "output", "e1")

    results = {scene: evaluate_scene(scene, project_root) for scene in args.scenes}
    if not any(results.values()):
        print("Nenhum tracking_results.npz encontrado. Rode primeiro:")
        print("  python src/tracker/single_target_tracking_stationary.py --scene 11_4m")
        print("  python src/tracker/single_target_tracking_stationary.py --scene 22_2m")
        return

    write_report(results, output_dir)
    plot_results(results, output_dir)


if __name__ == "__main__":
    main()
