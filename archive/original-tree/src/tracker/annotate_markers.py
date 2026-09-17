"""Manual marker annotation tool (matplotlib backend — robust on WSL/Wayland).

For each chosen frame, displays the 9 physical markers (tatami+window+table)
projected via cv2.projectPoints over the camera frame. The user clicks where
each marker REALLY appears. We save pairs (projected_px, clicked_px) so we
can later compute the reprojection error.

Usage:
    python src/tracker/annotate_markers.py --scene 22_2m --frames 100 400 700 1000
    python src/tracker/annotate_markers.py --scene 11_4m --frames 100 400 700

Per marker the figure title shows what to click. Left-click to place,
right-click to mark as "not visible" / skip, middle-click to undo last click.
Press <enter> in the figure window to commit & advance.

Output:
    output/e1b/annotations_<scene>.json
"""
import os
# Force Wayland Qt platform — xcb plugin is broken in this env but wayland works.
os.environ.setdefault("QT_QPA_PLATFORM", "wayland")

import sys
import json
import argparse
import numpy as np
import cv2

import matplotlib
matplotlib.use("Qt5Agg", force=True)
import matplotlib.pyplot as plt

# Reuse params and pose from the existing tracker module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from single_target_tracking_stationary import (
    get_default_params,
    get_static_drone_pose,
    compute_world2opt_transform,
    get_intrinsic_matrix,
)

# Marker definitions (from single_target_tracking_stationary.py:569-588)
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

SCENE_PATHS = {
    "11_4m": "data/Sportcomplex_hallcd_71125/stationary/stationary_1person_11_4m",
    "22_2m": "data/Sportcomplex_hallcd_71125/stationary/stationary_1person_22_2m",
}


def project_markers(R_world2opt, t_world2opt, K, dist_coeffs):
    R_vec, _ = cv2.Rodrigues(R_world2opt)
    projections = {}
    for name, point_3d in MARKERS.items():
        proj, _ = cv2.projectPoints(
            point_3d.reshape(1, 1, 3).astype(np.float64),
            R_vec, t_world2opt, K, dist_coeffs,
        )
        projections[name] = tuple(proj.reshape(2).tolist())
    return projections


class FrameAnnotator:
    """Single-figure annotator: iterates over markers in one frame.

    Controls:
      - LEFT click  : place / replace pick
      - RIGHT click : mark as "not visible" (skip this marker)
      - <enter>     : confirm pick (or skip if right-clicked) and advance
      - q / esc     : quit early
    """

    def __init__(self, frame_rgb, projections, frame_title):
        self.frame_rgb = frame_rgb
        self.projections = projections
        self.frame_title = frame_title
        self.marker_names = list(MARKERS.keys())
        self.idx = 0
        self.current_pick = None     # (x, y) or None
        self.current_skip = False
        self.results = {}
        self.quit = False
        self.fig = None
        self.ax = None
        self.pick_artist = None
        self.proj_artist = None

    def _redraw(self):
        name = self.marker_names[self.idx]
        proj = self.projections[name]
        self.ax.clear()
        self.ax.imshow(self.frame_rgb)
        # Draw projected (green cross)
        px, py = proj
        self.proj_artist = self.ax.plot([px], [py], '+', color='lime',
                                        markersize=30, mew=3)[0]
        self.ax.plot([px], [py], 'o', color='lime', mfc='none',
                     markersize=24, mew=2)
        self.ax.text(px + 25, py - 10, "PROJ", color='lime',
                     fontsize=12, weight='bold')
        # Draw user pick
        if self.current_pick is not None:
            cx, cy = self.current_pick
            self.ax.plot([cx], [cy], '+', color='red', markersize=24, mew=3)
            self.ax.plot([cx], [cy], 'o', color='red', mfc='none',
                         markersize=18, mew=2)
            self.ax.text(cx + 20, cy + 30, "CLICK", color='red',
                         fontsize=11, weight='bold')
        status = "SKIP" if self.current_skip else ("PICKED" if self.current_pick else "WAITING")
        self.ax.set_title(
            f"{self.frame_title}   |   marker {self.idx+1}/{len(self.marker_names)}: "
            f"{name}   [{status}]\n"
            "LEFT click = pick   |   RIGHT click = not visible   |   ENTER = confirm   |   Q = quit",
            fontsize=10
        )
        self.ax.set_xticks([]); self.ax.set_yticks([])
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if event.inaxes != self.ax:
            return
        if event.button == 1:
            self.current_pick = (float(event.xdata), float(event.ydata))
            self.current_skip = False
        elif event.button == 3:
            self.current_pick = None
            self.current_skip = True
        self._redraw()

    def _on_key(self, event):
        if event.key in ('enter',):
            name = self.marker_names[self.idx]
            self.results[name] = {
                "projected_px": list(self.projections[name]),
                "clicked_px": list(self.current_pick) if self.current_pick is not None else None,
                "skipped": self.current_pick is None,
            }
            self.idx += 1
            self.current_pick = None
            self.current_skip = False
            if self.idx >= len(self.marker_names):
                plt.close(self.fig)
                return
            self._redraw()
        elif event.key in ('q', 'escape'):
            self.quit = True
            plt.close(self.fig)

    def run(self):
        self.fig, self.ax = plt.subplots(figsize=(12, 9))
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        self._redraw()
        plt.tight_layout()
        plt.show()  # blocking
        return self.results, self.quit


def annotate_frame(scene, frame_idx, frames_dir, params, drone_position,
                   drone_rotation, K, dist_coeffs, apply_flip=True):
    frame_files = sorted(os.listdir(frames_dir))
    if frame_idx >= len(frame_files):
        print(f"  Frame {frame_idx} out of range (max {len(frame_files)-1}). Skipping.")
        return None
    fpath = os.path.join(frames_dir, frame_files[frame_idx])
    frame = cv2.imread(fpath)
    if frame is None:
        print(f"  Could not read {fpath}")
        return None
    if apply_flip:
        frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    T_world2opt, R_world2opt, t_world2opt = compute_world2opt_transform(
        drone_position, drone_rotation
    )
    projections = project_markers(R_world2opt, t_world2opt, K, dist_coeffs)

    title = f"{scene} — frame {frame_idx} ({frame_files[frame_idx]})"
    annot = FrameAnnotator(frame_rgb, projections, title)
    markers_result, quit_signal = annot.run()

    return {
        "frame_idx": int(frame_idx),
        "frame_file": frame_files[frame_idx],
        "scene": scene,
        "apply_flip": bool(apply_flip),
        "markers": markers_result,
        "quit": bool(quit_signal),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=list(SCENE_PATHS))
    parser.add_argument("--frames", nargs="+", type=int, required=True)
    parser.add_argument("--no-flip", action="store_true",
                        help="Skip horizontal flip (default applies it, matching tracker)")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    base = os.path.join(project_root, SCENE_PATHS[args.scene])
    frames_dir = os.path.join(base, "frames")

    params = get_default_params()
    K = get_intrinsic_matrix(params)
    drone_position, drone_rotation = get_static_drone_pose()

    out_dir = os.path.join(project_root, "output", "e1b")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"annotations_{args.scene}.json")

    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
        print(f"Found existing annotations: {len(existing.get('frames', []))} frames")
    else:
        existing = {"scene": args.scene, "frames": []}

    print(f"Matplotlib backend: {matplotlib.get_backend()}")
    print(f"Annotating {len(args.frames)} frames in scene '{args.scene}'.")
    print(f"Each frame asks you for {len(MARKERS)} markers.")
    print(f"Output: {out_path}\n")

    for fidx in args.frames:
        print(f"\n=== Frame {fidx} ===   (close window or press Q to abort)")
        result = annotate_frame(
            args.scene, fidx, frames_dir, params,
            drone_position, drone_rotation, K, params.dist_coeffs,
            apply_flip=not args.no_flip,
        )
        if result is None:
            continue
        existing["frames"].append(result)
        with open(out_path, "w") as f:
            json.dump(existing, f, indent=2)
        n_done = sum(1 for m in result["markers"].values() if not m["skipped"])
        n_total = len(MARKERS)
        print(f"  -> {n_done}/{n_total} markers anotados ({n_total - n_done} pulados)")
        if result.get("quit"):
            print("  Quit signal: parando aqui.")
            break

    with open(out_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\nDone. Annotations saved to {out_path}")


if __name__ == "__main__":
    main()
