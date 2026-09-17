"""Generate annotation HTML for FLYING scenes (pose from rosbag, per-frame).

Differences from build_annotation_web.py (stationary):
  - Drone pose is interpolated from the corrected rosbag (KISS-ICP).
  - Each frame gets its OWN pose → marker projections are per-frame.
  - Uses FLYING marker Z coords (slightly negative because ENU origin is 0.56m
    above ground in the flying convention).
  - Uses FLYING intrinsics (different fx/fy/cx/cy than stationary calibration).

Usage:
    python src/tracker/build_annotation_web_flying.py --scene flying_1 \
        --frames 500 1000 1500 2000 2500
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# IMPORTANT: import from the FLYING script (different intrinsics + transforms)
from single_target_tracking import (
    get_default_params,
    load_rosbag_poses,
    sync_frame_to_pose,
    compute_world2opt_transform,
    get_intrinsic_matrix,
)

# Markers in the FLYING convention (Z negative because ENU origin is 0.56m
# above ground). Per-corner Z reflects actual floor measurements.
MARKERS = {
    "T1_tatami_NW":  [8.918,  -1.396, -0.489],
    "T2_tatami_SW":  [8.629,  10.628, -0.477],
    "T3_tatami_NE":  [19.900, -1.127, -0.650],
    "T4_tatami_SE":  [19.585, 10.709, -0.566],
    "W1_window_BL":  [-1.783, 11.847, 0.756],
    "W2_window_BR":  [1.219,  11.999, 0.623],
    "W3_window_TR":  [1.157,  11.979, 3.215],
    "Tab1_table_BL": [16.370, -4.410, 0.375],
    "Tab2_table_BR": [22.258, -4.158, 0.351],
}

SCENE_PATHS = {
    "flying_1": {
        "base": "data/Sportcomplex_hallcd_71125/flying_1",
        "video": "recording/stream.mp4",
        "metadata": "recording/metadata.jsonl",
        "rosbag": "rosbag_corrected",
    },
    "flying_2": {
        "base": "data/Sportcomplex_hallcd_71125/flying_2",
        "video": "recording/stream.mp4",
        "metadata": "recording/metadata.jsonl",
        "rosbag": "test6/rosbag_20251107_141922",
    },
}


# Same HTML as the stationary version
HTML_TEMPLATE = r"""<!doctype html>
<html lang="pt-br"><head><meta charset="utf-8">
<title>Marker annotator - __SCENE__ (flying)</title>
<style>
 body { font-family: system-ui, sans-serif; margin: 0; background: #1a1a1a; color: #eee; }
 #topbar { padding: 8px 16px; background: #111; position: sticky; top: 0; z-index: 10;
           border-bottom: 1px solid #333; display:flex; gap: 16px; align-items: center; flex-wrap: wrap; }
 button { padding: 6px 14px; font-size: 14px; cursor: pointer; background: #333; color: #fff; border: 1px solid #555; border-radius: 4px; }
 button:hover { background: #444; }
 button.primary { background: #4a7; }
 button.danger { background: #a44; }
 #status { font-weight: bold; color: #4a7; }
 #stage { position: relative; display: inline-block; margin: 16px; }
 #frame { display: block; max-width: 95vw; max-height: 78vh; cursor: crosshair; border: 2px solid #555; }
 .marker-dot { position: absolute; pointer-events: none; }
 .marker-proj { width: 20px; height: 20px; margin: -10px 0 0 -10px;
                 border-radius: 50%; border: 2px solid #5c5; box-shadow: 0 0 0 1px #000; }
 .marker-proj.active { width: 36px; height: 36px; margin: -18px 0 0 -18px;
                        border: 3px solid #ff0; box-shadow: 0 0 12px #ff0; }
 .marker-click { width: 14px; height: 14px; margin: -7px 0 0 -7px;
                  border-radius: 50%; background: #f44; border: 1px solid #fff; }
 .label { position: absolute; font-size: 11px; padding: 1px 4px;
           background: rgba(0,0,0,0.7); border-radius: 2px; pointer-events: none; }
 #legend { position: fixed; right: 16px; bottom: 16px; background: #000a;
            padding: 12px; border-radius: 8px; max-width: 300px; font-size: 13px; }
 ul { margin: 4px 0; padding-left: 18px; }
 li.done { color: #6f6; }
 li.skipped { color: #888; text-decoration: line-through; }
 li.active { color: #ff0; font-weight: bold; }
</style></head>
<body>
<div id="topbar">
 <strong>Marker annotator (FLYING)</strong>
 <span>scene: <code>__SCENE__</code></span>
 <span>frame <span id="frame_idx_lbl">?</span>/<span id="frames_total">?</span></span>
 <span>marker <span id="marker_idx_lbl">?</span>/<span id="markers_total">?</span> &mdash;
       <code id="marker_name_lbl">?</code></span>
 <button onclick="skipMarker()" class="danger">skip marker</button>
 <button onclick="prevMarker()">&larr; prev</button>
 <button onclick="nextMarker()">next &rarr;</button>
 <button onclick="prevFrame()">prev frame</button>
 <button onclick="nextFrame()">next frame</button>
 <button onclick="downloadJSON()" class="primary">⬇ download JSON</button>
 <span id="status"></span>
</div>
<div id="stage">
 <img id="frame" src="" alt="frame">
 <div id="overlay"></div>
</div>
<div id="legend">
  <div><b>Como usar:</b></div>
  <ol>
    <li>Procure o <b>círculo amarelo grande</b> = marcador a anotar.</li>
    <li><b>Clique</b> na imagem onde o marcador realmente está.</li>
    <li><b>next →</b> ou tecla <b>Enter</b> avança.</li>
    <li><b>skip marker</b> se não está visível.</li>
    <li>Ao fim, clique <b>download JSON</b> e me envie.</li>
  </ol>
  <div id="legend_list"></div>
</div>

<script>
const FRAMES = __FRAMES_JSON__;
const MARKER_NAMES = __MARKER_NAMES__;
let frameIdx = 0;
let markerIdx = 0;
let annotations = {};

function curFrame() { return FRAMES[frameIdx]; }
function curMarker() { return MARKER_NAMES[markerIdx]; }

function loadFrame() {
  const img = document.getElementById('frame');
  img.onload = drawOverlay;
  img.src = 'frames/' + curFrame().file;
  document.getElementById('frame_idx_lbl').textContent = (frameIdx+1);
  document.getElementById('frames_total').textContent = FRAMES.length;
  if (!annotations[curFrame().idx]) annotations[curFrame().idx] = {};
  markerIdx = 0;
  updateUI();
}

function updateUI() {
  const projMap = curFrame().projections;
  while (markerIdx < MARKER_NAMES.length && !projMap[MARKER_NAMES[markerIdx]]) {
    markerIdx++;
  }
  if (markerIdx >= MARKER_NAMES.length) {
    document.getElementById('marker_name_lbl').textContent = '(frame completo)';
    document.getElementById('marker_idx_lbl').textContent = MARKER_NAMES.length;
  } else {
    document.getElementById('marker_idx_lbl').textContent = (markerIdx+1);
    document.getElementById('marker_name_lbl').textContent = curMarker();
  }
  document.getElementById('markers_total').textContent = MARKER_NAMES.length;
  const ann = annotations[curFrame().idx] || {};
  let html = '<b>Markers neste frame:</b><ul>';
  MARKER_NAMES.forEach((nm, i) => {
    let cls = '';
    if (!projMap[nm]) cls = 'skipped';
    else if (ann[nm]) cls = ann[nm].skipped ? 'skipped' : 'done';
    if (i === markerIdx) cls += ' active';
    const suffix = projMap[nm] ? '' : ' <i>(fora do quadro)</i>';
    html += `<li class="${cls}">${nm}${suffix}</li>`;
  });
  html += '</ul>';
  document.getElementById('legend_list').innerHTML = html;
  drawOverlay();
}

function drawOverlay() {
  const img = document.getElementById('frame');
  const overlay = document.getElementById('overlay');
  overlay.innerHTML = '';
  if (!img.naturalWidth) return;
  overlay.style.position = 'absolute';
  overlay.style.left = '0'; overlay.style.top = '0';
  overlay.style.width = img.clientWidth + 'px';
  overlay.style.height = img.clientHeight + 'px';
  overlay.style.pointerEvents = 'none';
  const sx = img.clientWidth / img.naturalWidth;
  const sy = img.clientHeight / img.naturalHeight;
  const projMap = curFrame().projections;
  const ann = annotations[curFrame().idx] || {};
  MARKER_NAMES.forEach((nm, i) => {
    if (!projMap[nm]) return;
    const [px, py] = projMap[nm];
    const dot = document.createElement('div');
    dot.className = 'marker-dot marker-proj' + (i === markerIdx ? ' active' : '');
    dot.style.left = (px * sx) + 'px';
    dot.style.top = (py * sy) + 'px';
    overlay.appendChild(dot);
    const lbl = document.createElement('div');
    lbl.className = 'marker-dot label';
    lbl.textContent = nm.split('_')[0];
    lbl.style.left = (px * sx + 14) + 'px';
    lbl.style.top = (py * sy - 8) + 'px';
    lbl.style.color = (i === markerIdx) ? '#ff0' : '#5c5';
    overlay.appendChild(lbl);
    if (ann[nm] && !ann[nm].skipped && ann[nm].clicked_px) {
      const [cx, cy] = ann[nm].clicked_px;
      const c = document.createElement('div');
      c.className = 'marker-dot marker-click';
      c.style.left = (cx * sx) + 'px';
      c.style.top = (cy * sy) + 'px';
      overlay.appendChild(c);
    }
  });
}

function onImageClick(ev) {
  const img = ev.target;
  const r = img.getBoundingClientRect();
  const x = (ev.clientX - r.left) * (img.naturalWidth / img.clientWidth);
  const y = (ev.clientY - r.top) * (img.naturalHeight / img.clientHeight);
  const nm = curMarker();
  annotations[curFrame().idx][nm] = {
    projected_px: curFrame().projections[nm],
    clicked_px: [x, y],
    skipped: false,
  };
  updateUI();
}

function skipMarker() {
  const nm = curMarker();
  annotations[curFrame().idx][nm] = {
    projected_px: curFrame().projections[nm],
    clicked_px: null,
    skipped: true,
  };
  updateUI();
  nextMarker();
}

function nextMarker() {
  if (markerIdx < MARKER_NAMES.length - 1) {
    markerIdx++; updateUI();
  } else {
    if (frameIdx < FRAMES.length - 1) nextFrame();
  }
}

function prevMarker() { if (markerIdx > 0) { markerIdx--; updateUI(); } }
function nextFrame() { if (frameIdx < FRAMES.length - 1) { frameIdx++; loadFrame(); } }
function prevFrame() { if (frameIdx > 0) { frameIdx--; loadFrame(); } }

function downloadJSON() {
  const out = { scene: "__SCENE__", frames: [] };
  Object.keys(annotations).sort((a,b)=>parseInt(a)-parseInt(b)).forEach(fi => {
    const fr = FRAMES.find(f => f.idx == fi);
    out.frames.push({
      frame_idx: parseInt(fi),
      frame_file: fr ? fr.file : null,
      scene: "__SCENE__",
      apply_flip: true,
      drone_pose: fr ? fr.drone_pose : null,
      markers: annotations[fi]
    });
  });
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'annotations___SCENE__.json';
  document.body.appendChild(a); a.click(); a.remove();
  document.getElementById('status').textContent = '✓ JSON baixado';
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { nextMarker(); e.preventDefault(); }
  else if (e.key === 'ArrowRight') { nextMarker(); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { prevMarker(); e.preventDefault(); }
  else if (e.key === 's') { skipMarker(); }
});

document.getElementById('frame').addEventListener('click', onImageClick);
window.addEventListener('resize', drawOverlay);

loadFrame();
</script></body></html>
"""


CAMERA_LATENCY_NS = 0.05e9  # 50 ms from flying script


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=list(SCENE_PATHS))
    parser.add_argument("--frames", nargs="+", type=int, required=True)
    parser.add_argument("--no-flip", action="store_true")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    scene_cfg = SCENE_PATHS[args.scene]
    base = os.path.join(project_root, scene_cfg["base"])
    video_path = os.path.join(base, scene_cfg["video"])
    metadata_path = os.path.join(base, scene_cfg["metadata"])
    rosbag_path = os.path.join(base, scene_cfg["rosbag"])

    # Load poses + frame timestamps
    print(f"Loading rosbag poses from: {rosbag_path}")
    pose_ts, positions, quaternions = load_rosbag_poses(rosbag_path)

    print(f"Loading frame timestamps from: {metadata_path}")
    frame_ts = []
    with open(metadata_path) as f:
        for line in f:
            d = json.loads(line)
            frame_ts.append(d["server_capture_utc_ns"])
    frame_ts = np.array(frame_ts)
    print(f"  {len(frame_ts)} frames, {len(pose_ts)} poses")

    # Output dirs
    out_dir = os.path.join(project_root, "output", "e1b", "web", args.scene)
    out_frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(out_frames_dir, exist_ok=True)

    # Camera & intrinsics
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Open video for frame extraction
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames_meta = []
    for fidx in args.frames:
        if fidx >= len(frame_ts):
            print(f"  frame {fidx} out of range ({len(frame_ts)} total) — skipping")
            continue

        # Extract image
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, img = cap.read()
        if not ret:
            print(f"  could not read frame {fidx} — skipping")
            continue
        if not args.no_flip:
            img = cv2.flip(img, 1)
        dst_name = f"frame_{fidx:06d}.jpg"
        cv2.imwrite(os.path.join(out_frames_dir, dst_name), img)

        # Interpolate pose (compensate camera latency)
        actual_ts = frame_ts[fidx] - CAMERA_LATENCY_NS
        if actual_ts < pose_ts[0] or actual_ts > pose_ts[-1]:
            print(f"  frame {fidx} ts outside pose range — skipping")
            continue
        drone_pos, R_b2w = sync_frame_to_pose(actual_ts, pose_ts, positions, quaternions)

        # Compute projection transform for this frame
        T_w2o, R_w2o, t_w2o = compute_world2opt_transform(drone_pos, R_b2w)
        R_vec, _ = cv2.Rodrigues(R_w2o)

        # Project all markers; skip behind-camera / way-off-frame ones
        H, W = img.shape[:2]
        projections = {}
        for name, point in MARKERS.items():
            point_arr = np.array(point, dtype=np.float64)
            p_opt = R_w2o @ point_arr + t_w2o
            if p_opt[2] <= 0:
                continue
            proj, _ = cv2.projectPoints(point_arr.reshape(1, 1, 3), R_vec, t_w2o,
                                         K, params.dist_coeffs)
            u, v = float(proj[0, 0, 0]), float(proj[0, 0, 1])
            if -300 <= u <= W + 300 and -300 <= v <= H + 300:
                projections[name] = [u, v]

        yaw = float(np.rad2deg(np.arctan2(R_b2w[1, 0], R_b2w[0, 0])))
        print(f"  frame {fidx}: pos=({drone_pos[0]:>5.2f},{drone_pos[1]:>5.2f},{drone_pos[2]:>5.2f}) "
              f"yaw={yaw:>+6.1f}° — {len(projections)} markers visible")

        frames_meta.append({
            "idx": int(fidx),
            "file": dst_name,
            "projections": projections,
            "drone_pose": {
                "position_enu_m": drone_pos.tolist(),
                "R_body2world": R_b2w.tolist(),
                "yaw_deg": yaw,
                "frame_ts_ns": int(frame_ts[fidx]),
            },
        })

    cap.release()

    if not frames_meta:
        print("\nNo valid frames — aborting.")
        return

    html = HTML_TEMPLATE.replace("__FRAMES_JSON__", json.dumps(frames_meta))
    html = html.replace("__MARKER_NAMES__", json.dumps(list(MARKERS.keys())))
    html = html.replace("__SCENE__", args.scene)

    out_html = os.path.join(out_dir, "index.html")
    with open(out_html, "w") as f:
        f.write(html)

    print(f"\nGerado: {out_html}")
    print(f"Frames JPG: {out_frames_dir} ({len(frames_meta)} arquivos)")


if __name__ == "__main__":
    main()
