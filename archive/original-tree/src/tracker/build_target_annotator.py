"""Build a 2-pane web annotator for tracking GT.

For each chosen frame of a flying scene:
  - LEFT pane shows the camera frame: user clicks the person's feet (pixel)
  - RIGHT pane shows the LIDAR top-down: user clicks where the person stands (XY meters)
  - We save (frame_idx, frame_pixel, world_xy) which is the GT trajectory.

Usage:
    python src/tracker/build_target_annotator.py --scene flying_1 \
        --start-frame 700 --end-frame 2400 --n-frames 25
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCENES = {
    "flying_1": {
        "video": "data/Sportcomplex_hallcd_71125/flying_1/recording/stream.mp4",
        "metadata": "data/Sportcomplex_hallcd_71125/flying_1/recording/metadata.jsonl",
    },
    "flying_2": {
        "video": "data/Sportcomplex_hallcd_71125/flying_2/recording/stream.mp4",
        "metadata": "data/Sportcomplex_hallcd_71125/flying_2/recording/metadata.jsonl",
    },
}


HTML = r"""<!doctype html>
<html lang="pt-br"><head><meta charset="utf-8">
<title>Target trajectory annotator — __SCENE__</title>
<style>
 body { font-family: system-ui, sans-serif; margin: 0; background: #1a1a1a; color: #eee; }
 #topbar { padding: 8px 16px; background: #111; position: sticky; top: 0; z-index: 10;
           border-bottom: 1px solid #333; display:flex; gap: 12px; align-items: center; flex-wrap: wrap; }
 button { padding: 6px 14px; font-size: 14px; cursor: pointer;
          background: #333; color: #fff; border: 1px solid #555; border-radius: 4px; }
 button:hover { background: #444; }
 button.primary { background: #4a7; }
 button.danger { background: #a44; }
 #status { font-weight: bold; color: #4a7; }
 #panels { display: flex; gap: 12px; padding: 12px; align-items: flex-start; }
 .pane { position: relative; }
 .pane h3 { margin: 0 0 6px 0; font-size: 14px; color: #5cf; }
 .pane img { display: block; border: 2px solid #555; cursor: crosshair; }
 #frame_img { max-width: 880px; max-height: 720px; }
 #map_img  { max-width: 800px; max-height: 720px; }
 .overlay { position: absolute; left: 0; pointer-events: none; }
 .pick { position: absolute; pointer-events: none; transform: translate(-50%, -50%);
         width: 18px; height: 18px; border-radius: 50%; border: 2px solid #f44;
         background: rgba(255,68,68,0.3); }
 .pick-label { position: absolute; pointer-events: none; font-size: 11px;
               background: rgba(0,0,0,0.7); padding: 1px 4px; border-radius: 2px;
               color: #fff; transform: translate(8px, -8px); }
 #legend { padding: 12px; font-size: 13px; background: #222; }
 ul { margin: 4px 0; padding-left: 20px; }
 .row-done td { color: #6f6; }
 .row-active td { color: #ff0; font-weight: bold; }
 .row-skipped td { color: #888; text-decoration: line-through; }
 table { border-collapse: collapse; font-size: 11px; }
 td { padding: 2px 6px; border-bottom: 1px solid #333; }
 th { padding: 4px 6px; border-bottom: 1px solid #666; text-align: left; }
</style></head>
<body>
<div id="topbar">
 <strong>Target annotator (2-pane)</strong>
 <span>scene: <code>__SCENE__</code></span>
 <span>frame <span id="frame_idx">?</span>/<span id="frames_total">?</span></span>
 <button onclick="prevFrame()">&larr; prev frame</button>
 <button onclick="nextFrame()">next frame &rarr;</button>
 <button onclick="markNotVisible()" class="danger">person NOT visible (N)</button>
 <button onclick="skipToUnannotated()">jump to next unannotated</button>
 <label style="margin-left:8px;font-size:13px;">
   <input type="checkbox" id="auto_advance" checked> auto-advance
 </label>
 <label style="font-size:13px;">
   <input type="checkbox" id="auto_save" checked> auto-save (browser)
 </label>
 <button onclick="downloadJSON()" class="primary">⬇ download JSON</button>
 <button onclick="clearProgress()" class="danger" style="margin-left:8px;">reset progress</button>
 <span id="status"></span>
</div>

<div id="panels">
 <div class="pane" id="frame_pane">
   <h3>1. CAMERA FRAME — click on person's FEET</h3>
   <img id="frame_img" src="" alt="frame">
   <div id="frame_overlay" class="overlay"></div>
 </div>
 <div class="pane" id="map_pane">
   <h3>2. LIDAR TOP-DOWN — click where the person is STANDING (in the map)</h3>
   <img id="map_img" src="topdown_raw.png" alt="map">
   <div id="map_overlay" class="overlay"></div>
 </div>
</div>

<div id="legend">
  <b>Como anotar:</b>
  <ol>
    <li>Olhe o <b>painel esquerdo</b> (frame do voo) e localize a pessoa.</li>
    <li><b>Clique nos pés dela</b> (ponto de contato com o chão).</li>
    <li>Olhe o <b>painel direito</b> (top-down da sala) e identifique <b>onde no mapa</b> ela está pisando.</li>
    <li><b>Clique nesse ponto</b> do mapa.</li>
    <li>"<b>next frame →</b>" passa pro próximo frame. (Tecla Enter também serve.)</li>
    <li>Se a pessoa <b>não está visível</b> no frame, clique "person NOT visible".</li>
    <li>Pode <b>refazer</b> qualquer clique — só clicar de novo.</li>
    <li>Ao final, "<b>download JSON</b>" e me envie.</li>
  </ol>

  <b>Status das anotações:</b>
  <table id="legend_table">
    <thead><tr><th>#</th><th>frame</th><th>feet (px)</th><th>map (m)</th><th>status</th></tr></thead>
    <tbody id="legend_tbody"></tbody>
  </table>
</div>

<script>
const FRAMES = __FRAMES_JSON__;
const MAP_CALIB = __MAP_CALIB__;
const STORAGE_KEY = 'target_annotator___SCENE__';
let frameIdx = 0;
let annotations = {};

// Restore from localStorage if present
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) {
    annotations = JSON.parse(saved);
    console.log('Restored', Object.keys(annotations).length, 'annotations from browser storage');
  }
} catch (e) { console.warn('localStorage restore failed', e); }

function saveProgress() {
  if (!document.getElementById('auto_save').checked) return;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(annotations));
  } catch (e) { console.warn('localStorage save failed', e); }
}

function clearProgress() {
  if (!confirm('Tem certeza? Vai apagar TODAS as anotações salvas no browser.')) return;
  localStorage.removeItem(STORAGE_KEY);
  annotations = {};
  loadFrame();
  document.getElementById('status').textContent = 'cleared';
}

function curFrame() { return FRAMES[frameIdx]; }
function loadFrame() {
  document.getElementById('frame_img').src = 'frames/' + curFrame().file;
  document.getElementById('frame_idx').textContent = (frameIdx+1);
  document.getElementById('frames_total').textContent = FRAMES.length;
  if (!annotations[curFrame().idx]) annotations[curFrame().idx] = {};
  // Show progress count
  const done = Object.values(annotations).filter(a => a.skipped || (a.feet_px && a.map_px)).length;
  document.getElementById('status').textContent =
    `${done}/${FRAMES.length} done`;
  redraw();
  refreshTable();
}

function tryAutoAdvance() {
  if (!document.getElementById('auto_advance').checked) return;
  const a = annotations[curFrame().idx];
  if (a.feet_px && a.map_px) {
    setTimeout(() => nextFrame(), 120);
  }
}

function skipToUnannotated() {
  for (let i = 0; i < FRAMES.length; i++) {
    const a = annotations[FRAMES[i].idx];
    if (!a || (!a.skipped && (!a.feet_px || !a.map_px))) {
      frameIdx = i; loadFrame(); return;
    }
  }
  document.getElementById('status').textContent = '✓ all annotated';
}

function imgPx(ev, imgEl) {
  const r = imgEl.getBoundingClientRect();
  const x = (ev.clientX - r.left) * (imgEl.naturalWidth / imgEl.clientWidth);
  const y = (ev.clientY - r.top)  * (imgEl.naturalHeight / imgEl.clientHeight);
  return [x, y];
}

function mapPxToWorld(px, py) {
  const W = MAP_CALIB.image_width, H = MAP_CALIB.image_height;
  const xw = MAP_CALIB.world_x_min + (px / W) * (MAP_CALIB.world_x_max - MAP_CALIB.world_x_min);
  const yw = MAP_CALIB.world_y_max - (py / H) * (MAP_CALIB.world_y_max - MAP_CALIB.world_y_min);
  return [xw, yw];
}

function onFrameClick(ev) {
  const [u, v] = imgPx(ev, document.getElementById('frame_img'));
  const a = annotations[curFrame().idx];
  a.feet_px = [u, v];
  a.skipped = false;
  redraw(); refreshTable(); saveProgress(); tryAutoAdvance();
}

function onMapClick(ev) {
  const [u, v] = imgPx(ev, document.getElementById('map_img'));
  const [xw, yw] = mapPxToWorld(u, v);
  const a = annotations[curFrame().idx];
  a.map_px = [u, v];
  a.world_xy = [xw, yw];
  a.skipped = false;
  redraw(); refreshTable(); saveProgress(); tryAutoAdvance();
}

function markNotVisible() {
  annotations[curFrame().idx] = { skipped: true };
  redraw(); refreshTable(); saveProgress();
  setTimeout(nextFrame, 80);
}

function clearOverlay(elId) {
  document.getElementById(elId).innerHTML = '';
}

function placePick(overlayId, imgEl, px, py, label, color) {
  const ov = document.getElementById(overlayId);
  const sx = imgEl.clientWidth / imgEl.naturalWidth;
  const sy = imgEl.clientHeight / imgEl.naturalHeight;
  ov.style.top = imgEl.offsetTop + 'px';
  ov.style.left = imgEl.offsetLeft + 'px';
  ov.style.width = imgEl.clientWidth + 'px';
  ov.style.height = imgEl.clientHeight + 'px';
  const d = document.createElement('div');
  d.className = 'pick';
  d.style.left = (px * sx) + 'px';
  d.style.top = (py * sy) + 'px';
  if (color) d.style.borderColor = color;
  ov.appendChild(d);
  if (label) {
    const lbl = document.createElement('div');
    lbl.className = 'pick-label';
    lbl.textContent = label;
    lbl.style.left = (px * sx) + 'px';
    lbl.style.top = (py * sy) + 'px';
    ov.appendChild(lbl);
  }
}

function redraw() {
  clearOverlay('frame_overlay');
  clearOverlay('map_overlay');
  const a = annotations[curFrame().idx] || {};
  if (a.feet_px) {
    placePick('frame_overlay', document.getElementById('frame_img'),
              a.feet_px[0], a.feet_px[1], 'feet');
  }
  if (a.map_px) {
    placePick('map_overlay', document.getElementById('map_img'),
              a.map_px[0], a.map_px[1],
              `(${a.world_xy[0].toFixed(1)}, ${a.world_xy[1].toFixed(1)})m`);
  }
}

function refreshTable() {
  const tb = document.getElementById('legend_tbody');
  tb.innerHTML = '';
  // Show only a window around the current frame for performance/usability
  const WINDOW = 15;
  const start = Math.max(0, frameIdx - WINDOW);
  const end = Math.min(FRAMES.length, frameIdx + WINDOW + 1);
  if (start > 0) {
    tb.innerHTML += `<tr><td colspan="5" style="color:#888;text-align:center">... ${start} frames anteriores</td></tr>`;
  }
  for (let i = start; i < end; i++) {
    const fr = FRAMES[i];
    const a = annotations[fr.idx] || {};
    let cls = '';
    if (a.skipped) cls = 'row-skipped';
    else if (a.feet_px && a.map_px) cls = 'row-done';
    if (i === frameIdx) cls += ' row-active';
    const feet = a.feet_px ? `${a.feet_px[0].toFixed(0)},${a.feet_px[1].toFixed(0)}` : '—';
    const wxy = a.world_xy ? `${a.world_xy[0].toFixed(1)},${a.world_xy[1].toFixed(1)}` : '—';
    const st = a.skipped ? 'NOT VISIBLE' : (a.feet_px && a.map_px ? '✓ done' : (a.feet_px || a.map_px ? 'partial' : 'pending'));
    tb.innerHTML += `<tr class="${cls}" onclick="goTo(${i})" style="cursor:pointer"><td>${i+1}</td><td>${fr.idx}</td><td>${feet}</td><td>${wxy}</td><td>${st}</td></tr>`;
  }
  if (end < FRAMES.length) {
    tb.innerHTML += `<tr><td colspan="5" style="color:#888;text-align:center">... ${FRAMES.length - end} frames seguintes</td></tr>`;
  }
}

function goTo(i) { frameIdx = i; loadFrame(); }
function nextFrame() { if (frameIdx < FRAMES.length - 1) { frameIdx++; loadFrame(); } }
function prevFrame() { if (frameIdx > 0) { frameIdx--; loadFrame(); } }

function downloadJSON() {
  const out = { scene: "__SCENE__", frames: [] };
  Object.keys(annotations).sort((a,b)=>parseInt(a)-parseInt(b)).forEach(fi => {
    const fr = FRAMES.find(f => f.idx == fi);
    const a = annotations[fi];
    out.frames.push({
      frame_idx: parseInt(fi),
      frame_file: fr ? fr.file : null,
      timestamp_ns: fr ? fr.ts_ns : null,
      drone_pose: fr ? fr.drone_pose : null,
      feet_px: a.feet_px || null,
      map_px: a.map_px || null,
      world_xy: a.world_xy || null,
      skipped: !!a.skipped,
    });
  });
  const blob = new Blob([JSON.stringify(out, null, 2)], {type:'application/json'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'target_traj___SCENE__.json';
  document.body.appendChild(a); a.click(); a.remove();
  document.getElementById('status').textContent = '✓ JSON baixado';
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === 'ArrowRight') { nextFrame(); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { prevFrame(); e.preventDefault(); }
  else if (e.key === 'n') { markNotVisible(); }
});
document.getElementById('frame_img').addEventListener('click', onFrameClick);
document.getElementById('map_img').addEventListener('click', onMapClick);
window.addEventListener('resize', redraw);

loadFrame();
</script>
</body></html>
"""


def load_rosbag_safe(rosbag_dir):
    """Try to import flying's load_rosbag_poses for pose context. OK if fails."""
    try:
        from single_target_tracking import load_rosbag_poses, sync_frame_to_pose
        return load_rosbag_poses(rosbag_dir), sync_frame_to_pose
    except Exception as e:
        print(f"  (pose loading optional, skipped: {e})")
        return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True, choices=list(SCENES))
    p.add_argument("--start-frame", type=int, default=700)
    p.add_argument("--end-frame", type=int, default=2400)
    p.add_argument("--n-frames", type=int, default=25)
    args = p.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg = SCENES[args.scene]
    video_path = os.path.join(project_root, cfg["video"])
    meta_path = os.path.join(project_root, cfg["metadata"])

    # Frame timestamps
    frame_ts = []
    with open(meta_path) as f:
        for line in f:
            d = json.loads(line)
            frame_ts.append(d["server_capture_utc_ns"])
    print(f"Total video frames: {len(frame_ts)}")

    # Sample N frames evenly between start..end
    s, e, N = args.start_frame, args.end_frame, args.n_frames
    sampled = np.linspace(s, e, N).astype(int)
    sampled = [int(x) for x in sampled if x < len(frame_ts)]
    print(f"Sampling {len(sampled)} frames from {s} to {e}")

    # Output dir
    out_dir = os.path.join(project_root, "output", "e1b", "target_web", args.scene)
    out_frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(out_frames_dir, exist_ok=True)

    # Copy the top-down map to the output dir
    top_src = os.path.join(project_root, "output", "e1b", "topdown_raw.png")
    top_dst = os.path.join(out_dir, "topdown_raw.png")
    import shutil
    shutil.copy(top_src, top_dst)
    calib_src = os.path.join(project_root, "output", "e1b", "topdown_calib.json")
    with open(calib_src) as f:
        map_calib = json.load(f)

    # Try to add drone pose to each frame for traceability (optional)
    pose_info = None
    if args.scene == "flying_1":
        rosbag = os.path.join(project_root, "data/Sportcomplex_hallcd_71125/flying_1/rosbag_corrected")
        pose_info = load_rosbag_safe(rosbag)

    # Extract frames + build metadata
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames_meta = []
    for fidx in sampled:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, img = cap.read()
        if not ret:
            print(f"  failed to read frame {fidx} - skipping")
            continue
        # Match the flying pipeline orientation: flip horizontal
        img = cv2.flip(img, 1)
        dst_name = f"frame_{fidx:06d}.jpg"
        cv2.imwrite(os.path.join(out_frames_dir, dst_name), img)

        meta = {"idx": int(fidx), "file": dst_name, "ts_ns": int(frame_ts[fidx])}
        if pose_info is not None and pose_info[0] is not None:
            (ts_arr, pos_arr, q_arr), sync_fn = pose_info
            t = frame_ts[fidx] - 0.05e9
            if ts_arr[0] <= t <= ts_arr[-1]:
                p_, R_ = sync_fn(t, ts_arr, pos_arr, q_arr)
                yaw = float(np.rad2deg(np.arctan2(R_[1, 0], R_[0, 0])))
                meta["drone_pose"] = {
                    "position_enu_m": p_.tolist(),
                    "yaw_deg": yaw,
                }
        frames_meta.append(meta)
    cap.release()

    html = HTML.replace("__FRAMES_JSON__", json.dumps(frames_meta))
    html = html.replace("__MAP_CALIB__", json.dumps(map_calib))
    html = html.replace("__SCENE__", args.scene)

    out_html = os.path.join(out_dir, "index.html")
    with open(out_html, "w") as f:
        f.write(html)

    print(f"\nGenerated: {out_html}")
    print(f"Frames: {out_frames_dir}  ({len(frames_meta)} files)")
    print(f"Map: {top_dst}")


if __name__ == "__main__":
    main()
