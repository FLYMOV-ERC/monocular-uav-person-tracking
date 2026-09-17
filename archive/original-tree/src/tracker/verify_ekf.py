"""Re-run the EKF on the stored dense detections to (a) reproduce the ~6 m map
error and (b) localize where it comes from. No new technique: same equations.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from single_target_tracking import (
    get_default_params, get_intrinsic_matrix, load_rosbag_poses,
    sync_frame_to_pose, load_frame_timestamps, EKFTracker, compute_world2opt_transform,
)
from verify_projection import project_foot

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BP = os.path.join(ROOT, "data/Sportcomplex_hallcd_71125/flying_1")
GTP = os.path.join(ROOT, "output/e1b/target_traj_flying_1_200frames.json")

CAMERA_LATENCY = int(0.05e9)


def per_frame_dets():
    d = np.load(os.path.join(ROOT, "output/flying_1/detections.npz"), allow_pickle=True)
    fi, cnt, det = d["frame_indices"], d["detection_counts"], d["detections"]
    out = {}; off = 0
    for f, c in zip(fi, cnt):
        out[int(f)] = det[off:off+c].copy(); off += c
    return out


def main(gate_px=None, assoc=False, sigma_acc=None, sigma_cam=None,
         sigma_pose=0.1, reset_gap_s=None, gate_world=None, region=None):
    params = get_default_params(); K = get_intrinsic_matrix(params)
    if sigma_acc is not None: params.sigma_acc = sigma_acc
    if sigma_cam is not None: params.sigma_cam = sigma_cam
    pt, pos, quat = load_rosbag_poses(os.path.join(BP, "rosbag_corrected"))
    fts = load_frame_timestamps(os.path.join(BP, "recording/metadata.jsonl"))
    dets = per_frame_dets()
    gt = {f["frame_idx"]: np.array(f["world_xy"])
          for f in json.load(open(GTP))["frames"]
          if not f.get("skipped") and f.get("world_xy")}

    cfg = dict(yaw=0.0, pitch=-10*np.pi/180, roll=0.0,
               t_cam2body=[0.135, 0, 0.09], ground_z=params.ground_z, latency_ns=CAMERA_LATENCY)

    tracker = EKFTracker(params)
    Sigma = sigma_pose*np.eye(6)
    last_det_t = None
    init = False; prev_t = None
    ekf_xy = {}; proj_xy = {}; upd_xy = {}; upd_t = {}
    for fidx in sorted(dets):
        if fidx >= len(fts): continue
        ts = fts[fidx]
        dt = (ts - prev_t)/1e9 if prev_t is not None else 1/30.0
        prev_t = ts
        p, Rb = sync_frame_to_pose(ts - CAMERA_LATENCY, pt, pos, quat)
        _, R_w2o, t_w2o = compute_world2opt_transform(p, Rb)
        ds = dets[fidx]
        if len(ds) == 0:
            if init: tracker.predict(dt)
            continue
        # raw per-frame projection of detection[0] (geometry only)
        xy0, _ = project_foot(ds[0,0], ds[0,1], K, params.dist_coeffs*0, Rb, p, cfg)
        if xy0 is not None: proj_xy[fidx] = xy0
        # plausibility gate: target is physically inside the surveyed hall
        if region is not None and xy0 is not None:
            xmn, xmx, ymn, ymx = region
            if not (xmn <= xy0[0] <= xmx and ymn <= xy0[1] <= ymx):
                if init: tracker.predict(dt); ekf_xy[fidx] = tracker.state[:2].copy()
                continue
        # choose detection
        meas = ds[0]
        if assoc and init and len(ds) > 1:
            # nearest predicted pixel
            from single_target_tracking import compute_extrinsics_jacobian
            Xw = np.array([tracker.state[0], tracker.state[1], params.object_z_world])
            _, _, yp = compute_extrinsics_jacobian(K, R_w2o, t_w2o, Xw)
            meas = ds[int(np.argmin([np.linalg.norm(dd-yp) for dd in ds]))]
        gap = (ts - last_det_t)/1e9 if last_det_t is not None else 0.0
        last_det_t = ts
        if not init or (reset_gap_s is not None and gap > reset_gap_s):
            tracker.reset(meas, R_w2o, t_w2o); init = True
            ekf_xy[fidx] = tracker.state[:2].copy()
            upd_xy[fidx] = tracker.state[:2].copy(); upd_t[fidx] = ts; continue
        # world-space outlier gate: reject detections whose ground projection
        # jumps farther than the target could plausibly have moved
        if gate_world is not None and xy0 is not None:
            vmax = 3.0  # m/s plausible person speed
            if np.linalg.norm(xy0 - tracker.state[:2]) > gate_world + vmax*max(gap, dt):
                tracker.predict(dt); ekf_xy[fidx] = tracker.state[:2].copy(); continue
        tracker.predict(dt)
        if True:
            # optional gating on innovation (pixels)
            if gate_px is not None:
                from single_target_tracking import compute_extrinsics_jacobian
                Xw = np.array([tracker.state[0], tracker.state[1], params.object_z_world])
                _, _, yp = compute_extrinsics_jacobian(K, R_w2o, t_w2o, Xw)
                if np.linalg.norm(meas - yp) > gate_px:
                    ekf_xy[fidx] = tracker.state[:2].copy(); continue
            tracker.update(meas, R_w2o, t_w2o, Sigma)
        ekf_xy[fidx] = tracker.state[:2].copy()
        upd_xy[fidx] = tracker.state[:2].copy(); upd_t[fidx] = ts

    def score(d):
        e = [np.linalg.norm(d[f]-gt[f]) for f in gt if f in d]
        e = np.array(e)
        return len(e), np.sqrt(np.mean(e**2)), np.median(e), e.max()

    return score(ekf_xy), score(proj_xy), ekf_xy, proj_xy, gt, upd_xy, upd_t


if __name__ == "__main__":
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        (n1,r1,m1,x1),(n2,r2,m2,x2),ekf,proj,gt,_,_ = main()
    print(f"EKF (as coded):        n={n1}  RMSE={r1:.2f}  median={m1:.2f}  max={x1:.2f}")
    print(f"raw proj of det[0]:    n={n2}  RMSE={r2:.2f}  median={m2:.2f}  max={x2:.2f}")
