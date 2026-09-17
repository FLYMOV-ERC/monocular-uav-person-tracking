"""Standalone verification of the foot-pixel -> world-XY projection, isolated
from the EKF, scored frame-by-frame against the floorplan GT.

Goal: find where the equation/calibration loses accuracy, without adding any
new estimation technique. Only the geometric projection is exercised.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from single_target_tracking import (
    get_default_params, get_intrinsic_matrix, undistort_points,
    load_rosbag_poses, sync_frame_to_pose, construct_transform,
    R_opt2cam, t_opt2cam,
)

BP = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                  "data/Sportcomplex_hallcd_71125/flying_1")
GT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                  "output/e1b/target_traj_flying_1_200frames.json")


def Ry(a):
    return np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
def Rx(a):
    return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
def Rz(a):
    return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])


def project_foot(u, v, K, dist, R_body2world, p_body2world, cfg):
    """foot pixel -> world XY at ground plane, given drone pose + calibration cfg."""
    # camera->body extrinsic (parametrized so we can probe it)
    R_cam2body = Rz(cfg['yaw'])@Ry(cfg['pitch'])@Rx(cfg['roll'])
    t_cam2body = np.array(cfg['t_cam2body'])
    T_cam2body = construct_transform(R_cam2body, t_cam2body)
    T_opt2cam  = construct_transform(R_opt2cam, np.array(t_opt2cam))
    T_body2world = construct_transform(R_body2world, p_body2world)
    T_opt2world = T_body2world @ T_cam2body @ T_opt2cam
    T_world2opt = np.linalg.inv(T_opt2world)
    R = T_world2opt[:3,:3]; t = T_world2opt[:3,3]

    pt = undistort_points(np.array([[u, v]]), K, dist)[0]
    fx, fy = K[0,0], K[1,1]; cx, cy = K[0,2], K[1,2]
    d_opt = np.array([(pt[0]-cx)/fx, (pt[1]-cy)/fy, 1.0])
    R_o2w = R.T
    C = -R_o2w @ t
    ray = R_o2w @ d_opt
    Z = cfg['ground_z']
    if abs(ray[2]) < 1e-9: return None, None
    lam = (Z - C[2]) / ray[2]
    if lam <= 0: return None, None
    Xw = C + lam*ray
    return Xw[:2], lam


def load():
    pt, pos, quat = load_rosbag_poses(os.path.join(BP, "rosbag_corrected"))
    from single_target_tracking import quaternion_to_rotation_matrix
    frames = [f for f in json.load(open(GT))["frames"]
              if not f.get("skipped") and f.get("world_xy") and f.get("feet_px")]
    return pt, pos, quat, frames


def evaluate(cfg, pt, pos, quat, frames, flip=True, W=1280):
    params = get_default_params()
    K = get_intrinsic_matrix(params); dist = params.dist_coeffs
    errs = []; dists = []
    for f in frames:
        ts = f["timestamp_ns"] - cfg['latency_ns']
        p, R_b2w = sync_frame_to_pose(ts, pt, pos, quat)
        u, v = f["feet_px"]
        if flip:
            u = (W - 1) - u           # annotator clicked on the flipped image
        xy, lam = project_foot(u, v, K, dist, R_b2w, p, cfg)
        if xy is None: continue
        gt = np.array(f["world_xy"])
        errs.append(np.linalg.norm(xy - gt))
        dists.append(np.linalg.norm(p[:2] - gt))
    errs = np.array(errs)
    return {"n": len(errs), "rmse": float(np.sqrt(np.mean(errs**2))),
            "median": float(np.median(errs)), "mae": float(np.mean(errs)),
            "p90": float(np.percentile(errs, 90)), "max": float(errs.max())}, errs, np.array(dists)


if __name__ == "__main__":
    pt, pos, quat, frames = load()
    params = get_default_params()
    base = dict(yaw=0.0, pitch=-10*np.pi/180, roll=0.0,
                t_cam2body=[0.135,0.0,0.09], ground_z=params.ground_z,
                latency_ns=int(0.05e9))
    print(f"\nN GT frames usable: {len(frames)}")
    for flip in (True, False):
        s,_,_ = evaluate(base, pt, pos, quat, frames, flip=flip)
        print(f"  BASELINE (flip={flip}): RMSE={s['rmse']:.2f}  median={s['median']:.2f}  "
              f"MAE={s['mae']:.2f}  p90={s['p90']:.2f}  max={s['max']:.2f}  n={s['n']}")
