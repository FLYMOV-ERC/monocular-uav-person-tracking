"""Stage 2: second flight as an independent consistency test.

Flight 2 has only the onboard /kiss/aspnpvt poses.  On flight 1 the corrected
poses differ from the onboard ones by an almost constant rigid transform
(~2 deg of yaw, ~0.3 m), i.e. a re-registration to the hall map.  That transform
is estimated on flight 1 and applied to the onboard poses of both flights.
Check: flight 1 with transformed onboard poses must reproduce the results
obtained with the corrected poses.

The filter is the tracker of calibration.py (constant Sigma or R_cam, chi2 gate 9.21,
re-initialization when nothing has been accepted for tau_gap = 0.5 s).  Only
NIS is evaluated on flight 2 (no ground truth exists there).

Usage: python flight2.py <code dir> <tracker root> <out dir> <detections flight1> <detections flight2>
"""
import io, json, os, sys, glob, sqlite3, struct, contextlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

CODE, ROOT, OUT, DET1, DET2 = sys.argv[1:6]
os.environ["CAP6_DATA_ROOT"] = ROOT
os.environ["CAP6_OUT_DIR"] = OUT
os.environ["DISS_CAP6"] = os.path.join(OUT, "figs")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, CODE)
import matplotlib
matplotlib.use("Agg")
import single_target_tracking as STT
import verify_ekf as V
import cap6_figs_v2 as F

HALL = os.path.join(ROOT, "data/Sportcomplex_hallcd_71125")


def load_raw(db):
    c = sqlite3.connect(db)
    tid = c.execute("SELECT id FROM topics WHERE name='/kiss/aspnpvt'").fetchone()[0]
    T, P, Q = [], [], []
    for _, data in c.execute("SELECT timestamp, data FROM messages WHERE topic_id=?", (tid,)):
        sec, ns = struct.unpack_from('<II', data, 4)
        T.append(sec * 1_000_000_000 + ns)
        P.append(struct.unpack_from('<ddd', data, 60))
        Q.append(struct.unpack_from('<dddd', data, 108))  # w, x, y, z (legacy order)
    T = np.array(T); o = np.argsort(T)
    return T[o], np.array(P)[o], np.array(Q)[o]


def wxyz_to_R(q):
    return Rotation.from_quat(np.c_[q[:, 1], q[:, 2], q[:, 3], q[:, 0]])


# --- estimate raw -> corrected rigid transform on flight 1 -------------------
with contextlib.redirect_stdout(io.StringIO()):
    Tc, Pc, Qc = STT.load_rosbag_poses(os.path.join(HALL, "flying_1/rosbag_corrected"))
Tr1, Pr1, Qr1 = load_raw(glob.glob(os.path.join(HALL, "flying_1/rosbag_2025*/*.db3"))[0])
idx = np.searchsorted(Tr1, Tc).clip(1, len(Tr1) - 1)
idx = np.where(np.abs(Tr1[idx - 1] - Tc) < np.abs(Tr1[idx] - Tc), idx - 1, idx)
Rc, Rr = wxyz_to_R(Qc), wxyz_to_R(Qr1[idx])
R_off = (Rc * Rr.inv()).mean()
t_off = np.mean(Pc - R_off.apply(Pr1[idx]), axis=0)
res_ang = np.degrees((R_off * Rr * Rc.inv()).magnitude())
res_pos = np.linalg.norm(R_off.apply(Pr1[idx]) + t_off - Pc, axis=1)
print("raw->corrected: rotation %s deg (zyx), t=%s | residual attitude median %.3f deg, position median %.3f m" % (
    np.round(R_off.as_euler('zyx', degrees=True), 3), np.round(t_off, 3), np.median(res_ang), np.median(res_pos)))


def transformed(db):
    T, P, Q = load_raw(db)
    R = R_off * wxyz_to_R(Q)
    q = R.as_quat()  # x y z w
    return T, R_off.apply(P) + t_off, np.c_[q[:, 3], q[:, 0], q[:, 1], q[:, 2]]


# --- tracker (same as calibration.py) ----------------------------------------------
TAU_GAP = 0.5
params = STT.get_default_params(); K = STT.get_intrinsic_matrix(params)
cfg = dict(yaw=0.0, pitch=-10 * np.pi / 180, roll=0.0, t_cam2body=[0.135, 0, 0.09],
           ground_z=params.ground_z, latency_ns=F.CAMLAT)
key = lambda u, v: (round(float(u), 3), round(float(v), 3))
STATE = {"INFO": {}, "gate": 9.21, "rcam": None}
LOG = []


class Tracker(STT.EKFTracker):
    last_accept = -1e9

    def reset(self, y, R, t):
        super().reset(y, R, t)
        self.last_accept = STATE["INFO"].get(key(y[0], y[1]), (None, np.nan))[1]

    def update(self, y, Rot, t, Sigma, debug=False):
        ok, tt = STATE["INFO"].get(key(y[0], y[1]), (None, np.nan))
        if STATE["rcam"] is not None:
            self.Rcam = STATE["rcam"] * np.eye(2)
        Xw = np.array([self.state[0], self.state[1], self.params.object_z_world])
        J_ext, J_proj, y_pred = STT.compute_extrinsics_jacobian(self.K, Rot, t, Xw)
        H = J_proj @ Rot[:, :2] @ np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        S = H @ self.covariance @ H.T + J_ext @ Sigma @ J_ext.T + self.Rcam
        e = np.asarray(y, float) - y_pred
        nis = float(e @ np.linalg.solve(S, e))
        act = "update"
        if nis > STATE["gate"]:
            if tt - self.last_accept > TAU_GAP:
                self.reset(y, Rot, t); act = "reinit"
            else:
                act = "reject"
        LOG.append((tt, nis, ok, act))
        if act != "update":
            return None
        self.last_accept = tt
        return super().update(y, Rot, t, Sigma, debug)


V.EKFTracker = Tracker


def setup_flight(flight, det_path, poses):
    """Point the legacy modules at a flight, its detections and its poses."""
    bp = os.path.join(HALL, flight)
    V.BP = F.BP = bp
    V.DETECTIONS = det_path
    STT.load_rosbag_poses = lambda path: poses
    V.load_rosbag_poses = STT.load_rosbag_poses
    F.load_rosbag_poses = STT.load_rosbag_poses
    pt, pos, quat = poses
    fts = STT.load_frame_timestamps(os.path.join(bp, "recording/metadata.jsonl"))
    dets = V.per_frame_dets()
    with contextlib.redirect_stdout(io.StringIO()):
        mask = F.visibility_mask(params, K, pt, pos, quat, fts, dets, cfg)
    t0 = fts[min(f for f in dets if len(dets[f]))]
    STATE["INFO"] = {key(dets[f][0, 0], dets[f][0, 1]): (ok, (fts[f] - t0) / 1e9)
                     for f, (ok, _, _) in mask.items()}
    nrej = sum(1 for v in mask.values() if not v[0])
    return dict(n_det_frames=len(mask), n_rejected_visibility=nrej)


def run_nis(sigma, rcam=None):
    LOG.clear(); STATE["rcam"] = rcam
    with contextlib.redirect_stdout(io.StringIO()):
        V.main(sigma_pose=sigma, reset_gap_s=TAU_GAP)
    t = np.array([r[0] for r in LOG]); n = np.array([r[1] for r in LOG])
    ok = np.array([r[2] is True for r in LOG]); act = np.array([r[3] for r in LOG])
    x = n[ok]; N = x.size
    return dict(N=int(N), mean=float(x.mean()), median=float(np.median(x)), frac=float(np.mean(x < 5.991)),
                lo=float(chi2.ppf(0.025, 2 * N) / N), hi=float(chi2.ppf(0.975, 2 * N) / N),
                n_reject=int((act == "reject").sum()), n_reinit=int((act == "reinit").sum()))


if __name__ == "__main__":
    out = {}
    raw1 = transformed(glob.glob(os.path.join(HALL, "flying_1/rosbag_2025*/*.db3"))[0])
    raw2 = transformed(glob.glob(os.path.join(HALL, "flying_2/test6/rosbag_2025*/*.db3"))[0])
    with contextlib.redirect_stdout(io.StringIO()):
        cor1 = STT.load_rosbag_poses(os.path.join(HALL, "flying_1/rosbag_corrected"))
    configs = [("pose", s, None) for s in (0.0, 5e-6, 1e-5, 1.5e-5, 2e-5, 3e-5, 5e-5, 1e-4)] + \
              [("rcam", r, float(r)) for r in (20, 30, 45, 60, 80, 100)]
    for name, det, poses, fl in (("f1_corrected", DET1, cor1, "flying_1"),
                                 ("f1_onboard", DET1, raw1, "flying_1"),
                                 ("f2_onboard", DET2, raw2, "flying_2")):
        info = setup_flight(fl, det, poses)
        print(f"== {name}: {info}", flush=True)
        out[name] = {"info": info, "runs": []}
        for tag, scale, rc in configs:
            r = run_nis(0.0 if tag == "rcam" else scale, rc)
            r.update(tag=tag, scale=scale); out[name]["runs"].append(r)
            print(f"  {tag} {scale:<8g} in-view NIS mean={r['mean']:.3g} [{r['lo']:.2f},{r['hi']:.2f}] "
                  f"med={r['median']:.3g} frac={r['frac']:.2f} N={r['N']} rej={r['n_reject']} reinit={r['n_reinit']}", flush=True)
    json.dump(out, open(os.path.join(OUT, "flight2_results.json"), "w"), indent=1)
    print("DONE")
