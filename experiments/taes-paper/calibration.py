"""Calibration of the filter on flight 1.

The tracker is the EKF of ../cap6-board-revision with two additions: a
chi-square gate on the NIS (9.21, 99% for 2 DoF) and re-initialization when no
detection has been accepted for tau_gap = 0.5 s.  The same tau_gap is used when
no detection is received at all, so no new parameter is introduced.  The
library version of both rules is ``uavtrack.ekf.EKFTracker.step``.

Configurations: constant Sigma = s*I6 (extrinsic term) and, as a baseline, no
extrinsic term with R_cam = r*I2.  The scale is chosen only from the in-view NIS
(mean closest to 2), on the full flight and on each half (cross-validated).
Accuracy plays no role in the choice.  Writes calibration_results.json.

Usage: python calibration.py <cap6-board-revision dir> <data root> <out dir> [detections.npz]
"""
import io, json, os, sys, contextlib
import numpy as np
from scipy.stats import chi2

CODE, ROOT, OUT = sys.argv[1:4]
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
if len(sys.argv) > 4:
    V.DETECTIONS = sys.argv[4]

TAU_GAP = 0.5
params = STT.get_default_params(); K = STT.get_intrinsic_matrix(params)
cfg = dict(yaw=0.0, pitch=-10 * np.pi / 180, roll=0.0, t_cam2body=[0.135, 0, 0.09],
           ground_z=params.ground_z, latency_ns=F.CAMLAT)
with contextlib.redirect_stdout(io.StringIO()):
    pt, pos, quat = STT.load_rosbag_poses(os.path.join(F.BP, "rosbag_corrected"))
    fts = STT.load_frame_timestamps(os.path.join(F.BP, "recording/metadata.jsonl"))
    dets = V.per_frame_dets()
    mask = F.visibility_mask(params, K, pt, pos, quat, fts, dets, cfg)
key = lambda u, v: (round(float(u), 3), round(float(v), 3))
t_first = fts[min(dets)]
INFO = {key(dets[f][0, 0], dets[f][0, 1]): (ok, (fts[f] - t_first) / 1e9)
        for f, (ok, _, _) in mask.items()}

CONF = {"gate": 9.21, "reinit": True, "rcam": None}
LOG = []


class Tracker(STT.EKFTracker):
    last_accept = -1e9

    def reset(self, y, R, t):
        super().reset(y, R, t)
        self.last_accept = INFO.get(key(y[0], y[1]), (None, np.nan))[1]

    def update(self, y, Rot, t, Sigma, debug=False):
        ok, tt = INFO.get(key(y[0], y[1]), (None, np.nan))
        if CONF["rcam"] is not None:
            self.Rcam = CONF["rcam"] * np.eye(2)
        Xw = np.array([self.state[0], self.state[1], self.params.object_z_world])
        J_ext, J_proj, y_pred = STT.compute_extrinsics_jacobian(self.K, Rot, t, Xw)
        H = J_proj @ Rot[:, :2] @ np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        S = H @ self.covariance @ H.T + J_ext @ Sigma @ J_ext.T + self.Rcam
        e = np.asarray(y, float) - y_pred
        nis = float(e @ np.linalg.solve(S, e))
        gated = CONF["gate"] is not None and nis > CONF["gate"]
        action = "update"
        if gated:
            if CONF["reinit"] and tt - self.last_accept > TAU_GAP:
                self.reset(y, Rot, t); action = "reinit"
            else:
                action = "reject"
        LOG.append((tt, nis, ok, action))
        if action != "update":
            return None
        self.last_accept = tt
        return super().update(y, Rot, t, Sigma, debug)


V.EKFTracker = Tracker
ORIG = V.main


def run(sigma, rcam=None, gate=9.21, reinit=True):
    LOG.clear(); CONF.update(gate=gate, reinit=reinit, rcam=rcam)
    V.main = lambda **kw: ORIG(**{**kw, "reset_gap_s": TAU_GAP, "sigma_pose": sigma})
    with contextlib.redirect_stdout(io.StringIO()):
        F.main()
    st = json.load(open(os.path.join(OUT, "cap6_stats_v2.json")))
    return st, list(LOG)


def ns(n):
    n = np.asarray(n, float); N = n.size
    if N == 0: return None
    return dict(N=int(N), mean=float(n.mean()), median=float(np.median(n)),
                frac=float(np.mean(n < 5.991)),
                lo=float(chi2.ppf(0.025, 2 * N) / N), hi=float(chi2.ppf(0.975, 2 * N) / N))


def summarize(tag, scale, st, log):
    t = np.array([r[0] for r in log]); nis = np.array([r[1] for r in log])
    ok = np.array([r[2] is True for r in log]); act = np.array([r[3] for r in log])
    tmid = np.median(t[ok])
    r = dict(tag=tag, scale=scale, full=ns(nis[ok]), h1=ns(nis[ok & (t <= tmid)]),
             h2=ns(nis[ok & (t > tmid)]), out=ns(nis[~ok]),
             n_reject_in=int(((act == "reject") & ok).sum()), n_reject_out=int(((act == "reject") & ~ok).sum()),
             n_reinit=int((act == "reinit").sum()), acc_in=st["in_view"], acc_all=st["all"])
    print(f"{tag:8s} {scale:<8g} | in-view NIS mean={r['full']['mean']:.3g} med={r['full']['median']:.3g} "
          f"frac={r['full']['frac']:.2f} | h1 {r['h1']['mean']:.3g} h2 {r['h2']['mean']:.3g} | "
          f"rej in/out {r['n_reject_in']}/{r['n_reject_out']} reinit {r['n_reinit']} | "
          f"in-view med={st['in_view']['median']:.2f} rmse={st['in_view']['rmse']:.2f} max={st['in_view']['max']:.1f} | "
          f"all med={st['all']['median']:.2f} p90={st['all']['p90']:.2f} rmse={st['all']['rmse']:.2f}", flush=True)
    return r


if __name__ == "__main__":
    res = []
    for s in [0.0, 3e-6, 5e-6, 1e-5, 1.5e-5, 2e-5, 3e-5, 4e-5, 5e-5, 7e-5, 1e-4, 2e-4, 3e-4, 1e-3]:
        res.append(summarize("pose", s, *run(s)))
    for r_ in [3, 10, 20, 30, 45, 60, 80, 100, 150, 200, 300]:
        res.append(summarize("rcam", r_, *run(0.0, rcam=float(r_))))
    json.dump(res, open(os.path.join(OUT, "calibration_results.json"), "w"), indent=1)
    print("\n=== protocol: choose scale with in-view NIS mean closest to 2 ===")
    for tag in ("pose", "rcam"):
        R = [r for r in res if r["tag"] == tag]
        for tr, te in (("full", None), ("h1", "h2"), ("h2", "h1")):
            c = min(R, key=lambda r: abs(r[tr]["mean"] - 2))
            msg = f"{tag}: chosen on {tr}: scale={c['scale']:g} (mean {c[tr]['mean']:.2f})"
            if te:
                T = c[te]
                msg += f" | test {te}: mean={T['mean']:.2f} [{T['lo']:.2f},{T['hi']:.2f}] med={T['median']:.2f} frac={T['frac']:.2f}"
            msg += f" | in-view med={c['acc_in']['median']:.2f} rmse={c['acc_in']['rmse']:.2f} max={c['acc_in']['max']:.1f} | all med={c['acc_all']['median']:.2f} p90={c['acc_all']['p90']:.2f} rmse={c['acc_all']['rmse']:.2f}"
            print(msg)
    print("DONE")
