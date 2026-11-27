"""Flight-1 runs behind the accuracy and consistency tables of the paper.

Detections: YOLO11s trained on VisDrone, SARD and HERIDAL (f1_sep19.npz).  Run
it again with the YOLO11l detections for the detector comparison.  Uses the
tracker of calibration.py and, for the proposed configuration, the figure
script of ../cap6-board-revision.  Writes final_flight1.json.

Usage: python final_runs.py <code dir> <tracker root> <out dir> <detections f1> <figs dir>
"""
import sys, os, json, runpy
code, root, out, det, figs = sys.argv[1:6]
sys.argv = ["calibration.py", code, root, out, det]
g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.py"), run_name="lib")
run, summarize, F = g["run"], g["summarize"], g["F"]

rows = {}
cfgs = [
    ("conservative", dict(sigma=0.1, gate=None, reinit=False)),
    ("no_term", dict(sigma=0.0, gate=None, reinit=False)),
    ("no_term_gate", dict(sigma=0.0, gate=9.21, reinit=True)),
    ("rcam45_gate", dict(sigma=0.0, rcam=45.0, gate=9.21, reinit=True)),
    ("proposed", dict(sigma=1.5e-5, gate=9.21, reinit=True)),
]
for name, kw in cfgs:
    if name == "proposed":
        os.makedirs(figs, exist_ok=True)
        F.DISS = figs
    st, log = run(**kw)
    r = summarize(name, kw.get("sigma", 0.0), st, log)
    r["stats"] = st
    rows[name] = r
json.dump(rows, open(os.path.join(out, "final_flight1.json"), "w"), indent=1)
print("DONE")
