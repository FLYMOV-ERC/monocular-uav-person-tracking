"""Sensitivity of the proposed filter to tau_gap, the time without an accepted
detection after which the track is re-initialized (flight 1).  The paper uses
0.5 s; this script also runs 0.25, 1 and 2 s.  Writes tau_gap.json.

Usage: python tau_gap.py <code dir> <tracker root> <out dir> <detections f1>
"""
import sys, os, json, runpy
code, root, out, det = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
os.environ["CAP6_DATA_ROOT"] = root
os.environ["CAP6_OUT_DIR"] = out
os.environ["DISS_CAP6"] = os.path.join(out, "figs")
os.makedirs(os.path.join(out, "figs"), exist_ok=True)
sys.path.insert(0, code)
sys.path.insert(0, here)
import paper_figs
sys.modules["cap6_figs_v2"] = paper_figs      # calibration.py imports it by this name
sys.argv = ["calibration.py", code, root, out, det]
g = runpy.run_path(os.path.join(here, "calibration.py"), run_name="lib")
g["F"].DISS = os.path.join(out, "figs")
run, summarize = g["run"], g["summarize"]
res = []
for tau in [0.25, 0.5, 1.0, 2.0]:
    run.__globals__["TAU_GAP"] = tau          # read by calibration.run at call time
    res.append(summarize("tau", tau, *run(1.5e-5)))
json.dump(res, open(os.path.join(out, "tau_gap.json"), "w"), indent=1)
