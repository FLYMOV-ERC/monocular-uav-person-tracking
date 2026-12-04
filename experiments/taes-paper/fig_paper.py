"""Figures 3 and 4 of the paper (proposed filter, flight 1), drawn with
paper_figs.py.  It is the same run as the "proposed" configuration of
final_runs.py; only the figure styling differs.  Writes fig_paper_stats.json.

Usage: python fig_paper.py <code dir> <tracker root> <out dir> <detections f1> <figs dir>
"""
import sys, os, json, runpy
code, root, out, det, figs = sys.argv[1:6]
here = os.path.dirname(os.path.abspath(__file__))
os.environ["CAP6_DATA_ROOT"] = root
os.environ["CAP6_OUT_DIR"] = out
os.environ["DISS_CAP6"] = figs
os.makedirs(out, exist_ok=True)
os.makedirs(figs, exist_ok=True)
sys.path.insert(0, code)
sys.path.insert(0, here)
import paper_figs
sys.modules["cap6_figs_v2"] = paper_figs      # calibration.py imports it by this name
sys.argv = ["calibration.py", code, root, out, det]
g = runpy.run_path(os.path.join(here, "calibration.py"), run_name="lib")
g["F"].DISS = figs
st, log = g["run"](sigma=1.5e-5, gate=9.21, reinit=True)
json.dump(st, open(os.path.join(out, "fig_paper_stats.json"), "w"), indent=1)
print(json.dumps({k: st.get(k) for k in ("in_view", "all", "n_excluded_offaxes", "n_excluded")}, indent=1))
