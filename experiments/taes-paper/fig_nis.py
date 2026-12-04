"""Consistency figure of the paper: in-view NIS against the pose variance, on
flight 1 (calibration) and flight 2 (independent test).  Data:
flight2_results.json (YOLO11s detections, chi-square gate, re-initialization).

Usage: python fig_nis.py <flight2_results.json> <out.pdf>
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1:3]
D = json.load(open(src))
C1, C2 = "#2a78d6", "#eb6834"          # categorical slots 1 and 2
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

X_OFF = 1.5e-6                          # where "term off" (Sigma = 0) is drawn
SEL = 1.5e-5


def series(name):
    runs = [r for r in D[name]["runs"] if r["tag"] == "pose"]
    s = np.array([r["scale"] for r in runs]); x = np.where(s == 0, X_OFF, s)
    return x, np.array([r["mean"] for r in runs]), np.array([r["median"] for r in runs]), \
        np.array([r["frac"] for r in runs]), runs


# the two panels side by side, to save height in the column
plt.rcParams.update({"font.size": 7})
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75),
                           gridspec_kw=dict(wspace=0.42))
for name, c, mk, ls, lab in (("f1_corrected", C1, "o", "-", "Flight 1 (calibration)"),
                             ("f2_onboard", C2, "s", "--", "Flight 2 (test)")):
    x, m, med, fr, runs = series(name)
    on = x > X_OFF
    a.plot(x[on], m[on], ls=ls, color=c, lw=2, marker=mk, ms=4.5, label=lab, zorder=3)
    a.plot(x[~on], m[~on], ls="none", color=c, marker=mk, ms=4.5, zorder=3)
    b.plot(x[on], fr[on], ls=ls, color=c, lw=2, marker=mk, ms=4.5, zorder=3)
    b.plot(x[~on], fr[~on], ls="none", color=c, marker=mk, ms=4.5, zorder=3)
    lo, hi = runs[0]["lo"], runs[0]["hi"]

a.axhspan(lo, hi, color="#d9d8d2", zorder=1, lw=0)
a.axhline(2, color=MUTED, lw=0.8, zorder=2)
a.text(2.2e-6, 1.6, "$\\chi^2_2$ mean\n(95% int.)", color=MUTED, fontsize=6, ha="left", va="top")
a.set_yscale("log"); a.set_ylabel("mean in-view NIS")
h, l = a.get_legend_handles_labels()
b.legend(h, l, frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.03, 0.6))
b.axhline(0.95, color=MUTED, lw=0.8)
b.text(9e-5, 0.935, "95%", color=MUTED, fontsize=6, ha="right", va="top")
b.set_ylabel("fraction of NIS below 5.99"); b.set_ylim(0.35, 1.02)
for ax in (a, b):
    ax.set_xscale("log")
    ax.axvline(SEL, color=INK, lw=0.8, ls=":")
    ax.grid(True, which="major", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xticks([X_OFF, 1e-5, 1e-4])
    ax.set_xticklabels(["off", r"$10^{-5}$", r"$10^{-4}$"])
    ax.set_xlabel(r"$\sigma^2_{\mathrm{pose}}$ (rad$^2$, m$^2$)")
b.text(SEL * 1.08, 0.40, "calibrated\non flight 1", fontsize=6, color=INK, va="bottom")
a.set_title("(a)", fontsize=7, pad=3)
b.set_title("(b)", fontsize=7, pad=3)
fig.savefig(out, bbox_inches="tight")
print("saved", out)
