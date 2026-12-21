# Mean time and mean space needed to decode vs initial separation, on the unbounded
# plane (data/plane/v{v}_s{sep}.txt from decode_pair_plane.c), for velocities in the
# working window.  Averages are over trials that annihilated (outcome 0); the
# fraction that did is printed next to the figure's data in the console.
# Space = largest extent of the touched region, max(width, height) cells, converted
# to bond lengths (d = 1.5 sep for the armchair seed string of report e62359a; the extent is
# the larger of span_e1 and span_perp when present, else the cell-axis span times sqrt3).

import glob
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/plane"
OUT = sys.argv[2] if len(sys.argv) > 2 else "img/decode_scaling.png"
VS = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1.0, 1.05, 1.1, 1.2]
ROOT3 = 3 ** 0.5
DSEP = 1.5   # bond lengths per unit of sep: armchair seed string perpendicular to e1 (report e62359a)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

data = {}
for f in glob.glob(SRC + "/v*_s*.txt"):
    v, s = re.search(r"/v([\d.]+)_s(\d+)\.txt", f).groups()
    a = np.loadtxt(f, ndmin=2)
    if len(a):
        data[float(v), int(s)] = a

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

for c, v in zip(SERIES, VS):
    ss = sorted(s for vv, s in data if vv == v)
    if not ss:
        continue
    d = np.array(ss) * DSEP
    T, Te, X, Xe = [], [], [], []
    for s in ss:
        a = data[v, s]
        ok = a[a[:, 0] == 0]
        t = ok[:, 1]
        x = np.maximum(ok[:, 5], ok[:, 6]) if ok.shape[1] >= 7 else np.maximum(ok[:, 2], ok[:, 3]) * ROOT3
        T.append(t.mean()); Te.append(t.std() / len(t) ** 0.5)
        X.append(x.mean()); Xe.append(x.std() / len(x) ** 0.5)
        print("v=%-5g d=%5.1f  P(annihilated)=%.3f  <T>=%8.1f  <span>=%6.1f" %
              (v, s * DSEP, (a[:, 0] == 0).mean(), t.mean(), x.mean()))
    for a, y, e in ((ax[0], T, Te), (ax[1], X, Xe)):
        a.errorbar(d, y, yerr=e, fmt="-o", color=c, lw=2, ms=6, mec="white", mew=1.5,
                   capsize=0, label="v_a = %g" % v)

# guide lines through the first velocity's data at the largest separation
dmax = max(s for _, s in data) * DSEP
dmin = min(s for _, s in data) * DSEP
dd = np.logspace(np.log10(0.8 * dmin), np.log10(1.2 * dmax), 50)
for a, p, lab in ((ax[0], 2, "∝ $\\ell^2$"), (ax[1], 1, "∝ $\\ell$")):
    lines = [l for l in a.get_lines() if len(l.get_xdata())]
    if lines:
        x0, y0 = lines[0].get_xdata()[-1], lines[0].get_ydata()[-1]
        a.plot(dd, y0 * (dd / x0) ** p, ":", color=REF, lw=1.2, label=lab)
        a.annotate(lab, (dd[-1], y0 * (dd[-1] / x0) ** p), xytext=(4, 0),
                   textcoords="offset points", color=INK2, va="center")

for a, ylab, title in ((ax[0], "mean time to decode (sweeps)", "Time"),
                       (ax[1], "mean span of touched region (bond lengths)", "Space")):
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("initial separation $\\ell$ (bond lengths)")
    a.set_ylabel(ylab)
    a.set_title(title + "  (annihilated trials only, ±1 s.e.)", loc="left")
    a.grid(color=GRID, lw=0.8, which="both")
    a.spines[["top", "right"]].set_visible(False)
ax[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.suptitle("Sliding decoder on the unbounded plane: cost vs separation", x=0.01, ha="left")
fig.tight_layout()
save(fig, OUT, dpi=130)
