# Experiment 2 (e1 pair joined by type-1 flux), plotted to expose v_c: the median
# time per unit separation, T/d.  Below v_c, T is linear in d and T/d levels off;
# above v_c, T grows like d^2 and T/d keeps growing.  Reads data/e1pair/v{v}_s{sep}.txt
# (outcome time width height peak; outcome 0 = annihilated).  Medians are over
# annihilated trials; hollow markers flag points where some trials did not
# annihilate, so the median there is biased low.

import glob
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

OUT = "img/e1pair_Td.png"
VMAX = 1.5
ROOT3 = 3 ** 0.5
DSEP = 1.5   # bond lengths per unit of sep: armchair seed string perpendicular to e1 (report e62359a)
VC = 1.0
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac",
        "#0f4a96", "#0e3d7e"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

def ramp(i, n):
    return RAMP[int(round(2 + i * (len(RAMP) - 3) / max(n - 1, 1)))]

pair = {}
for f in glob.glob("data/e1pair/v*_s*.txt"):
    v, s = re.search(r"/v([\d.]+)_s(\d+)\.txt", f).groups()
    if float(v) <= VMAX:
        pair[float(v), int(s)] = np.loadtxt(f, ndmin=2)
vs = sorted({k[0] for k in pair})
ss = sorted({k[1] for k in pair})

def td(v, s):
    a = pair[v, s]
    ok = a[a[:, 0] == 0, 1]
    return np.median(ok) / (s * DSEP), (a[:, 0] == 0).mean()

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

for i, v in enumerate(vs):
    c = ramp(i, len(vs))
    d = np.array(ss) * DSEP
    y, p = np.array([td(v, s) for s in ss]).T
    ax[0].plot(d, y, "-", color=c, lw=2, label="v_a = %g" % v)
    full = p == 1
    ax[0].plot(d[full], y[full], "o", color=c, ms=6, mec="white", mew=1.2)
    ax[0].plot(d[~full], y[~full], "o", mfc="white", mec=c, mew=1.8, ms=6)
    print("v=%-5g T/d: " % v + "  ".join("%.2f%s" % (a, "" if b == 1 else "*") for a, b in zip(y, p)))
ax[0].axhline(2 / 3, color=REF, lw=1, ls=":")
ax[0].annotate("2/3 (v = 0, exact)", (d[0], 2 / 3), xytext=(0, -12), textcoords="offset points",
               color=INK2, fontsize=8)
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("initial separation $\\ell$ (bond lengths)")
ax[0].set_ylabel("median T / $\\ell$ (sweeps per bond length)")
ax[0].set_title("Levels off below v_c, keeps growing above", loc="left")
ax[0].legend(frameon=False, ncol=2, fontsize=8, loc="upper left")

for c, s in zip(SERIES, ss):
    y, p = np.array([td(v, s) for v in vs]).T
    vv = np.array(vs)
    ax[1].plot(vv, y, "-", color=c, lw=2, label="$\\ell$ = %.0f" % (s * DSEP))
    full = p == 1
    ax[1].plot(vv[full], y[full], "o", color=c, ms=6, mec="white", mew=1.2)
    ax[1].plot(vv[~full], y[~full], "o", mfc="white", mec=c, mew=1.8, ms=6)
ax[1].axvline(VC, color=REF, lw=1, ls=":")
ax[1].annotate("v_c = 1", (VC, 30), xytext=(-5, 0), textcoords="offset points", ha="right", color=INK2)
ax[1].set_yscale("log")
ax[1].set_xlabel("anyon slide rate  v_a")
ax[1].set_ylabel("median T / $\\ell$ (sweeps per bond length)")
ax[1].set_title("Curves for different $\\ell$ separate above v_c", loc="left")
ax[1].legend(frameon=False, title="separation\n(bond lengths)", loc="center left", bbox_to_anchor=(1, 0.5))

for a in ax:
    a.grid(color=GRID, lw=0.8, which="both")
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("e1 pair joined by flux: time per unit separation (100 trials per point; hollow = some trials did not annihilate)",
             x=0.01, ha="left")
fig.tight_layout()
save(fig, OUT, dpi=130)
