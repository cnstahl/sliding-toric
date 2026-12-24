# Experiment 2, measured directly (decode_pair_plane init 3): an e1 pair 1000 cells
# apart, so each end acts like a lone e1 on a semi-infinite type-1 flux string.
# data/e1legs/v{v}.txt: trial t n_flux_off_string n_anyons mean_height
# Below v_c the U (legs + lifted corners) should reach a steady size; above v_c the
# legs grow linearly.  Walk-model prediction per anyon above v_c:
#   flux rate v_a - 1 edges/sweep, height rate sqrt3/2 x that (bond lengths/sweep),
#   on the report's lattice (e62359a: horizontal edges, e1 up; the seeded string is an
#   armchair line perpendicular to e1).

import glob
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

OUT = "img/e1legs.png"
VC = 1.0
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac",
        "#0f4a96", "#0e3d7e"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

def ramp(i, n):
    return RAMP[int(round(2 + i * (len(RAMP) - 3) / max(n - 1, 1)))]

def pred(v):
    return np.where(v > VC, v - 1, 0.0)

data = {}
for f in glob.glob("data/e1legs/v*.txt"):
    a = np.loadtxt(f, ndmin=2)
    if len(a):
        data[float(re.search(r"/v([\d.]+)\.txt", f).group(1))] = a
vs = sorted(data)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
slopes = {"f": [], "h": []}
for i, v in enumerate(vs):
    a = data[v]
    a = a[a[:, 3] == 2]                       # both ends still present
    t = np.round(a[:, 1]).astype(int)
    tt = np.unique(t)
    F = np.array([a[t == k, 2].mean() / 2 for k in tt])     # per anyon
    H = np.array([a[t == k, 4].mean() for k in tt])
    c = ramp(i, len(vs))
    ax[0].plot(tt, F, color=c, lw=2, label="$v_a^0$ = %g" % v)
    ax[1].plot(tt, H, color=c, lw=2, label="$v_a^0$ = %g" % v)
    late = tt >= tt[-1] / 2
    slopes["f"].append(np.polyfit(tt[late], F[late], 1)[0])
    slopes["h"].append(np.polyfit(tt[late], H[late], 1)[0])
    q = [np.argmin(abs(tt - k)) for k in (100, 300, 600, 900)]
    print("v=%-5g flux/anyon at t=100,300,600,900: %s   height: %s   late slopes f=%.3f h=%.3f  pred f=%.3f h=%.3f" % (
        v, np.round(F[q], 1), np.round(H[q], 1), slopes["f"][-1], slopes["h"][-1], pred(v), 3 ** 0.5 / 2 * pred(v)))

vv = np.linspace(min(vs), max(vs), 200)
ax[2].plot(vv, pred(vv), "--", color=REF, lw=1.5, label="flux: $v_a^0$ − 1")
ax[2].plot(vv, 3 ** 0.5 / 2 * pred(vv), ":", color=REF, lw=1.5, label="height: (√3/2) × that")
ax[2].plot(vs, slopes["f"], "o", color=RAMP[6], ms=7, mec="white", mew=1.5, label="flux per anyon (measured)")
ax[2].plot(vs, slopes["h"], "s", color="#f47230", ms=7, mec="white", mew=1.5, label="height (measured)")
ax[2].axvline(VC, color=REF, lw=1, ls=":")
ax[2].annotate("v_c = 1", (VC, min(slopes["f"]) * 0.6), xytext=(5, 0), textcoords="offset points",
               ha="left", color=INK2)
ax[2].axhline(0, color=REF, lw=1)

ax[0].set_ylabel("flux edges off the seeded string, per anyon")
ax[0].set_title("Leg flux vs time", loc="left")
ax[1].set_ylabel("mean anyon height (bond lengths)")
ax[1].set_title("Height above the seeded string vs time", loc="left")
ax[2].set_xlabel("anyon slide rate  $v_a^0$")
ax[2].set_ylabel("late-time growth rate (per sweep)")
ax[2].set_title("Growth over the second half of the run", loc="left")
for a in ax[:2]:
    a.set_xlabel("time (sweeps)")
    a.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
ax[2].legend(frameon=False, fontsize=8, loc="upper left")
for a in ax:
    a.grid(color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
n = len(np.unique(data[vs[0]][:, 0]))
fig.suptitle("e1 anyons on a long type-1 flux string (pair 1000 cells apart, %d runs per $v_a^0$)" % n, x=0.01, ha="left")
fig.tight_layout()
save(fig, OUT, dpi=130)
