# Which stage of decoding dominates the time?  Reads data/milestones/v{v}_s{sep}.txt
# from decode_pair_plane with dtcheck > 0 (columns: outcome time width height peak
# M1 M2 M3 M4).  Phases, over annihilated trials:
#   1  start -> M1   the two components merge
#   2  M1 -> M2      the merged blob splits into a 1-type and a 2-type piece
#                    (if M2 is skipped, M1 -> M3, and phase 3 is zero)
#   3  M2 -> M3      the 2-type piece breaks up
#   4  M3 -> M4      the single-type anyons annihilate

import glob
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

SRC = "data/milestones"
OUT = "img/decode_milestones.png"
VMAIN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.1
ROOT3 = 3 ** 0.5
DSEP = 1.5   # bond lengths per unit of sep: armchair seed string perpendicular to e1 (report e62359a)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NAMES = ["1  start → merge", "2  merged → split 1+2 types", "3  2-type piece breaks up", "4  last anyons annihilate"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

data = {}
for f in glob.glob(SRC + "/v*_s*.txt"):
    v, s = re.search(r"/v([\d.]+)_s(\d+)\.txt", f).groups()
    a = np.loadtxt(f, ndmin=2)
    if len(a):
        data[float(v), int(s)] = a

def phases(a):
    a = a[(a[:, 0] == 0) & (a[:, 5] >= 0) & (a[:, 7] >= 0)]
    m1, m2, m3, m4 = a[:, 5], a[:, 6], a[:, 7], a[:, 8]
    skip = m2 < 0
    end2 = np.where(skip, m3, m2)
    P = np.stack([m1, end2 - m1, np.where(skip, 0, m3 - m2), m4 - m3], axis=1)
    return P, skip.mean(), len(a)

vs = sorted({k[0] for k in data})
for v in vs:
    for s in sorted(t for vv, t in data if vv == v):
        a = data[v, s]
        P, sk, n = phases(a)
        m = P.mean(axis=0)
        print("v=%-5g d=%5.1f  n=%3d/%3d  skipM2=%.2f  mean phases %s  share %s" % (
            v, s * DSEP, n, len(a), sk, np.round(m, 0), np.round(m / m.sum(), 2)))

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

# left: share of the mean decoding time in each phase, v = VMAIN
ss = sorted(t for vv, t in data if vv == VMAIN)
M = np.array([phases(data[VMAIN, s])[0].mean(axis=0) for s in ss])
share = M / M.sum(axis=1, keepdims=True)
x = np.arange(len(ss))
bottom = np.zeros(len(ss))
for k in range(4):
    ax[0].bar(x, share[:, k], 0.7, bottom=bottom, color=SERIES[k], edgecolor="white", lw=2, label=NAMES[k])
    for i in range(len(ss)):
        if share[i, k] > 0.06:
            ax[0].text(i, bottom[i] + share[i, k] / 2, "%.0f%%" % (100 * share[i, k]), ha="center",
                       va="center", fontsize=8, color="white" if k in (0, 2) else INK)
    bottom += share[:, k]
ax[0].set_xticks(x, ["%.0f" % (s * DSEP) for s in ss])
ax[0].set_xlabel("initial separation $\\ell$ (bond lengths)")
ax[0].set_ylabel("share of mean decoding time")
ax[0].set_title("v_a = %g: where the time goes" % VMAIN, loc="left")
ax[0].set_ylim(0, 1)
ax[0].spines[["top", "right"]].set_visible(False)

# middle: mean duration of each phase vs d, v = VMAIN
d = np.array(ss) * DSEP
for k in range(4):
    E = [phases(data[VMAIN, s])[0][:, k] for s in ss]
    ax[1].errorbar(d, [e.mean() for e in E], yerr=[e.std() / len(e) ** 0.5 for e in E], fmt="-o",
                   color=SERIES[k], lw=2, ms=6, mec="white", mew=1.5, label=NAMES[k])
dd = np.array([0.8 * d[0], 1.2 * d[-1]])
y0 = M[-1, 0]
ax[1].plot(dd, y0 * (dd / d[-1]) ** 2, ":", color=REF, lw=1.2)
ax[1].annotate("∝ $\\ell^2$", (dd[-1], y0 * (dd[-1] / d[-1]) ** 2), xytext=(4, 0), textcoords="offset points",
               color=INK2, va="center")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel("initial separation $\\ell$ (bond lengths)")
ax[1].set_ylabel("mean phase duration (sweeps)")
ax[1].set_title("v_a = %g: phase durations (±1 s.e.)" % VMAIN, loc="left")
ax[1].grid(color=GRID, lw=0.8, which="both")
ax[1].spines[["top", "right"]].set_visible(False)

# right: share of phase 1 vs d for each v
for c, v, mk in zip(["#6a4ce2", "#257de0", "#ec4647"], vs, ["s", "o", "^"]):
    sv = sorted(t for vv, t in data if vv == v)
    Mv = np.array([phases(data[v, s])[0].mean(axis=0) for s in sv])
    ax[2].plot(np.array(sv) * DSEP, Mv[:, 0] / Mv.sum(axis=1), "-" + mk, color=c, lw=2, ms=6,
               mec="white", mew=1.2, label="v_a = %g" % v)
ax[2].set_xscale("log")
ax[2].set_ylim(0, 1)
ax[2].set_xlabel("initial separation $\\ell$ (bond lengths)")
ax[2].set_ylabel("phase 1 share of mean time")
ax[2].set_title("Start → merge share, by velocity", loc="left")
ax[2].grid(color=GRID, lw=0.8, which="both")
ax[2].spines[["top", "right"]].set_visible(False)
ax[2].legend(frameon=False, loc="upper right")

h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
n = min(x for x in (phases(a)[2] for a in data.values()) if x > 0)   # over points that are plotted
fig.suptitle("Decoding milestones on the unbounded plane (annihilated trials, %d+ per point; components checked every 0.25 sweeps)" % n,
             x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, OUT, dpi=130)
