# Success probability and time to success of the sliding decoder for a seeded
# e1e2e3 pair, versus velocity v and initial separation.  Reads the per-trial
# output of decode_pair.c from data/sweep/L{L}_v{v}_s{sep}.txt
# (columns: outcome 0=success 1=wrap 2=timeout, time, max anyons, final flux).

import glob
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

L = int(sys.argv[1]) if len(sys.argv) > 1 else 32
OUT = "img/decode_sweep_L%d.png" % L
ROOT3 = 3 ** 0.5
DSEP = 1.5   # bond lengths per unit of sep: armchair seed string perpendicular to e1 (report e62359a)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

data = {}
for f in glob.glob("data/sweep/L%d_v*_s*.txt" % L):
    v, s = re.search(r"_v([\d.]+)_s(\d+)\.txt", f).groups()
    a = np.loadtxt(f, ndmin=2)
    if len(a):
        data[float(v), int(s)] = a
vs = sorted({k[0] for k in data})
ss = sorted({k[1] for k in data})

def stat(v, s):
    a = data.get((v, s))
    if a is None:
        return [np.nan] * 5
    n = len(a)
    ok = a[a[:, 0] == 0, 1]
    return [(a[:, 0] == 0).mean(), (a[:, 0] == 1).mean(), (a[:, 0] == 2).mean(),
            np.median(ok) if len(ok) else np.nan, n]

S = np.array([[stat(v, s) for s in ss] for v in vs])   # [v, s, field]
dist = np.array(ss) * DSEP                              # bond lengths

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(2, 2, figsize=(14, 9))

def heat(a, Z, title):
    im = a.imshow(Z.T, origin="lower", aspect="auto", cmap=SEQ, vmin=0, vmax=1)
    a.set_xticks(range(len(vs)), ["%g" % v for v in vs], rotation=60)
    a.set_yticks(range(len(ss)), ["%.1f" % d for d in dist])
    a.set_xlabel("anyon slide rate  v_a")
    a.set_ylabel("initial separation (bond lengths)")
    a.set_title(title, loc="left")
    for i in range(len(vs)):
        for j in range(len(ss)):
            if not np.isnan(Z[i, j]):
                a.text(i, j, "%.2f" % Z[i, j], ha="center", va="center", fontsize=6,
                       color="white" if Z[i, j] > 0.55 else INK)
    fig.colorbar(im, ax=a, fraction=0.046)

heat(ax[0, 0], S[:, :, 0], "P(success)")
heat(ax[0, 1], S[:, :, 1], "P(wrap)   [P(timeout) = 1 - success - wrap]")

pick = [s for s in (1, 4, 8, 14) if s in ss]
for a, field, ylab in ((ax[1, 0], 0, "P(success)"), (ax[1, 1], 3, "median time to success")):
    for c, s in zip(SERIES, pick):
        j = ss.index(s)
        a.plot(vs, S[:, j, field], "-o", color=c, lw=2, ms=6, mec="white", mew=1.5,
               label="$\\ell$ = %.1f" % (s * DSEP))
    a.set_xlabel("anyon slide rate  v_a")
    a.set_ylabel(ylab)
    a.grid(color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, title="separation", loc="center left", bbox_to_anchor=(1, 0.5))
ax[1, 0].set_ylim(-0.02, 1.02)
ax[1, 1].set_yscale("log")
ax[1, 1].set_title("successful trials only; time in sweeps", loc="left", color=INK2, fontsize=9)
n = int(np.nanmin(S[:, :, 4]))
fig.suptitle("Sliding decoder, composite pair on a %dx%d torus  (%d+ trials per point)" % (L, L, n),
             x=0.01, ha="left")
fig.tight_layout()
save(fig, OUT, dpi=130)
