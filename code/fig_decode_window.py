# The working window in v on the unbounded plane, from the merged Sherlock sweep
# (data/plane2/v{v}_s{sep}.txt; columns outcome time width height peak, with
# outcome 0 annihilated, 2 timeout at tmax, 3 span exceeded wmax).
# Left: P(annihilated) vs v, one curve per separation.  Right: how the failures
# split into timeouts (too slow) and escapes (too fast).

import glob
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/plane2"
OUT = sys.argv[2] if len(sys.argv) > 2 else "img/decode_window.png"
ROOT3 = 3 ** 0.5
DSEP = 1.5   # bond lengths per unit of sep: armchair seed string perpendicular to e1 (report e62359a)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

data = {}
for f in glob.glob(SRC + "/v*_s*.txt"):
    v, s = re.search(r"/v([\d.]+)_s(\d+)\.txt", f).groups()
    data[float(v), int(s)] = np.loadtxt(f, ndmin=2)
ss = sorted({k[1] for k in data})
ntr = min(len(a) for a in data.values())

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1.3, 1, 1]})

for c, s in zip(SERIES, ss):
    vs = sorted(v for v, t in data if t == s)
    p = np.array([(data[v, s][:, 0] == 0).mean() for v in vs])
    n = np.array([len(data[v, s]) for v in vs])
    e = np.sqrt(np.maximum(p * (1 - p), 1 / n) / n)
    lab = "$\\ell$ = %.1f" % (s * DSEP)
    ax[0].errorbar(vs, p, yerr=e, fmt="-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=lab)
    ax[1].plot(vs, [(data[v, s][:, 0] == 2).mean() for v in vs], "-o", color=c, lw=2, ms=5,
               mec="white", mew=1.2, label=lab)
    ax[2].plot(vs, [(data[v, s][:, 0] == 3).mean() for v in vs], "-o", color=c, lw=2, ms=5,
               mec="white", mew=1.2, label=lab)

for a, ylab, title in ((ax[0], "P(annihilated)", "Success on the unbounded plane"),
                       (ax[1], "P(timeout)", "Too slow: not annihilated by t = 50 000"),
                       (ax[2], "P(escape)", "Too fast: span exceeded 2048 cells")):
    a.set_xlabel("anyon slide rate  v_a")
    a.set_ylabel(ylab)
    a.set_ylim(-0.02, 1.02)
    a.set_title(title, loc="left")
    a.grid(color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
ax[2].legend(frameon=False, title="separation\n(bond lengths)", loc="center left", bbox_to_anchor=(1, 0.5))
fig.suptitle("Sliding decoder, Sherlock sweep: %d+ trials per point" % ntr,
             x=0.01, ha="left")
fig.tight_layout()
save(fig, OUT, dpi=130)
