# Decoding on the unbounded plane (decode_pair_plane.c), read from data/plane/v{v}_s{sep}.txt
# (columns: outcome 0=annihilated 2=timeout 3=span>wmax, time, width, height, peak active).
# A trial counts as a success on a system of size W if it annihilated with the
# touched region spanning fewer than W cells along both cell axes: such a chain cannot
# wind an L=W torus, so this is a lower bound on the torus success probability.
# The torus results from data/sweep/ are overlaid for comparison.

import glob
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

OUT = "img/decode_plane.png"
ROOT3 = 3 ** 0.5
DSEP = 1.5   # bond lengths per unit of sep: armchair seed string perpendicular to e1 (report e62359a)
WS = [32, 64, 128, 256]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

def load(pattern, rx):
    d = {}
    for f in glob.glob(pattern):
        v, s = re.search(rx, f).groups()
        a = np.loadtxt(f, ndmin=2)
        if len(a):
            d[float(v), int(s)] = a
    return d

plane = load("data/plane/v*_s*.txt", r"/v([\d.]+)_s(\d+)\.txt")
torus = load("data/sweep/L32_v*_s*.txt", r"_v([\d.]+)_s(\d+)\.txt")
vs = sorted({k[0] for k in plane})
ss = sorted({k[1] for k in plane})

def p_succ(a, W):
    return ((a[:, 0] == 0) & (np.maximum(a[:, 2], a[:, 3]) < W)).mean()

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(2, 2, figsize=(14, 9))

def style(a):
    a.grid(color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)

for a, s in ((ax[0, 0], 4), (ax[0, 1], 10)):
    for c, W in zip(SERIES, WS):
        a.plot(vs, [p_succ(plane[v, s], W) for v in vs], "-o", color=c, lw=2, ms=6,
               mec="white", mew=1.5, label="span < %d" % W)
    tv = sorted(v for v, t in torus if t == s)
    a.plot(tv, [(torus[v, s][:, 0] == 0).mean() for v in tv], "--", color=REF, lw=1.5,
           label="torus L = 32")
    a.set_ylim(-0.02, 1.02)
    a.set_xlabel("anyon slide rate  v_a")
    a.set_ylabel("P(success)")
    a.set_title("initial separation %.1f bond lengths" % (s * DSEP), loc="left")
    style(a)
ax[0, 1].legend(frameon=False, title="plane, success if", loc="center left", bbox_to_anchor=(1, 0.5))

# heatmap: annihilated before the span reached 256
Z = np.array([[p_succ(plane[v, s], 256) for s in ss] for v in vs])
a = ax[1, 0]
im = a.imshow(Z.T, origin="lower", aspect="auto", cmap=SEQ, vmin=0, vmax=1)
a.set_xticks(range(len(vs)), ["%g" % v for v in vs], rotation=60)
a.set_yticks(range(len(ss)), ["%.1f" % (s * DSEP) for s in ss])
a.set_xlabel("anyon slide rate  v_a")
a.set_ylabel("initial separation (bond lengths)")
a.set_title("plane: P(annihilate before span reaches 256)", loc="left")
for i in range(len(vs)):
    for j in range(len(ss)):
        a.text(i, j, "%.2f" % Z[i, j], ha="center", va="center", fontsize=6,
               color="white" if Z[i, j] > 0.55 else INK)
fig.colorbar(im, ax=a, fraction=0.046)

a = ax[1, 1]
for c, s in zip(SERIES, (1, 4, 8, 14)):
    med = []
    for v in vs:
        x = plane[v, s]
        ok = x[x[:, 0] == 0, 1]
        med.append(np.median(ok) if len(ok) else np.nan)
    a.plot(vs, med, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label="$\\ell$ = %.1f" % (s * DSEP))
a.set_yscale("log")
a.set_xlabel("anyon slide rate  v_a")
a.set_ylabel("median time to annihilation")
a.set_title("plane, annihilated trials only; time in sweeps", loc="left", color=INK2, fontsize=9)
a.legend(frameon=False, title="separation", loc="center left", bbox_to_anchor=(1, 0.5))
style(a)

n = min(len(x) for x in plane.values())
fig.suptitle("Sliding decoder on an unbounded plane  (%d trials per point, tmax 5000)" % n, x=0.01, ha="left")
fig.tight_layout()
save(fig, OUT, dpi=130)
