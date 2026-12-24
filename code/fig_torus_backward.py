# The backward-vertex rule on the stuck junction of failing trial 466 (L=96, p=0.045, v_a^0=1.5, v_f^0=1).
# decode_torus resume: load the t = 50 frame, apply B^1, B^2, B^3 on the +e1, +e2, +e3 faces of the
# backward central vertex (8760, R vertex of hexagon (45, 60)), then run on with the backward rule.
# Flux types 1, 2, 3 = red, green, blue; the backward vertex is ringed.
import os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
from torus_snap import load, FTYPE
from torus_draw import COL, EOFF, centres
from figsave import save
R3 = np.sqrt(3)
SNAP = "data/torus_fail/bw466_short.bin"
if not os.path.exists(SNAP):
    if not os.path.exists("data/torus_fail/snap_466.bin"): subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_torus_failure.py")], check=True)
    subprocess.run(["bin/decode_torus", "resume", "1.5", "1", "1", "data/torus_fail/snap_466.bin", "50", "8760",
                    "12", "1", "0.25", SNAP], check=True)
L, t, st, q = load(SNAP)
C = centres(L)
X0, Y0, W = 1.5 * 45 + 1, R3 * 60.5, 11
VX = C[8760 // 2] + [1, 0]
def inwin(P): return (abs(P[..., 0] - X0) < W + 1) & (abs(P[..., 1] - Y0) < W + 1)
E = np.arange(3 * L * L); seg = C[E // 3][:, None, :] + EOFF[E % 3]
E = E[inwin(seg.mean(1))]; seg = C[E // 3][:, None, :] + EOFF[E % 3]
frames = [(0, "before (t = 50)"), (1, "right after the move")] + \
         [(np.searchsorted(t[2:], x) + 2, None) for x in (0.25, 0.5, 1, 2, 4, 8)]
fig, axs = plt.subplots(2, 4, figsize=(12.5, 6.8))
for ax, (k, lab) in zip(axs.flat, frames):
    s, qq = st[k], q[k]
    ax.add_collection(LineCollection(seg, colors="#dddddd", linewidths=0.5, zorder=0))
    ft = FTYPE[s[E]]
    for i in range(3):
        m = ft == i + 1
        ax.add_collection(LineCollection(seg[m], colors=COL[i], linewidths=2.2, zorder=1))
    v = np.nonzero(qq)[0]
    P = C[v // 2] + np.where((v % 2)[:, None] == 0, [1, 0], [0.5, R3 / 2])
    for i in range(3):
        m = ((qq[v] >> i) & 1 == 1) & inwin(P)
        ax.plot(P[m, 0], P[m, 1], "o", ms=7, mfc=COL[i], mec="#191919", mew=1, zorder=3)
    ax.plot(*VX, "o", ms=13, mfc="none", mec="#191919", mew=1, zorder=2)
    ax.set_xlim(X0 - W, X0 + W); ax.set_ylim(Y0 - W, Y0 + W); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#cccccc")
    ax.set_title(lab or f"$t = 50 + {t[k]:.2g}$", loc="left", fontsize=10)
fig.suptitle("Backward-vertex move at the ringed vertex, then the dynamics with the new rule (flux types 1, 2, 3 = red, green, blue)",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
save(fig, "torus_backward_L96")
