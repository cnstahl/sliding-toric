# Zoom on the stuck junction of failing trial 466 (L=96, p=0.045, v_a^0=1.5, v_f^0=1) at t = 50.
# Flux edges coloured by type (1, 2, 3 = red, green, blue) and anyons, in a fixed window on the
# junction, at several times: the junction's red (type-1) segment runs along -e1, and type-1 flux
# parallel to e1 never slides.  Usage: python3 code/fig_torus_junction.py [t1 t2 ...]
import os, sys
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
TS = [float(x) for x in sys.argv[1:]] or [50, 100, 150, 200]
L, t, st, q = load("data/torus_fail/snap_466.bin")
C = centres(L)
X0, Y0, W = 1.5 * 45 + 0.5, R3 * 60.5, 6.5           # window centre near the junction, half-width
def inwin(P): return (abs(P[..., 0] - X0) < W + 1) & (abs(P[..., 1] - Y0) < W + 1)
E = np.arange(3 * L * L); seg = C[E // 3][:, None, :] + EOFF[E % 3]
E = E[inwin(seg.mean(1))]; seg = C[E // 3][:, None, :] + EOFF[E % 3]
fig, axs = plt.subplots(1, len(TS), figsize=(3.6 * len(TS), 4.0))
axs = np.atleast_1d(axs)
for ax, TT in zip(axs, TS):
    k = min(np.searchsorted(t, TT), len(t) - 1); s, qq = st[k], q[k]
    ax.add_collection(LineCollection(seg, colors="#d0d0d0", linewidths=0.7, zorder=0))
    ft = FTYPE[s[E]]
    for i in range(3):
        m = ft == i + 1
        ax.add_collection(LineCollection(seg[m], colors=COL[i], linewidths=3, zorder=1))
    v = np.nonzero(qq)[0]
    P = C[v // 2] + np.where((v % 2)[:, None] == 0, [1, 0], [0.5, R3 / 2])
    for i in range(3):
        m = ((qq[v] >> i) & 1 == 1) & inwin(P)
        ax.plot(P[m, 0], P[m, 1], "o", ms=9, mfc=COL[i], mec="#191919", mew=1, zorder=3)
    ax.set_xlim(X0 - W, X0 + W); ax.set_ylim(Y0 - W, Y0 + W); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#cccccc")
    ax.set_title(f"$t={t[k]:.0f}$", loc="left", fontsize=10)
fig.suptitle("Junction of failing trial 466 ($L=96$, $p=0.045$): flux of type 1, 2, 3 in red, green, blue",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
save(fig, "torus_junction_L96")
