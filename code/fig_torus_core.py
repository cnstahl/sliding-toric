# The stuck core of failing trial 466 rebuilt by hand with longer inner strings (code/analysis/torus_build.py):
# central backward vertex with n-edge type-1/2/3 strings along -e1/-e2/-e3 to three junctions, each
# with two m-edge legs ending in single-colour anyons.  Apply the backward move at the central vertex,
# then run on with the backward rule (decode_torus resume ... bw=1).  Usage: python3 code/fig_torus_core.py [n]
import os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
from torus_build import stuck_core
from torus_snap import load, FTYPE
from torus_draw import COL, EOFF, centres
from figsave import save
R3 = np.sqrt(3)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
lat, v0 = stuck_core(n=n)
IN, OUT = f"data/torus_fail/core_n{n}.bin", f"data/torus_fail/core_n{n}_bw.bin"
lat.write(IN)
subprocess.run(["bin/decode_torus", "resume", "1.5", "1", "1", IN, "0", str(v0), "40", "1", "0.25", OUT], check=True)
L, t, st, q = load(OUT)
C = centres(L)
VX = lat.vpos(v0); X0, Y0, W = VX[0], VX[1] + 2, 15
def inwin(P): return (abs(P[..., 0] - X0) < W + 1) & (abs(P[..., 1] - Y0) < W + 1)
E = np.arange(3 * L * L); seg = C[E // 3][:, None, :] + EOFF[E % 3]
E = E[inwin(seg.mean(1))]; seg = C[E // 3][:, None, :] + EOFF[E % 3]
frames = [(0, "constructed state"), (1, "right after the move")] + \
         [(min(np.searchsorted(t[2:], x) + 2, len(t) - 1), None) for x in (0.5, 1, 2, 4, 8, 16)]
fig, axs = plt.subplots(2, 4, figsize=(12.5, 6.8))
for ax, (k, lab) in zip(axs.flat, frames):
    s, qq = st[k], q[k]
    ax.add_collection(LineCollection(seg, colors="#e2e2e2", linewidths=0.4, zorder=0))
    ft = FTYPE[s[E]]
    for i in range(3):
        m = ft == i + 1
        ax.add_collection(LineCollection(seg[m], colors=COL[i], linewidths=2, zorder=1))
    v = np.nonzero(qq)[0]
    P = C[v // 2] + np.where((v % 2)[:, None] == 0, [1, 0], [0.5, R3 / 2])
    for i in range(3):
        m = ((qq[v] >> i) & 1 == 1) & inwin(P)
        ax.plot(P[m, 0], P[m, 1], "o", ms=7, mfc=COL[i], mec="#191919", mew=1, zorder=3)
    ax.plot(*VX, "o", ms=12, mfc="none", mec="#191919", mew=1, zorder=2)
    ax.set_xlim(X0 - W, X0 + W); ax.set_ylim(Y0 - W, Y0 + W); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#cccccc")
    ax.set_title(lab or f"$t = {t[k]:.2g}$", loc="left", fontsize=10)
fig.suptitle(f"Stuck core with {n}-edge inner strings: backward move at the ringed vertex, then the dynamics with the new rule "
             "(type 1, 2, 3 = red, green, blue)", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
save(fig, f"torus_core_n{n}")
