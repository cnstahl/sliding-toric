# A slow L=192 decoding trial (p=0.064, BW rule on): trial index 4 of the local rerun
# "decode_torus -bw 192 1.5 1 0.064 5 20000 1123608304 -1 200 data/torus_fail/timeout_L192.bin"
# (the seed of Sherlock chunk c15; the local binary does not reproduce Sherlock's trajectories, so this
# is not the Sherlock timeout itself).  Anyons are gone to 6 by t ~ 1000 but the last ones take ~10^4.
import os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
from torus_snap import load
from torus_draw import draw
from figsave import save
# "early" as first argument: the same trials rerun to tmax 1500 with a snapshot every 10 time steps
EARLY = len(sys.argv) > 1 and sys.argv[1] == "early"
if EARLY: sys.argv.pop(1)
SNAP = "data/torus_fail/timeout_L192" + ("_early" if EARLY else "") + ".bin"
if not os.path.exists(SNAP):
    subprocess.run(["bin/decode_torus", "-bw", "192", "1.5", "1", "0.064", "5", "1500" if EARLY else "20000",
                    "1123608304", "-1", "10" if EARLY else "200", SNAP], check=True)
L, t, st, q = load(SNAP)
i0 = [i for i in range(1, len(t)) if t[i] < t[i - 1]][3]          # start of trial index 4
t, st, q = t[i0:], st[i0:], q[i0:]
T = [float(x) for x in sys.argv[1:]] or [200, 1000, 3000, 5000, 7000, 9000, 10000, t[-1]]
fig, axs = plt.subplots(2, 4, figsize=(13, 7.6))
for ax, TT in zip(axs.flat, T):
    k = min(np.searchsorted(t, TT), len(t) - 1)
    draw(ax, L, st[k], q[k], lw=0.6, ms=6)
    ax.set_title(f"$t = {t[k]:.0f}$, {np.count_nonzero(q[k])} anyon vertices", fontsize=9, loc="left")
fig.suptitle("$L=192$, $p=0.064$, BW rule: a slow trial (flux and anyons of colour 1, 2, 3 in red, green, blue)",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
save(fig, "torus_slow_L192" + ("_early" if EARLY else ""))
