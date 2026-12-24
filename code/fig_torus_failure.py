# Anatomy of a large-L decoding failure (decode_torus replay mode).  Replays failing trial 466 of
# the replayable run "decode_torus 96 1.5 1 0.045 1000 20000 777 0" (data/torus_fail/), saving a
# snapshot every time step, and draws it: the six-anyon three-legged net at t ~ 50 whose junction
# never moves, the legs growing at v_a^- until they wrap, and the winding colour-2 loop left behind.
import os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
from torus_snap import load
from torus_draw import draw
from figsave import save
TR, SNAP = 466, "data/torus_fail/snap_466.bin"
if not os.path.exists(SNAP):
    subprocess.run(["bin/decode_torus", "96", "1.5", "1", "0.045", "1", "20000", "777", str(TR), "1", SNAP], check=True)
L, t, st, q = load(SNAP)
T = [0, 50, 150, 263, 400, 477, 520, t[-1]]
fig, axs = plt.subplots(2, 4, figsize=(12, 7.2))
for ax, TT in zip(axs.flat, T):
    k = min(np.searchsorted(t, TT), len(t) - 1)
    draw(ax, L, st[k], q[k], lw=0.9 if TT > 0 else 0.4, ms=5 if TT > 0 else 1.5)
    ax.set_title(f"$t = {t[k]:.0f}$", fontsize=10, loc="left")
fig.suptitle("$L=96$, $p=0.045$, $v_a^0=1.5$, $v_f^0=1$: a failing trial (flux and anyons of colour 1, 2, 3 in red, green, blue)",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
save(fig, "torus_failure_L96")
