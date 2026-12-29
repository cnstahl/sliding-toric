# Steady-state densities under continuous noise (decode_torus steady, BW rule) at L = 64 for several
# overall speeds v with the ratio fixed: v_a^0 = v, v_f^0 = v / 1.5.  v = 0 is cooling only.
# (a) rho_a / p (anyon charges per vertex), (b) rho_f / p (fraction of edges carrying flux), vs p.
# Data: data/steady/va{v}_vf{v/1.5}_L64_p{p}.txt.  Usage: python3 code/fig_steady_v.py
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
VS = [("0.375", "0.25"), ("0.75", "0.5"), ("1.5", "1"), ("3", "2"), ("6", "4")]
RAMP = ["#84b9f3", "#519ced", "#1b64be", "#0e3d7e", "#061a3a"]
L = 64

def series(va, vf):
    R = []
    for f in glob.glob(f"data/steady/va{va}_vf{vf}_L{L}_p*.txt"):
        p = float(re.findall(r"_p([\d.]+)\.txt", f)[0]); d = np.loadtxt(f)
        R.append((p, d[:, 1].mean(), d[:, 2].mean()))
    return np.array(sorted(R)).T

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
ps, a, fl = series("0", "0")
for ax, y in ((ax1, a), (ax2, fl)): ax.plot(ps, y / ps, color=INK2, lw=1.4, ls="--", label="$v = 0$ (cooling only)")
print("   v       p     rho_a/p  rho_f/p")
for (va, vf), c in zip(VS, RAMP):
    ps, a, fl = series(va, vf)
    for p, x, y in zip(ps, a, fl): print(f"{va:>5s} {p:8.4f} {x / p:7.2f} {y / p:7.2f}")
    for ax, y in ((ax1, a), (ax2, fl)):
        ax.plot(ps, y / ps, color=c, lw=2, marker="o", ms=3.5, label=f"$v = {va}$")
for ax in (ax1, ax2):
    ax.set_xscale("log"); ax.set_xlabel("noise rate $p$ (per edge per colour per time step)")
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ax1.set_ylabel("density / $p$"); ax1.set_yscale("log")
ax1.set_title(f"(a) anyons $\\rho_a / p$ (per vertex), $L = {L}$", loc="left", fontsize=10)
ax2.set_title("(b) flux $\\rho_f / p$ (per edge)", loc="left", fontsize=10)
ax2.legend(frameon=False, fontsize=9, loc="upper right", title="$v_a^0 = v,\\ v_f^0 = v/1.5$", title_fontsize=9)
fig.tight_layout()
save(fig, "steady_densities_vscan_bw")
