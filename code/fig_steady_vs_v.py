# Same data as fig_steady_v.py, replotted against the overall speed v (v_a^0 = v, v_f^0 = v / 1.5) at L = 64,
# one line per noise rate p.  v = 0 (cooling only) sits at the left on its own tick, outside the log axis.
# (a) rho_a / p, (b) rho_f / p.  Usage: python3 code/fig_steady_vs_v.py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
VS = [("0", "0"), ("0.375", "0.25"), ("0.75", "0.5"), ("1.5", "1"), ("3", "2"), ("6", "4")]
PS = ["0.0001", "0.001", "0.002", "0.005", "0.02", "0.05", "0.2"]
L, X0 = 64, 0.19          # x position standing in for v = 0

def rho(va, vf, p):
    d = np.loadtxt(f"data/steady/va{va}_vf{vf}_L{L}_p{p}.txt"); return d[:, 1].mean(), d[:, 2].mean()

xs = [X0 if va == "0" else float(va) for va, _ in VS]
cols = cm.Blues(np.linspace(0.35, 1.0, len(PS)))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for p, c in zip(PS, cols):
    R = np.array([rho(va, vf, p) for va, vf in VS]) / float(p)
    for ax, y in ((ax1, R[:, 0]), (ax2, R[:, 1])):
        ax.plot(xs[1:], y[1:], color=c, lw=2, marker="o", ms=4)
        ax.plot(xs[:2], y[:2], color=c, lw=1, ls=":")
        ax.plot(xs[0], y[0], color=c, marker="s", ms=5, ls="none")
    ax2.annotate(f"$p = {p}$", (xs[-1], R[-1, 1]), xytext=(6, {"0.0001": 5, "0.02": -5}.get(p, 0)), textcoords="offset points",
                 va="center", fontsize=8.5, color=INK)
for ax in (ax1, ax2):
    ax.set_xscale("log"); ax.set_xlim(0.16, 9)
    ax.set_xticks([X0] + [float(v) for v, _ in VS[1:]]); ax.set_xticklabels(["0"] + [v for v, _ in VS[1:]])
    ax.minorticks_off(); ax.axvline(0.27, color=GRID, lw=6, zorder=0)
    ax.set_xlabel("speed $v$  ($v_a^0 = v,\\ v_f^0 = v/1.5$)")
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ax1.set_ylabel("density / $p$"); ax1.set_yscale("log")
ax1.set_title(f"(a) anyons $\\rho_a / p$ (per vertex), $L = {L}$", loc="left", fontsize=10)
ax2.set_title("(b) flux $\\rho_f / p$ (per edge)", loc="left", fontsize=10)
fig.tight_layout()
save(fig, "steady_densities_vs_v_bw")
