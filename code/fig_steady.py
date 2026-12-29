# Steady state of the BW torus dynamics under continuous noise (decode_torus steady): every X_e^i applied
# at rate p per edge per colour per time step on top of the dynamics.  Time averages after burn-in of
#   rho_a = anyon charges (all colours) per vertex,  rho_f = fraction of edges carrying flux.
# Data: data/steady/va{va}_vf{vf}_L{L}_p{p}.txt (columns t rho_a rho_f n1 n2 n3 f1 f2 f3).
# (a) rho_a, rho_f vs p; (b) rho / p.  Decoder (va, vf) = (1.5, 1) at L = 32, 64, 128; dashed: cooling
# only (va = vf = 0, L = 64), the same edge and face cools with no slides.
# Usage: python3 code/fig_steady.py
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
CA, CF = "#1b64be", "#d9480f"          # anyons, flux
R = {}
for f in glob.glob("data/steady/*.txt"):
    va, vf, L, p = re.findall(r"va([\d.]+)_vf([\d.]+)_L(\d+)_p([\d.]+)\.txt", f)[0]
    d = np.loadtxt(f)
    blk = lambda x: x[:len(x) // 10 * 10].reshape(10, -1).mean(1).std() / 3   # error from 10 blocks
    R[(va, int(L), float(p))] = (d[:, 1].mean(), blk(d[:, 1]), d[:, 2].mean(), blk(d[:, 2]))

def series(va, L):
    ps = np.array(sorted(p for v, LL, p in R if v == va and LL == L))
    a = np.array([R[(va, L, p)] for p in ps])
    return ps, a[:, 0], a[:, 1], a[:, 2], a[:, 3]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for L, mk in [(32, "s"), (64, "^")]:
    ps, a, ea, fl, ef = series("1.5", L)
    for ax, sc in ((ax1, 1), (ax2, ps)):
        ax.plot(ps, a / sc, ls="none", marker=mk, ms=5, mfc="white", mec=CA, mew=1.2)
        ax.plot(ps, fl / sc, ls="none", marker=mk, ms=5, mfc="white", mec=CF, mew=1.2)
ps, a, ea, fl, ef = series("1.5", 128)
c0 = series("0", 64)
for ax, sc, sc0 in ((ax1, 1, 1), (ax2, ps, c0[0])):
    ax.errorbar(ps, a / sc, yerr=ea / sc, color=CA, lw=2, marker="o", ms=4, capsize=0, label="anyons $\\rho_a$ (per vertex)")
    ax.errorbar(ps, fl / sc, yerr=ef / sc, color=CF, lw=2, marker="o", ms=4, capsize=0, label="flux $\\rho_f$ (per edge)")
    ax.plot(c0[0], c0[1] / sc0, color=CA, lw=1.4, ls="--")
    ax.plot(c0[0], c0[3] / sc0, color=CF, lw=1.4, ls="--")
for ax in (ax1, ax2):
    ax.set_xscale("log"); ax.set_xlabel("noise rate $p$ (per edge per colour per time step)")
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ax1.set_yscale("log"); ax1.set_ylabel("steady-state density")
ax2.set_ylabel("density / $p$"); ax2.set_ylim(0, 19)
ax1.set_title("(a) densities, $v_a^0 = 1.5$, $v_f^0 = 1$", loc="left", fontsize=10)
ax2.set_title("(b) density per unit noise rate", loc="left", fontsize=10)
# key for the line styles and markers (identity of the two colours is in the legend)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=CA, lw=2, label="anyons $\\rho_a$ (per vertex)"),
     Line2D([], [], color=CF, lw=2, label="flux $\\rho_f$ (per edge)"),
     Line2D([], [], color=INK2, lw=2, marker="o", ms=4, label="decoder, $L = 128$"),
     Line2D([], [], color=INK2, ls="none", marker="^", mfc="white", ms=5, label="decoder, $L = 64$"),
     Line2D([], [], color=INK2, ls="none", marker="s", mfc="white", ms=5, label="decoder, $L = 32$"),
     Line2D([], [], color=INK2, lw=1.4, ls="--", label="cooling only ($v_a^0 = v_f^0 = 0$)")]
ax1.legend(handles=h, frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout()
save(fig, "steady_densities_va1p5_vf1_bw")
