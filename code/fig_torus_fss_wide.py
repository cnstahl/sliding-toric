# The scaling function over the whole scanned range: every (L, p) point of the pooled BW Sherlock data
# (timeouts count as failures) plotted against x = (p - p_c) L^(1/nu) with p_c, nu fixed at the
# narrow-window fit of fig_torus_fss.py (L >= 64, p = 0.058-0.072, cubic).  No new fit: this tests how
# far out the collapse holds.  Points with no failures are left out.
# Usage: python3 code/fig_torus_fss_wide.py [pc nu]
import glob, re, sys
from torus_load import load, CSUF
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
PC, NU = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.06557, 1.613)
RAMP = {8: "#84b9f3", 16: "#6aabf1", 24: "#519ced", 32: "#338ced", 48: "#257de0", 64: "#1b64be",
        96: "#0f4a96", 128: "#0e3d7e", 192: "#0a2c5c", 256: "#061a3a"}
D = {k: (s["n1"] + s["n2"], s["n"]) for k, s in load("data/torus_bw_all_sherlock").items()}   # timeouts count as failures
Ls = sorted({L for L, _ in D})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for L in Ls:
    ps = np.array(sorted(p for LL, p in D if LL == L))
    nf = np.array([D[(L, p)][0] for p in ps]); n = np.array([D[(L, p)][1] for p in ps])
    m = nf > 0; f = nf / n; e = np.sqrt(np.maximum(f * (1 - f), 1 / n) / n)
    x = (ps - PC) * L ** (1 / NU)
    small = L < 64
    for ax in (ax1, ax2):
        ax.errorbar(x[m], f[m], yerr=e[m], color=RAMP[L], marker="o", ms=4, capsize=0, ls="none",
                    mfc="white" if small else RAMP[L], label=f"$L={L}$")
ax1.set_yscale("log"); ax1.set_ylim(3e-5, 1.2)
ax2.set_xlim(-0.45, 0.75); ax2.set_ylim(0, 1)
for ax in (ax1, ax2):
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("$x = (p - p_c)\\,L^{1/\\nu}$"); ax.set_ylabel("$p_\\mathrm{fail}$")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ax1.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
ax1.set_title("(a) all data, log scale", loc="left", fontsize=10)
ax2.set_title("(b) linear scale", loc="left", fontsize=10)
fig.suptitle(f"Collapse at fixed $p_c = {PC:.4f}$, $\\nu = {NU:.2f}$ (narrow-window fit, $L \\geq 64$); open: $L < 64$",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout()
save(fig, "torus_fss_wide_va1p5_vf1_bw" + CSUF)
