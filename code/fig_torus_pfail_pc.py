# p_fail at the fitted threshold vs L: should tend to an L-independent constant if p_fail is a
# scale-invariant (Binder-cumulant-like) quantity.  Per L, quadratic fit in p over the crossing window
# (as fig_torus_crossing.py), evaluated at p_c; error from the fit covariance plus the p_c uncertainty.
# Filled: timeouts count as failures; open: timeouts dropped from the trial count.
# Usage: python3 code/fig_torus_pfail_pc.py [pc dpc]   (default: FSS fit L >= 64, 0.06543 +- 0.00011)
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save
from torus_load import load, CSUF

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
PC, DPC = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.06543, 0.00011)
PMIN, PMAX = 0.0575, 0.0725
S = load("data/torus_bw_all_sherlock")

def at_pc(L, mode):
    ps = np.array(sorted(p for LL, p in S if LL == L and PMIN <= p <= PMAX))
    if len(ps) < 5: return None
    st = [S[(L, p)] for p in ps]
    if mode == "fail": nf = np.array([s["n1"] + s["n2"] for s in st]); n = np.array([s["n"] for s in st])
    else: nf = np.array([s["n1"] for s in st]); n = np.array([s["n"] - s["n2"] for s in st])
    f = nf / n; e = np.sqrt(f * (1 - f) / n)
    c, cov = np.polyfit(ps - PC, f, 2, w=1 / e, cov="unscaled")
    # value at p_c is c[2]; its variance cov[2,2]; slope c[1] carries the p_c uncertainty
    return c[2], np.sqrt(cov[2, 2] + (c[1] * DPC) ** 2), np.sqrt(cov[2, 2])

Ls = sorted({L for L, _ in S})
fig, ax = plt.subplots(figsize=(5.6, 4.0))
print("  L   p_fail(p_c) [timeouts fail]          [timeouts dropped]")
for mode, mfc, lab, dx in (("fail", "#0f4a96", "timeouts count as failures", 1.0), ("drop", "white", "timeouts dropped", 1.04)):
    R = [(L, at_pc(L, mode)) for L in Ls]; R = [(L, r) for L, r in R if r]
    L = np.array([a for a, _ in R]); y = np.array([r[0] for _, r in R]); e = np.array([r[1] for _, r in R])
    ax.errorbar(L * dx, y, yerr=e, color="#0f4a96", mfc=mfc, marker="o", ms=6, mew=1.5, lw=1.4, capsize=0, label=lab)
    for LL, r in R: print(f"{LL:4d} {mode:5s} {r[0]:.4f} +- {r[1]:.4f}  (fit only {r[2]:.4f})")
ax.set_xscale("log", base=2); ax.set_xticks(L); ax.set_xticklabels([str(int(v)) for v in L]); ax.minorticks_off()
ax.set_xlabel("$L$"); ax.set_ylabel("$p_\\mathrm{fail}(p_c)$")
ax.set_ylim(0, 0.16)
ax.set_title(f"$p_\\mathrm{{fail}}$ at $p_c = {PC:.5f} \\pm {DPC:.5f}$ (FSS, $L \\geq 64$)", loc="left", fontsize=10)
ax.text(0.98, 0.04, "quadratic fit per $L$ over $p$ = 0.058–0.072;\nerror bars include the $p_c$ uncertainty",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "torus_pfail_pc_va1p5_vf1_bw" + CSUF)
