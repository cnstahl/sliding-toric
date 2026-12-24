# Low-p behaviour of the BW torus decoder (va=1.5, vf=1): p_fail vs p on log-log axes for each L and
# the effective failure weight w(L) = d ln p_fail / d ln p from a power-law fit over p <= PMAX.
# Data: data/torus_bw_all_sherlock (the low-p -q runs pooled with the full-output runs), p <= 0.045.
# Usage: python3 code/fig_torus_lowp.py [pmax]   (default 0.03)
import glob, re, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
PMAX = float(sys.argv[1]) if len(sys.argv) > 1 else 0.03
RAMP = {8: "#84b9f3", 16: "#519ced", 24: "#257de0", 32: "#1b64be", 48: "#0e3d7e"}
from torus_load import load
# (L, p) -> [nfail, ntrials], any nontrivial outcome or timeout counts as a failure
N = {k: [v["n1"] + v["n2"], v["n"]] for k, v in load("data/torus_bw_all_sherlock").items() if k[0] in RAMP and k[1] <= 0.045}
Ls = sorted({L for L, _ in N if L in RAMP})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.4, 1]})
print(" L      p        n      nfail   p_fail")
W = []
for L in Ls:
    ps = np.array(sorted(p for LL, p in N if LL == L))
    nf = np.array([N[(L, p)][0] for p in ps]); n = np.array([N[(L, p)][1] for p in ps])
    for p, a, b in zip(ps, nf, n): print(f"{L:3d} {p:7.4f} {b:9d} {a:7d}   {a/b:.3g}")
    m = nf > 0; f = nf / n
    ax1.errorbar(ps[m], f[m], yerr=np.sqrt(nf[m]) / n[m], color=RAMP[L], marker="o", ms=4, lw=1.6, capsize=0, label=f"$L={L}$")
    ax1.plot(ps[~m], 1 / n[~m], ls="none", marker="v", ms=6, mfc="white", mec=RAMP[L], mew=1.5)
    k = m & (ps <= PMAX + 1e-9) & (nf >= 3)
    if k.sum() >= 2:
        # weighted fit of ln p_fail = ln A + w ln p, weights from Poisson counts
        X = np.log(ps[k]); Y = np.log(f[k]); s = 1 / np.sqrt(nf[k])
        A = np.vstack([np.ones_like(X), X]).T / s[:, None]
        c, *_ = np.linalg.lstsq(A, Y / s, rcond=None)
        cov = np.linalg.inv(A.T @ A)
        W.append((L, c[1], np.sqrt(cov[1, 1]), k.sum()))
        pp = np.linspace(ps[k].min(), ps[k].max(), 20)
        ax1.plot(pp, np.exp(c[0]) * pp ** c[1], color=RAMP[L], lw=0.8, ls=":")
print(f"w(L) from p <= {PMAX}:")
for L, w, e, k in W: print(f"  L={L:3d}  w = {w:.2f} +- {e:.2f}  ({k} points)")
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("$p$ (per colour per edge)"); ax1.set_ylabel("$p_\\mathrm{fail}$")
ax1.set_title(f"(a) $p_\\mathrm{{fail}}$ vs $p$; dotted: power-law fits, $p \\leq {PMAX:g}$", loc="left", fontsize=10)
ax1.legend(frameon=False, fontsize=9, loc="upper left")
if W:
    WL = np.array(W)
    ax2.errorbar(WL[:, 0], WL[:, 1], yerr=WL[:, 2], color="#0f4a96", marker="o", ms=5, lw=1.6, capsize=0)
ax2.set_xlim(0, max(Ls) * 1.1); ax2.set_ylim(0, None)
ax2.set_xlabel("$L$"); ax2.set_ylabel("effective failure weight $w$")
ax2.set_title("(b) $p_\\mathrm{fail} \\propto p^{w}$", loc="left", fontsize=10)
for ax in (ax1, ax2):
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
save(fig, "torus_lowp_va1p5_vf1_bw")
