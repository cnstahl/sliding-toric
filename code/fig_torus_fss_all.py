# Finite-size scaling of the BW torus decoder threshold at va=1.5, vf=1 (data/torus_bw_all_sherlock;
# timeouts count as failures), all three panels in one figure:
# (a) the fit: p_fail = cubic in x = (p - p_c) L^(1/nu), one p_c and nu shared by all L >= LMIN,
#     over p = PMIN..PMAX (the main fit of fig_torus_fss.py);
# (b), (c) every (L, p) point against x at the fitted p_c, nu, log and linear (fig_torus_fss_wide.py);
#     no new fit, this tests how far out the collapse holds.  Points with no failures are left out.
# Usage: python3 code/fig_torus_fss_all.py
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torus_load import load, CSUF
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
RAMP = {8: "#84b9f3", 16: "#6aabf1", 24: "#519ced", 32: "#338ced", 48: "#257de0", 64: "#1b64be",
        96: "#0f4a96", 128: "#0e3d7e", 192: "#0a2c5c", 256: "#061a3a"}
LMIN, PMIN, PMAX, DEG = 64, 0.058, 0.072, 3

D = {k: (s["n1"] + s["n2"], s["n"]) for k, s in load("data/torus_bw_all_sherlock").items()}   # timeouts = failures
def arrays(keys):
    L = np.array([a for a, _ in keys], float); p = np.array([b for _, b in keys])
    nf = np.array([D[k][0] for k in keys]); n = np.array([D[k][1] for k in keys])
    f = nf / n; e = np.sqrt(np.maximum(f * (1 - f), 1 / n) / n)
    return L, p, nf, f, e

# the fit
win = sorted(k for k in D if k[0] >= 32 and PMIN - 1e-9 <= k[1] <= PMAX + 1e-9)
L, p, _, f, e = arrays([k for k in win if k[0] >= LMIN])
model = lambda X, pc, nu, *a: np.polyval(a[::-1], (X[1] - pc) * X[0] ** (1 / nu))
c, cov = curve_fit(model, (L, p), f, p0=[0.0655, 1.5, 0.11, 0.1] + [0] * (DEG - 1), sigma=e, absolute_sigma=True, maxfev=20000)
s = np.sqrt(np.diag(cov)); chi2 = np.sum(((model((L, p), *c) - f) / e) ** 2); dof = len(f) - len(c)
PC, NU = c[0], c[1]
print(f"p_c = {PC:.5f} +- {s[0]:.5f}, nu = {NU:.3f} +- {s[1]:.3f}, chi2/dof = {chi2:.1f}/{dof} = {chi2 / dof:.2f}")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.2))
# (a) fit window, L >= 32; L < LMIN open (not fitted)
L, p, _, f, e = arrays(win); x = (p - PC) * L ** (1 / NU)
for LL in sorted(set(L)):
    m = L == LL; fitted = LL >= LMIN
    ax1.errorbar(x[m], f[m], yerr=e[m], color=RAMP[int(LL)], ls="none", marker="o", ms=4, capsize=0,
                 mfc=RAMP[int(LL)] if fitted else "white", label=f"$L={int(LL)}$" + ("" if fitted else " (not fitted)"))
xx = np.linspace(x[L >= LMIN].min(), x[L >= LMIN].max(), 200)
ax1.plot(xx, np.polyval(c[2:][::-1], xx), color=INK2, lw=1.2, zorder=0, label="scaling fit (cubic in $x$)")
ax1.legend(frameon=False, fontsize=8, loc="upper left")
ax1.set_title(f"(a) joint fit, $L \\geq {LMIN}$, $p = {PMIN:g}$–${PMAX:g}$\n$p_c = {PC:.4f} \\pm {s[0]:.4f}$, $\\nu = {NU:.2f} \\pm {s[1]:.2f}$",
              loc="left", fontsize=10)
# (b), (c) every point at the fitted p_c, nu; L < LMIN open
for LL in sorted({k[0] for k in D}):
    L, p, nf, f, e = arrays(sorted(k for k in D if k[0] == LL)); m = nf > 0
    x = (p - PC) * LL ** (1 / NU)
    for ax in (ax2, ax3):
        ax.errorbar(x[m], f[m], yerr=e[m], color=RAMP[LL], marker="o", ms=4, capsize=0, ls="none",
                    mfc=RAMP[LL] if LL >= LMIN else "white", label=f"$L={LL}$")
ax2.set_yscale("log"); ax2.set_ylim(3e-5, 1.2)
ax3.set_xlim(-0.45, 0.75); ax3.set_ylim(0, 1)
ax2.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
ax2.set_title(f"(b) all data at the fitted $p_c, \\nu$ (open: $L < {LMIN}$)", loc="left", fontsize=10)
ax3.set_title("(c) as (b), linear scale", loc="left", fontsize=10)
for ax in (ax1, ax2, ax3):
    ax.set_xlabel("$x = (p - p_c)\\,L^{1/\\nu}$"); ax.set_ylabel("$p_\\mathrm{fail}$")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for ax in (ax2, ax3): ax.axvline(0, color=INK2, lw=0.8, ls=":")
fig.tight_layout()
save(fig, "torus_fss_all_va1p5_vf1_bw" + CSUF)
