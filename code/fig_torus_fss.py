# Finite-size-scaling fit of the BW torus decoder threshold at va=1.5, vf=1 (pooled Sherlock data).
# Model: p_fail = sum_k a_k x^k, x = (p - p_c) L^(1/nu), k <= DEG; weighted least squares.
# Prints fits for several L sets / windows / degrees, plots the collapse for the main one.
# Usage: python3 code/fig_torus_fss.py [datadir]
import glob, os, re, sys
from torus_load import load, CSUF
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
RAMP = {32: "#338ced", 48: "#257de0", 64: "#1b64be", 96: "#0f4a96", 128: "#0e3d7e", 192: "#0a2c5c", 256: "#061a3a"}
DDIR = sys.argv[1] if len(sys.argv) > 1 else "data/torus_bw_all_sherlock"
# TIMEOUT=fail (default; timeouts count as failures), ok (as successes) or drop (excluded)
tm = os.environ.get("TIMEOUT", "fail")
D = {k: (s["n1"] + (tm == "fail") * s["n2"], s["n"] - (tm == "drop") * s["n2"]) for k, s in load(DDIR).items()}

def data(Ls, pmin, pmax):
    k = [(L, p) for (L, p) in D if L in Ls and pmin - 1e-9 <= p <= pmax + 1e-9]
    L = np.array([a for a, _ in k], float); p = np.array([b for _, b in k])
    nf = np.array([D[x][0] for x in k]); n = np.array([D[x][1] for x in k])
    f = nf / n; e = np.sqrt(np.maximum(f * (1 - f), 1 / n) / n)
    return L, p, f, e

def fit(Ls, pmin, pmax, deg):
    L, p, f, e = data(Ls, pmin, pmax)
    model = lambda X, pc, nu, *a: np.polyval(a[::-1], (X[1] - pc) * X[0] ** (1 / nu))
    p0 = [0.0655, 1.5, 0.11, 0.1] + [0] * (deg - 1)
    c, cov = curve_fit(model, (L, p), f, p0=p0, sigma=e, absolute_sigma=True, maxfev=20000)
    chi2 = np.sum(((model((L, p), *c) - f) / e) ** 2); dof = len(f) - len(c)
    return c, np.sqrt(np.diag(cov)), chi2, dof, model

print("Ls            window          deg   p_c                 nu            chi2/dof")
A = (32, 48, 64, 96, 128, 192, 256)
runs = [(A, 0.058, 0.072, d) for d in (2, 3, 4)] + \
       [(A[k:], 0.058, 0.072, 3) for k in (1, 2, 3)] + \
       [(A[k:], 0.060, 0.068, 3) for k in (0, 1, 2, 3)] + [(A[3:], 0.060, 0.068, 2),
        ((32, 48, 64, 96, 128, 192), 0.058, 0.072, 3), ((64, 96, 128, 192), 0.058, 0.072, 3), ((96, 128, 192), 0.058, 0.072, 3),
        ((64, 96, 128, 192, 256), 0.060, 0.068, 3), ((128, 192, 256), 0.060, 0.068, 2), ((128, 192, 256), 0.060, 0.068, 3)]
res = {}
for Ls, a, b, d in runs:
    c, s, chi2, dof, model = fit(Ls, a, b, d)
    res[(Ls, a, b, d)] = (c, s, chi2, dof, model)
    print(f"{str(Ls):24s} {a:.3f}-{b:.3f}  {d}   {c[0]:.5f} +- {s[0]:.5f}   {c[1]:.3f} +- {s[1]:.3f}   {chi2:.1f}/{dof} = {chi2/dof:.2f}")

MAIN = (A[2:], 0.058, 0.072, 3)
c, s, chi2, dof, model = res[MAIN]
fig, ax = plt.subplots(figsize=(5.6, 4.0))
L, p, f, e = data(A, 0.058, 0.072)
x = (p - c[0]) * L ** (1 / c[1])
for LL in sorted(set(L)):
    m = L == LL
    ax.errorbar(x[m], f[m], yerr=e[m], color=RAMP[int(LL)], ls="none", marker="o", ms=4, capsize=0,
                label=f"$L={int(LL)}$" + (" (not fitted)" if LL not in MAIN[0] else ""),
                mfc="white" if LL not in MAIN[0] else RAMP[int(LL)])
xx = np.linspace(x[L >= min(MAIN[0])].min(), x[L >= min(MAIN[0])].max(), 200)
ax.plot(xx, np.polyval(c[2:][::-1], xx), color=INK2, lw=1.2, zorder=0, label=f"scaling fit (cubic in $x$, $L \\geq {min(MAIN[0])}$)")
ax.set_xlabel("$(p - p_c)\\,L^{1/\\nu}$"); ax.set_ylabel("$p_\\mathrm{fail}$")
ax.set_title(f"$p_c = {c[0]:.4f} \\pm {s[0]:.4f}$, $\\nu = {c[1]:.2f} \\pm {s[1]:.2f}$  ($L \\geq {min(MAIN[0])}$)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
if os.environ.get("TIMEOUT", "fail") == "fail": save(fig, "torus_fss_va1p5_vf1_bw" + CSUF)
