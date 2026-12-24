# Threshold crossing of the BW torus decoder at va=1.5, vf=1 from the pooled Sherlock data
# (data/torus_bw_pooled_sherlock: coarse scan + fine scan p = 0.058..0.072).
# (a) p_fail vs p near the crossing, with a quadratic fit in p per L over the window;
# (b) crossing p*(L, 2L-ish) of consecutive-L fitted curves vs 1/L_mean.
# Usage: python3 code/fig_torus_crossing.py [datadir [pmin pmax]]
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
RAMP = {8: "#84b9f3", 16: "#6aabf1", 24: "#519ced", 32: "#338ced", 48: "#257de0", 64: "#1b64be", 96: "#0f4a96", 128: "#0e3d7e", 192: "#0a2c5c", 256: "#061a3a"}
DDIR = sys.argv[1] if len(sys.argv) > 1 else "data/torus_bw_all_sherlock"
PMIN, PMAX = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.0575, 0.0725)

D = {k: (s["n1"] + s["n2"], s["n"]) for k, s in load(DDIR).items()}   # timeouts count as failures
Ls = sorted({L for L, p in D if PMIN <= p <= PMAX and sum(1 for LL, q in D if LL == L and PMIN <= q <= PMAX) >= 5})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
fits = {}
pp = np.linspace(PMIN, PMAX, 200)
print(" L  p: p_fail +- err (n)")
for L in Ls:
    ps = np.array(sorted(p for LL, p in D if LL == L and PMIN <= p <= PMAX))
    nf = np.array([D[(L, p)][0] for p in ps]); n = np.array([D[(L, p)][1] for p in ps])
    f = nf / n; e = np.sqrt(f * (1 - f) / n)
    print(L, " ".join(f"{p:.3f}:{a:.4f}+-{b:.4f}({m})" for p, a, b, m in zip(ps, f, e, n)))
    c, cov = np.polyfit(ps - 0.065, f, 2, w=1 / e, cov="unscaled")
    fits[L] = (c, cov)
    ax1.errorbar(ps, f, yerr=e, color=RAMP[L], ls="none", marker="o", ms=4, capsize=0)
    ax1.plot(pp, np.polyval(c, pp - 0.065), color=RAMP[L], lw=1.6, label=f"$L={L}$")
ax1.set_xlim(PMIN, PMAX)
ax1.set_xlabel("$p$ (per colour per edge)"); ax1.set_ylabel("$p_\\mathrm{fail}$")
ax1.set_title("(a) near the crossing; lines: quadratic fits", loc="left", fontsize=10)
ax1.legend(frameon=False, fontsize=9, loc="upper left")

# crossings of consecutive L, error by sampling the fit covariances
rng = np.random.default_rng(0)
def cross(c1, c2):
    r = np.roots(c1 - c2); r = r[np.isreal(r)].real + 0.065
    r = r[(r > PMIN - 0.005) & (r < PMAX + 0.005)]
    return r[np.argmin(abs(r - 0.065))] if len(r) else np.nan
X, Y, E = [], [], []
print("pair  p*  err")
for L1, L2 in zip(Ls[:-1], Ls[1:]):
    (c1, v1), (c2, v2) = fits[L1], fits[L2]
    s = [cross(rng.multivariate_normal(c1, v1), rng.multivariate_normal(c2, v2)) for _ in range(2000)]
    s = np.array(s); s = s[np.isfinite(s)]
    pc = cross(c1, c2); err = s.std()
    print(f"{L1}-{L2}  {pc:.5f}  {err:.5f}")
    X.append(2 / (L1 + L2)); Y.append(pc); E.append(err)
ax2.errorbar(X, Y, yerr=E, color="#0f4a96", marker="o", ms=5, lw=1.6, capsize=0)
for x, y, (L1, L2) in zip(X, Y, zip(Ls[:-1], Ls[1:])):
    ax2.annotate(f"{L1}/{L2}", (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK2)
ax2.set_xlim(0, max(X) * 1.25)
ax2.set_xlabel("$2/(L_1+L_2)$"); ax2.set_ylabel("crossing $p^*$")
ax2.set_title("(b) crossing of consecutive sizes", loc="left", fontsize=10)
for ax in (ax1, ax2):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "torus_crossing_va1p5_vf1_bw" + CSUF)
