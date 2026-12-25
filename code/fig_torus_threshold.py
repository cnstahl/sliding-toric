# Threshold of the BW torus decoder at va=1.5, vf=1 (data/torus_bw_all_sherlock; timeouts count as failures):
# (a) p_fail vs p for every L on a log axis (panel (a) of fig_torus_decoder.py);
# (b) p_fail vs p near the crossing with a quadratic fit per L and (c) crossings of consecutive sizes
#     (the two panels of fig_torus_crossing.py).
# Usage: python3 code/fig_torus_threshold.py [datadir [pmin pmax]]
import sys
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
P0 = 0.065   # expansion point of the quadratic fits

S = load(DDIR)
D = {k: (s["n1"] + s["n2"], s["n"]) for k, s in S.items()}   # timeouts count as failures
Lall = sorted({L for L, _ in D})
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.0), gridspec_kw={"width_ratios": [1.15, 1.25, 0.9]})

# (a) all p, all L; zero failures plotted as an open triangle at 1/n, joined by the line
for L in Lall:
    ps = np.array(sorted(p for LL, p in D if LL == L))
    nf = np.array([D[(L, p)][0] for p in ps]); n = np.array([D[(L, p)][1] for p in ps])
    f = nf / n; er = np.sqrt(np.maximum(f * (1 - f), 1 / n) / n); m = nf > 0
    y = np.where(m, f, 1 / n); c = RAMP[L]
    ax1.plot(ps, y, color=c, lw=2, label=f"$L={L}$")
    ax1.errorbar(ps[m], f[m], yerr=er[m], color=c, ls="none", marker="o", ms=4, capsize=0)
    ax1.plot(ps[~m], y[~m], ls="none", marker="v", ms=6, mfc="white", mec=c, mew=1.5)
ax1.set_yscale("log"); ax1.set_xlim(0.02, 0.1); ax1.set_ylim(5e-4, 1.3)
ax1.set_xlabel("$p$ (per colour per edge)"); ax1.set_ylabel("failure probability $p_\\mathrm{fail}$")
ax1.set_title("(a) $v_a^0=1.5,\\ v_f^0=1$", loc="left", fontsize=10)
ax1.legend(frameon=False, fontsize=9, loc="lower right")
ax1.text(0.02, 0.98, "open triangles: no failures,\nplotted at $1/n$", transform=ax1.transAxes,
         ha="left", va="top", fontsize=8, color=INK2)

# (b) near the crossing: sizes with >= 5 points in the window, quadratic fit in p per L
Ls = sorted({L for L, p in D if PMIN <= p <= PMAX and sum(1 for LL, q in D if LL == L and PMIN <= q <= PMAX) >= 5})
fits = {}; pp = np.linspace(PMIN, PMAX, 200)
for L in Ls:
    ps = np.array(sorted(p for LL, p in D if LL == L and PMIN <= p <= PMAX))
    nf = np.array([D[(L, p)][0] for p in ps]); n = np.array([D[(L, p)][1] for p in ps])
    f = nf / n; e = np.sqrt(f * (1 - f) / n)
    c, cov = np.polyfit(ps - P0, f, 2, w=1 / e, cov="unscaled"); fits[L] = (c, cov)
    ax2.errorbar(ps, f, yerr=e, color=RAMP[L], ls="none", marker="o", ms=4, capsize=0)
    ax2.plot(pp, np.polyval(c, pp - P0), color=RAMP[L], lw=1.6)
ax2.set_xlim(PMIN, PMAX)
ax2.set_xlabel("$p$ (per colour per edge)"); ax2.set_ylabel("$p_\\mathrm{fail}$")
ax2.set_title(f"(b) near the crossing ($L \\geq {Ls[0]}$); lines: quadratic fits", loc="left", fontsize=10)

# (c) crossings of consecutive L, error by sampling the fit covariances
rng = np.random.default_rng(0)
def cross(c1, c2):
    r = np.roots(c1 - c2); r = r[np.isreal(r)].real + P0
    r = r[(r > PMIN - 0.005) & (r < PMAX + 0.005)]
    return r[np.argmin(abs(r - P0))] if len(r) else np.nan
X, Y, E = [], [], []
print("pair  p*  err")
for L1, L2 in zip(Ls[:-1], Ls[1:]):
    (c1, v1), (c2, v2) = fits[L1], fits[L2]
    s = np.array([cross(rng.multivariate_normal(c1, v1), rng.multivariate_normal(c2, v2)) for _ in range(2000)])
    s = s[np.isfinite(s)]; pc = cross(c1, c2)
    print(f"{L1}-{L2}  {pc:.5f}  {s.std():.5f}")
    X.append(2 / (L1 + L2)); Y.append(pc); E.append(s.std())
ax3.errorbar(X, Y, yerr=E, color="#0f4a96", marker="o", ms=5, lw=1.6, capsize=0)
OFF = {(128, 192): (3, -26), (96, 128): (5, 6), (64, 96): (5, -13), (192, 256): (5, -13)}   # hand-placed to avoid overlaps
for x, y, (L1, L2) in zip(X, Y, zip(Ls[:-1], Ls[1:])):
    ax3.annotate(f"{L1}/{L2}", (x, y), xytext=OFF.get((L1, L2), (6, 4)), textcoords="offset points", fontsize=8, color=INK2)
ax3.set_xlim(0, max(X) * 1.25)
ax3.set_xlabel("$2/(L_1+L_2)$"); ax3.set_ylabel("crossing $p^*$")
ax3.set_title("(c) crossing of consecutive sizes", loc="left", fontsize=10)

for ax in (ax1, ax2, ax3):
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "torus_threshold_va1p5_vf1_bw" + CSUF)
