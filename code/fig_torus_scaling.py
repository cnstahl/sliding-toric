# Subthreshold scaling of the BW torus decoder in the form of Selub, Bhardwaj & Lake, arXiv:2609.11457, Sec. 5.4:
#   failure:  p_fail = C_p (p/p_c)^(gamma_p L^alpha), one alpha shared by all p, C_p and gamma_p per p
#             i.e. ln p_fail = ln C_p + gamma_p ln(p/p_c) L^alpha  (weighted by the Poisson error on ln p_fail)
#   time:     <T_dec> = A_p + B_p (ln L)^eta, one eta shared by all p (A_p, B_p per p);
#             also fitted with eta free per p, and against a power law T = a_p L^z_p for comparison.
# Timeouts count as failures (and enter <T> at tmax).  Data: data/torus_bw_all_sherlock via torus_load.
# Usage: python3 code/fig_torus_scaling.py [pc]
import sys
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save
from torus_load import load, CSUF

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
PRAMP = ["#e9b3d8", "#dc93c6", "#cd72b3", "#bb549f", "#a33a8a", "#882476", "#6c1260", "#510848", "#3a0434", "#260222"]
PC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.06543
S = load("data/torus_bw_all_sherlock")
NFMIN = 5   # points with fewer failures are left out of the failure fit

# ---------- failure rate ----------
F = {}
for (L, p), s in S.items():
    nf = s["n1"] + s["n2"]
    if p < PC - 0.004 and nf >= NFMIN: F.setdefault(p, []).append((L, nf / s["n"], 1 / np.sqrt(nf)))
F = {p: sorted(v) for p, v in F.items() if len(v) >= 3}
PF = sorted(F)

def fail_fit(ps, Lmin=0):
    pts = [(k, L, np.log(f), e) for k, p in enumerate(ps) for L, f, e in F[p] if L >= Lmin]
    k = np.array([a[0] for a in pts]); L = np.array([a[1] for a in pts], float)
    y = np.array([a[2] for a in pts]); e = np.array([a[3] for a in pts])
    lr = np.log(np.array(ps) / PC)
    def res(th):
        al, lc, g = th[0], th[1:1 + len(ps)], th[1 + len(ps):]
        return (lc[k] + g[k] * lr[k] * L ** al - y) / e
    th0 = np.r_[0.8, np.zeros(len(ps)), np.ones(len(ps))]
    r = least_squares(res, th0)
    J = r.jac; cov = np.linalg.pinv(J.T @ J); chi2 = np.sum(r.fun ** 2); dof = len(y) - len(th0)
    return r.x, np.sqrt(np.diag(cov)), chi2, dof

print(f"p_c = {PC}; failure fit p_fail = C_p (p/p_c)^(gamma_p L^alpha), points with >= {NFMIN} failures")
for Lmin in (0, 16, 24, 32):
    ps = [p for p in PF if sum(L >= Lmin for L, _, _ in F[p]) >= 3]
    th, se, chi2, dof = fail_fit(ps, Lmin)
    print(f"  L >= {Lmin:2d}: {len(ps)} p values, alpha = {th[0]:.3f} +- {se[0]:.3f}, chi2/dof = {chi2:.0f}/{dof} = {chi2/dof:.2f}")
    if Lmin == 0:
        THF, SEF, PSF = th, se, ps
        for i, p in enumerate(ps):
            print(f"     p={p:<6g} gamma = {th[1+len(ps)+i]:.3f} +- {se[1+len(ps)+i]:.3f}  C = {np.exp(th[1+i]):.3g}  L = {[L for L,_,_ in F[p]]}")

# ---------- decoding time ----------
T = {}
for (L, p), s in S.items():
    if p < PC - 0.004:
        tm = s["tsum"] / s["n"]
        te = s["tfull"].std() / np.sqrt(s["n"]) if len(s["tfull"]) > 1 else np.nan
        T.setdefault(p, []).append((L, tm, te))
T = {p: sorted(v) for p, v in T.items() if len(v) >= 5}
for p, v in T.items():   # quiet-only points: error from the relative s.e. of the nearest point at this p
    for i, (L, tm, te) in enumerate(v):
        if not np.isfinite(te):
            j = min((j for j in range(len(v)) if np.isfinite(v[j][2])), key=lambda j: abs(v[j][0] - L))
            v[i] = (L, tm, tm * v[j][2] / v[j][1] * np.sqrt(S[(v[j][0], p)]["n"] / S[(L, p)]["n"]))
PT = sorted(T)

def time_fit(ps, shared=True):
    pts = [(k, L, tm, te) for k, p in enumerate(ps) for L, tm, te in T[p]]
    k = np.array([a[0] for a in pts]); L = np.array([a[1] for a in pts], float)
    y = np.array([a[2] for a in pts]); e = np.array([a[3] for a in pts])
    n = len(ps)
    def res(th):
        eta = th[0] if shared else th[2 * n:][k]
        return (th[:n][k] + th[n:2 * n][k] * np.log(L) ** eta - y) / e
    th0 = np.r_[np.zeros(n), np.ones(n), [2.0] * (1 if shared else n)]
    th0 = np.r_[th0[-1:], th0[:-1]] if False else th0
    def res2(th): return res(np.r_[th[1:], th[:1]] if shared else th)
    if shared:
        r = least_squares(lambda t: res(np.r_[t[1:1 + n], t[1 + n:], t[0]] if False else _sh(t)), np.r_[2.0, np.zeros(n), np.ones(n)])
    return r

def fit_T_shared(ps):
    pts = [(k, L, tm, te) for k, p in enumerate(ps) for L, tm, te in T[p]]
    k = np.array([a[0] for a in pts]); L = np.array([a[1] for a in pts], float)
    y = np.array([a[2] for a in pts]); e = np.array([a[3] for a in pts]); n = len(ps)
    res = lambda th: (th[1:1 + n][k] + th[1 + n:][k] * np.log(L) ** th[0] - y) / e
    r = least_squares(res, np.r_[2.0, np.zeros(n), np.ones(n)])
    cov = np.linalg.pinv(r.jac.T @ r.jac)
    return r.x, np.sqrt(np.diag(cov)), np.sum(r.fun ** 2), len(y) - len(r.x)

def fit_T_one(p, form):
    L = np.array([a[0] for a in T[p]], float); y = np.array([a[1] for a in T[p]]); e = np.array([a[2] for a in T[p]])
    if form == "log": res, th0 = (lambda th: (th[0] + th[1] * np.log(L) ** th[2] - y) / e), [0, 1, 2.0]
    else: res, th0 = (lambda th: (th[0] * L ** th[1] - y) / e), [1, 0.7]
    r = least_squares(res, th0)
    cov = np.linalg.pinv(r.jac.T @ r.jac)
    return r.x, np.sqrt(np.diag(cov)), np.sum(r.fun ** 2), len(y) - len(r.x)

print("\ntime fit <T> = A_p + B_p (ln L)^eta")
THT, SET, chi2, dof = fit_T_shared(PT)
print(f"  shared eta over p = {PT}: eta = {THT[0]:.2f} +- {SET[0]:.2f}, chi2/dof = {chi2:.0f}/{dof} = {chi2/dof:.1f}")
print("  per p:   eta (free)            chi2/dof   |  power law z           chi2/dof   L range")
ETA, ZP = {}, {}
for p in PT:
    a, s, c, d = fit_T_one(p, "log"); b, sb, cb, db = fit_T_one(p, "pow")
    ETA[p] = (a, s); ZP[p] = (b, sb)
    print(f"  p={p:<6g} {a[2]:6.2f} +- {s[2]:5.2f}   {c/max(d,1):8.2f}   |  {b[1]:.3f} +- {sb[1]:.3f}   {cb/max(db,1):8.2f}   {T[p][0][0]}-{T[p][-1][0]}")

# ---------- figure ----------
from matplotlib.colors import LinearSegmentedColormap
CM = LinearSegmentedColormap.from_list("pr", [PRAMP[0], PRAMP[3], PRAMP[6], PRAMP[9]])
PALL = sorted(set(PSF) | set(PT))
COL = {p: CM(i / (len(PALL) - 1)) for i, p in enumerate(PALL)}
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.0))
LL = np.linspace(4, 270, 300)
for i, p in enumerate(PSF):
    c = COL[p]
    L = np.array([a[0] for a in F[p]]); f = np.array([a[1] for a in F[p]]); e = np.array([a[2] for a in F[p]])
    ax1.errorbar(L, f, yerr=f * e, color=c, marker="o", ms=4, ls="none", capsize=0)
    lc, g = THF[1 + i], THF[1 + len(PSF) + i]
    m = LL <= L.max() * 1.15
    ax1.plot(LL[m], np.exp(lc + g * np.log(p / PC) * LL[m] ** THF[0]), "--", color=c, lw=1.2)
    ax1.text(L[-1] * 1.04, f[-1], f"{p:g}", color=INK2, fontsize=7, va="center")
ax1.set_yscale("log"); ax1.set_xlabel("$L$"); ax1.set_ylabel("$p_\\mathrm{fail}$")
ax1.set_title(f"(a) $p_\\mathrm{{fail}} = C(p/p_c)^{{\\gamma L^\\alpha}}$: $\\alpha = {THF[0]:.2f} \\pm {SEF[0]:.2f}$", loc="left", fontsize=10)
G = np.array([THF[1 + len(PSF) + i] for i in range(len(PSF))]); GE = np.array([SEF[1 + len(PSF) + i] for i in range(len(PSF))])
ax2.errorbar(PSF, G, yerr=GE, color="#882476", marker="o", ms=5, lw=1.6, capsize=0)
ax2.set_xlim(0, PC); ax2.axvline(PC, color=INK2, lw=0.8, ls=":"); ax2.set_xlabel("$p$"); ax2.set_ylabel("$\\gamma_p$")
ax2.set_title("(b) fitted $\\gamma$ per $p$ (shared $\\alpha$)", loc="left", fontsize=10)
for i, p in enumerate(PT):
    c = COL[p]
    L = np.array([a[0] for a in T[p]]); y = np.array([a[1] for a in T[p]]); e = np.array([a[2] for a in T[p]])
    ax3.errorbar(L, y, yerr=e, color=c, marker="o", ms=4, ls="none", capsize=0)
    a = ETA[p][0]
    m = (LL >= L.min() * 0.9) & (LL <= L.max() * 1.1)
    ax3.plot(LL[m], a[0] + a[1] * np.log(LL[m]) ** a[2], "--", color=c, lw=1.2)
    ax3.text(L[-1] * 1.08, y[-1], f"{p:g}: $\\eta$={a[2]:.1f}", color=INK2, fontsize=7, va="center")
ax3.set_xscale("log", base=2); ax3.set_yscale("log")
ax3.set_xlabel("$L$"); ax3.set_ylabel("mean decoding time $\\langle T_\\mathrm{dec}\\rangle$")
ax3.set_xlim(6, 560)
ax3.set_title("(c) $\\langle T\\rangle = A_p + B_p\\,\\ln^{\\eta_p} L$, fitted per $p$", loc="left", fontsize=10)
for ax in (ax1, ax2, ax3):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "torus_scaling_va1p5_vf1_bw" + CSUF)
