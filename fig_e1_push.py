# e1 pair removal, two-low flux rule, on a grid regular in x = v_a, y = 1.5 v_f - v_a (Sherlock e1push_2low_shear.sbatch).
# data/e1push_2low_shear/va{va}_y{y}_s{sep}.txt: outcome time width height peak span_e1 span_perp;
# init 2 (e1 pair, transverse string), tmax = 50 sep, wmax 1024, ell = 1.5 sep bond lengths.
# Predicted window: -1 < y < 1 (lower: free anyon speed (sqrt3/2)(v_a-1) = string speed ~1.30 v_f;
# upper: chase speed (sqrt3/2)(v_a+1)).  Usage: python3 fig_e1_push.py [v_a for panel a]
import glob, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save
from matplotlib.colors import LogNorm, TwoSlopeNorm

INK, INK2, GRID, ORANGE = "#191919", "#666666", "#e6e6e6", "#d9622b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
DSEP = 1.5
WANT = {16: 100, 32: 100, 64: 100, 128: 50, 256: 20}
R = {}
for f in glob.glob("data/e1push_2low_shear/va*_y*_s*.txt"):
    va, y, s = re.findall(r"va([-\d.]+)_y([-\d.]+)_s(\d+)\.txt", f)[0]
    a = np.loadtxt(f, ndmin=2); s = int(s)
    if len(a) < WANT[s]: continue
    ok = a[:, 0] == 0
    R[(float(va), float(y), s)] = dict(p=ok.mean(), T=np.median(np.where(ok, a[:, 1], np.inf)),
                                       d=DSEP * s, h=np.median(a[:, 5]) / (DSEP * s))
SFIT = (64, 128, 256)                 # alpha fit: ell = 96, 192, 384
vas = np.arange(17) / 4; ys = np.arange(-8, 9) / 4

def alpha(va, y):
    pts = [(np.log(R[(va, y, s)]["d"]), np.log(R[(va, y, s)]["T"])) for s in SFIT
           if (va, y, s) in R and np.isfinite(R[(va, y, s)]["T"])]
    return np.polyfit(*zip(*pts), 1)[0] if len(pts) == 3 else np.nan

def heat(ax, fn, norm, cmap, title, cbl, fmt="%.2f"):
    M = np.full((len(ys), len(vas)), np.nan); has = np.zeros_like(M, bool)
    for i, y in enumerate(ys):
        for j, va in enumerate(vas):
            if va + y <= 0: continue
            v = fn(va, y)
            if v is None: continue
            has[i, j] = True; M[i, j] = v[0]
            dark = np.isfinite(v[0]) and cmap != "RdBu_r" and norm(v[0]) > 0.6
            ax.text(va, y, v[1], ha="center", va="center", fontsize=5.5, color="white" if dark else INK)
    G = np.where(has & ~np.isfinite(M), 1.0, np.nan)
    ext = (vas[0] - .125, vas[-1] + .125, ys[0] - .125, ys[-1] + .125)
    ax.imshow(G, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=8, aspect="auto")   # fail: light grey
    im = ax.imshow(M, origin="lower", extent=ext, cmap=cmap, norm=norm, aspect="auto")
    for y0, ls in [(-1, "--"), (1, ":")]: ax.axhline(y0, ls=ls, color=ORANGE, lw=2)
    ax.plot([0, 2.125], [0, -2.125], color=INK2, lw=0.8)        # v_f = 0
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
    ax.set_xlabel("anyon slide rate  $v_a^0$"); ax.set_ylabel("1.5 $v_f^0$ − $v_a^0$")
    ax.set_title(title, fontsize=10, loc="left")
    plt.colorbar(im, ax=ax, label=cbl, fraction=0.05)

def cell_T(va, y):
    r = R.get((va, y, 256))
    if r is None: return None
    v = r["T"] / r["d"]
    lab = ("%.2f" % v if np.isfinite(v) else "fail") + ("" if r["p"] in (0, 1) else "\n%d%%" % round(100 * r["p"]))
    return v, lab
def cell_a(va, y):
    if (va, y, 256) not in R: return None
    v = alpha(va, y); return v, ("%.2f" % v if np.isfinite(v) else "fail")
def cell_h(va, y):
    r = R.get((va, y, 256))
    if r is None: return None
    return (r["h"], "%.2f" % r["h"]) if np.isfinite(r["T"]) else (np.nan, "fail")   # failed runs just hit the wmax cap

fig, axs = plt.subplots(2, 2, figsize=(16, 12))
L0 = DSEP * 256
heat(axs[0, 1], cell_T, LogNorm(0.6, 30), "Blues",
     "(b) median T/$\\ell$ at $\\ell$ = %g (20 trials; %% annihilated if not 0 or 100)" % L0, "median T/$\\ell$ (sweeps per bond length)")
heat(axs[1, 0], cell_a, TwoSlopeNorm(1, 0.7, 2.2), "RdBu_r",
     r"(c) exponent $\alpha$ in T $\propto \ell^\alpha$, fit over $\ell$ = 96, 192, 384", r"$\alpha$  (1 = linear, 2 = quadratic)")
heat(axs[1, 1], cell_h, LogNorm(0.03, 1), "Purples",
     "(d) median max extent along $e_1$ / $\\ell$ at $\\ell$ = %g" % L0, "extent / $\\ell$")
VA_A = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
FIT_Y = (-1.0, 0.0, 0.75)
ax = axs[0, 0]; cm = plt.get_cmap("coolwarm")
for y in ys:
    pts = [(R[(VA_A, y, s)]["d"], R[(VA_A, y, s)]["T"], R[(VA_A, y, s)]["p"])
           for s in WANT if (VA_A, y, s) in R and np.isfinite(R[(VA_A, y, s)]["T"])]
    if not pts or abs(y) > 1.25: continue
    l, t, p = map(np.array, zip(*pts)); col = cm((y + 1.25) / 2.5)
    ax.plot(l, t, "-", color=col, lw=1.5, label="%g" % y)
    ax.scatter(l, t, s=36, color=[col if q == 1 else "white" for q in p], edgecolors=col, zorder=3)
    if y in FIT_Y:
        a = alpha(VA_A, y)
        if np.isfinite(a):
            lf = np.array([DSEP * s for s in SFIT]); tf = np.array([R[(VA_A, y, s)]["T"] for s in SFIT])
            c0 = np.exp(np.mean(np.log(tf) - a * np.log(lf)))
            xx = np.geomspace(18, 500, 50)
            dc = tuple(0.7 * np.array(col[:3]))          # darker shade so pale (y ~ 0) fits stay visible
            ax.plot(xx, c0 * xx ** a, "--", color=dc, lw=1.2, zorder=2)
            ax.annotate(r"$\alpha$ = %.2f" % a, (xx[-1], c0 * xx[-1] ** a), xytext=(4, 0),
                        textcoords="offset points", color=dc, fontsize=9, va="center")
ax.axvline(L0, color=INK2, lw=1, ls=":")
ax.text(L0, 0.98, r"$\ell$ = %g " % L0, transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=9, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(18, 700)
ax.set_xlabel(r"initial separation $\ell$ (bond lengths)"); ax.set_ylabel("median removal time T (sweeps)")
ax.set_title(r"(a) $v_a^0$ = %g: raw T vs $\ell$ for each y (hollow: some trials did not annihilate; dashed: $\alpha$ fit)" % VA_A,
             fontsize=10, loc="left")
ax.legend(title="1.5 $v_f^0$ − $v_a^0$", frameon=False, fontsize=8, ncol=2, loc="upper left")
ax.grid(color=GRID, lw=0.8, which="both"); ax.set_axisbelow(True)
fig.suptitle("e1 pair, TWO-LOW flux rule, grid regular in $v_a^0$ and 1.5 $v_f^0$ − $v_a^0$.  Dashed: y = −1 (free anyon speed);  "
             "dotted: y = +1 (chase speed).  Grey: fail; white: $v_f^0$ ≤ 0.", fontsize=11)
fig.tight_layout()
save(fig, "e1_push", dpi=140)
