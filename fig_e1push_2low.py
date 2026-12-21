# Part B for the TWO-LOW flux rule (FLUX_RULE=2: a face flips when >= 2 of its 3 low edges carry its
# flux; one random colour per event).  Sherlock e1push_2low.sbatch, rotated lattice.
# data/e1push_2low/va{va}_vf{vf}_s{sep}.txt: outcome time width height peak span_e1 span_perp;
# tmax = 50 sep.  The seeded string is an armchair line perpendicular to e1, d = 1.5 sep
# bond lengths.  Dashed/dotted: decoding window v_a - 1 < 1.5 v_f < v_a + 1 (lower: free anyon speed;
# upper: chase speed; 1.5 ~ (2/sqrt3) x 1.30, the measured two-low string speed per unit v_f).
import glob, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save
from matplotlib.colors import LogNorm, TwoSlopeNorm

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ORANGE = "#d9622b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
S3 = 3 ** 0.5
DSEP = 1.5                       # bond lengths per unit of sep
R = {}
for f in glob.glob("data/e1push_2low/va*_vf*_s*.txt"):
    va, vf, s = re.findall(r"va([\d.]+)_vf([\d.]+)_s(\d+)\.txt", f)[0]
    a = np.loadtxt(f, ndmin=2)
    want = {16: 100, 32: 100, 64: 100, 128: 50, 256: 20}[int(s)]
    if len(a) < want: continue
    ok = a[:, 0] == 0
    T = np.median(np.where(ok, a[:, 1], np.inf))
    R[(float(va), float(vf), int(s))] = dict(p=ok.mean(), T=T, d=DSEP * int(s),
                                              h=np.median(a[:, 5]) / (DSEP * int(s)))
vas = sorted({k[0] for k in R}); vfs = sorted({k[1] for k in R}); seps = [16, 32, 64, 128, 256]

def alpha(va, vf):
    pts = [(np.log(R[(va, vf, s)]["d"]), np.log(R[(va, vf, s)]["T"])) for s in (64, 128, 256)
           if (va, vf, s) in R and np.isfinite(R[(va, vf, s)]["T"])]
    return np.polyfit(*zip(*pts), 1)[0] if len(pts) == 3 else np.nan

C2 = 1.30
va_line = np.linspace(-0.25, 4.5, 300)
LINES = [((va_line - 1) / 1.5, "--"), ((va_line + 1) / 1.5, ":")]   # 1.5 v_f = v_a -/+ 1

def edges(v, lo, hi):
    v = np.asarray(v, float); m = (v[1:] + v[:-1]) / 2
    return np.concatenate([[lo], m, [hi]])
XE = edges(vfs, 0, 5.5); YE = edges(vas, -0.25, 4.5)

from matplotlib.collections import PolyCollection
YMIN, YMAX = -2, 2

def heat(ax, M, labels, norm, cmap, title, cbl):
    # sheared coordinates: x = v_a, y = 1.5 v_f - v_a, so the window edges are y = -1 and y = +1.
    # Each grid point owns the (v_a, v_f) rectangle reaching halfway to its neighbours, which maps to
    # a parallelogram here.
    ax.set_facecolor("white")
    polys, vals, fail = [], [], []
    for i, va in enumerate(vas):
        for j, vf in enumerate(vfs):
            if labels[i][j] is None: continue
            c = [(YE[i], XE[j]), (YE[i + 1], XE[j]), (YE[i + 1], XE[j + 1]), (YE[i], XE[j + 1])]
            P = [(x, 1.5 * f - x) for x, f in c]
            (polys if np.isfinite(M[i, j]) else fail).append(P)
            if np.isfinite(M[i, j]): vals.append(M[i, j])
            cx, cy = va, 1.5 * vf - va
            h = 1.5 * (XE[j + 1] - XE[j]); w = YE[i + 1] - YE[i]
            if h >= 0.3 and w >= 0.25 and YMIN < cy < YMAX:
                dark = np.isfinite(M[i, j]) and cmap != "RdBu_r" and norm(M[i, j]) > 0.6
                ax.text(cx, cy, labels[i][j].replace("fail\n0%", "fail"), ha="center", va="center",
                        fontsize=6, color="white" if dark else INK, clip_on=True)
    ax.add_collection(PolyCollection(fail, facecolors="#eeeeee", edgecolors="white", lw=0.5))
    pc = PolyCollection(polys, array=np.array(vals), cmap=cmap, norm=norm, edgecolors="white", lw=0.5)
    ax.add_collection(pc)
    for y0, ls in [(-1, "--"), (1, ":")]:
        ax.axhline(y0, ls=ls, color=ORANGE, lw=2)
    ax.set_xlim(YE[0], YE[-1]); ax.set_ylim(YMIN, YMAX)
    ax.set_xlabel("anyon slide rate  $v_a^0$"); ax.set_ylabel("1.5 $v_f^0$ − $v_a^0$")
    ax.set_title(title, fontsize=10, loc="left")
    plt.colorbar(pc, ax=ax, label=cbl, fraction=0.05)

fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
# (a) T/d at the largest separation
M = np.full((len(vas), len(vfs)), np.nan); L = [[None] * len(vfs) for _ in vas]
for i, va in enumerate(vas):
    for j, vf in enumerate(vfs):
        r = R.get((va, vf, 256))
        if r is None: continue
        M[i, j] = r["T"] / r["d"] if np.isfinite(r["T"]) else np.nan
        L[i][j] = ("%.2f" % M[i, j] if np.isfinite(M[i, j]) else "fail") + ("" if r["p"] == 1 else "\n%d%%" % round(100 * r["p"]))
heat(axs[0, 0], M, L, LogNorm(0.7, 30), "Blues", "(a) median T/d at d = %g bond lengths (20 trials; %% annihilated if < 100)" % (DSEP * 256),
     "median T/d (sweeps per bond length)")
# (b) scaling exponent
M = np.full((len(vas), len(vfs)), np.nan); L = [[None] * len(vfs) for _ in vas]
for i, va in enumerate(vas):
    for j, vf in enumerate(vfs):
        if (va, vf, 256) not in R: continue
        M[i, j] = alpha(va, vf); L[i][j] = "%.2f" % M[i, j] if np.isfinite(M[i, j]) else "fail"
heat(axs[0, 1], M, L, TwoSlopeNorm(1, 0.7, 2.2), "RdBu_r", "(b) exponent α in T ∝ d^α, fit over d = %g, %g, %g" % (DSEP * 64, DSEP * 128, DSEP * 256),
     "α  (1 = linear, 2 = quadratic)")
# (c) T/d vs d for one v_a
VA_C = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
ax = axs[1, 0]
cm = plt.get_cmap("viridis")
for j, vf in enumerate(vfs):
    pts = [(R[(VA_C, vf, s)]["d"], R[(VA_C, vf, s)]["T"] / R[(VA_C, vf, s)]["d"], R[(VA_C, vf, s)]["p"])
           for s in seps if (VA_C, vf, s) in R]
    if not pts: continue
    d, y, p = map(np.array, zip(*pts))
    col = cm(j / max(len(vfs) - 1, 1))
    ax.plot(d, y, "-", color=col, lw=1.5, label="%g" % vf)
    ax.scatter(d, y, s=40, color=[col if q == 1 else "white" for q in p], edgecolors=col, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("initial separation d (bond lengths)"); ax.set_ylabel("median T / d")
ax.set_title("(c) $v_a^0$ = %g: T/d vs d (hollow: some trials did not annihilate)" % VA_C, fontsize=10, loc="left")
ax.legend(title="$v_f^0$", frameon=False, fontsize=8, ncol=2, loc="upper left")
ax.grid(color=GRID, lw=0.8, which="both"); ax.set_axisbelow(True)
# (d) vertical extent
M = np.full((len(vas), len(vfs)), np.nan); L = [[None] * len(vfs) for _ in vas]
for i, va in enumerate(vas):
    for j, vf in enumerate(vfs):
        r = R.get((va, vf, 128))
        if r is None: continue
        M[i, j] = r["h"]; L[i][j] = "%.2f" % r["h"]
heat(axs[1, 1], M, L, LogNorm(0.03, 10), "Purples", "(d) median max extent along e1 / d at d = %g" % (DSEP * 128),
     "height / d")
fig.suptitle("e1 pair, TWO-LOW flux rule, plotted against $v_a^0$ and 1.5 $v_f^0$ − $v_a^0$.  Dashed: 1.5 $v_f^0$ = $v_a^0$ − 1 (free anyon speed);  "
             "dotted: 1.5 $v_f^0$ = $v_a^0$ + 1 (chase speed).  Window predicted between them.", fontsize=11)
fig.tight_layout()
save(fig, "e1push_2low", dpi=140)
