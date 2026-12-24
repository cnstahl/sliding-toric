# Two experiments probing the low- and high-v regimes (decode_pair_plane, init 1 and 2).
#   data/single/v{v}.txt   lone e1e2e3 composite: trial t n_flux n_anyons width height
#   data/e1pair/v{v}_s{sep}.txt  two e1 anyons joined by type-1 flux:
#                          outcome time width height peak
# Top: mean flux vs time for the lone composite, and its late-time growth rate vs v.
# Bottom: time to annihilate the e1 pair vs separation, and the fitted exponent vs v.

import glob
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

OUT = "img/regimes.png"
ROOT3 = 3 ** 0.5
DSEP = 1.5   # bond lengths per unit of sep: armchair seed string perpendicular to e1 (report e62359a)
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac",
        "#0f4a96", "#0e3d7e"]
INK, INK2, GRID, REF, ACC = "#191919", "#666666", "#e6e6e6", "#8a8a8a", "#f47230"

def ramp(i, n):
    return RAMP[int(round(2 + i * (len(RAMP) - 3) / max(n - 1, 1)))]   # skip the two lightest steps

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

def style(a):
    a.grid(color=GRID, lw=0.8, which="both")
    a.spines[["top", "right"]].set_visible(False)

# ---- experiment 1
single = {}
for f in glob.glob("data/single/v*.txt"):
    a = np.loadtxt(f, ndmin=2)
    if len(a):
        single[float(re.search(r"/v([\d.]+)\.txt", f).group(1))] = a
vs1 = sorted(single)
rates, rerr = [], []
for i, v in enumerate(vs1):
    a = single[v]
    tgrid = np.unique(np.round(a[:, 1], -1))
    tr = np.unique(a[:, 0])
    # each trial's flux on the common grid (rows sampled every 10 sweeps)
    F = np.full((len(tr), len(tgrid)), np.nan)
    for j, k in enumerate(tr):
        b = a[a[:, 0] == k]
        idx = np.searchsorted(tgrid, np.round(b[:, 1], -1))
        F[j, idx] = b[:, 2]
    mean = np.nanmean(F, axis=0)
    ax[0, 0].plot(tgrid, mean, color=ramp(i, len(vs1)), lw=2, label="v_a = %g" % v)
    late = tgrid >= tgrid[-1] / 2
    per = [np.polyfit(tgrid[late & ~np.isnan(r)], r[late & ~np.isnan(r)], 1)[0] for r in F
           if (late & ~np.isnan(r)).sum() > 3]
    rates.append(np.mean(per)); rerr.append(np.std(per) / len(per) ** 0.5)
    print("single v=%-5g trials=%d  flux at end %.1f  late slope %.4f ± %.4f" %
          (v, len(tr), mean[-1], rates[-1], rerr[-1]))
ax[0, 0].set_xlabel("time (sweeps)")
ax[0, 0].set_ylabel("mean number of flux edges")
ax[0, 0].set_title("Lone e1e2e3 composite: flux vs time", loc="left")
style(ax[0, 0])

# inset: the first 200 sweeps, from short runs sampled every sweep (data/single_short)
ins = ax[0, 0].inset_axes([0.08, 0.40, 0.46, 0.52])
for i, v in enumerate(vs1):
    f = "data/single_short/v%g.txt" % v
    try:
        a = np.loadtxt(f, ndmin=2)
    except OSError:
        continue
    t = np.round(a[:, 1]).astype(int)
    tt = np.unique(t)
    m = np.array([a[t == k, 2].mean() for k in tt])
    ins.plot(tt, m, color=ramp(i, len(vs1)), lw=1.5)
    print("short v=%-5g trials=%d  flux at t=50,100,200: %s" % (
        v, len(np.unique(a[:, 0])), [round(m[tt == k][0], 1) for k in (50, 100, 200) if k in tt]))
ins.set_xlim(0, 200)
ins.set_ylim(bottom=0)
ins.set_xlabel("time (sweeps)", fontsize=8)
ins.set_ylabel("mean flux edges", fontsize=8)
ins.tick_params(labelsize=8)
ins.set_title("first 200 sweeps (200 runs each)", fontsize=8, loc="left", color=INK2)
ins.grid(color=GRID, lw=0.6)
ins.set_facecolor("white")

vv = np.linspace(1, max(vs1), 100)
ax[0, 1].plot(vv, 3 * (vv - 1), "--", color=REF, lw=1.5,
              label="3 (v_a − 1), no fit")
ax[0, 1].axvline(1, color=REF, lw=1, ls=":")
ax[0, 1].annotate("v_c = 1", (1, max(rates) * 0.45), xytext=(-5, 0), ha="right",
                  textcoords="offset points", color=INK2)
for i, v in enumerate(vs1):
    ax[0, 1].errorbar([v], [rates[i]], yerr=[rerr[i]], fmt="o", color=ramp(i, len(vs1)), ms=7,
                      mec="white", mew=1.5, label="v_a = %g" % v)
ax[0, 1].axhline(0, color=REF, lw=1)
ax[0, 1].set_xlabel("anyon slide rate  v_a")
ax[0, 1].set_ylabel("late-time flux growth rate (edges / sweep)")
ax[0, 1].set_title("Growth rate over the second half of the run", loc="left")
ax[0, 1].legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
style(ax[0, 1])

# ---- experiment 2
pair = {}
for f in glob.glob("data/e1pair/v*_s*.txt"):
    v, s = re.search(r"/v([\d.]+)_s(\d+)\.txt", f).groups()
    a = np.loadtxt(f, ndmin=2)
    if len(a):
        pair[float(v), int(s)] = a
VMAX2 = 1.5                       # experiment 2: plot v <= VMAX2 only
vs2 = sorted({k[0] for k in pair if k[0] <= VMAX2})
for i, v in enumerate(vs2):
    ss = sorted(s for vv, s in pair if vv == v)
    d = np.array(ss) * DSEP
    T = np.array([np.median(pair[v, s][pair[v, s][:, 0] == 0, 1]) for s in ss])
    P = np.array([(pair[v, s][:, 0] == 0).mean() for s in ss])
    c = ramp(i, len(vs2))
    ax[1, 0].plot(d, T, "-o", color=c, lw=2, ms=5, mec="white", mew=1.2, label="v_a = %g" % v)
    ax[1, 1].plot(d, P, "-o", color=c, lw=2, ms=5, mec="white", mew=1.2, label="v_a = %g" % v)
    print("e1pair v=%-5g " % v + "  ".join("d=%.0f:Tmed=%.0f(P=%.2f)" % x for x in zip(d, T, P)))
dd = np.array([3, 130])
for p, k, lab in ((1, 0.6, "∝ $\\ell$"), (2, 0.6, "∝ $\\ell^2$")):
    ax[1, 0].plot(dd, k * dd ** p, ":", color=REF, lw=1.2)
    ax[1, 0].annotate(lab, (dd[-1], k * dd[-1] ** p), xytext=(4, 0), textcoords="offset points",
                      color=INK2, va="center")
for a in ax[1]:
    a.set_xscale("log")
    a.set_xlabel("initial separation $\\ell$ (bond lengths)")
    style(a)
ax[1, 0].set_yscale("log")
ax[1, 0].set_ylabel("median time to annihilate (sweeps)")
ax[1, 0].set_title("e1 pair joined by flux: time to annihilate (annihilated trials)", loc="left")
ax[1, 1].set_ylim(-0.02, 1.02)
ax[1, 1].set_ylabel("P(annihilated)")
ax[1, 1].set_title("…before the flux spans 4096 cells or t = 10⁵", loc="left")
ax[1, 1].legend(frameon=False, ncol=2, fontsize=8, loc="lower left")

fig.suptitle("Probing the two regimes on the unbounded plane", x=0.01, ha="left")
fig.tight_layout()
save(fig, OUT, dpi=130)
