# Decoding milestones of an e1e2e3 composite pair with push_flux, as fig_decode_milestones.py.  TWO-LOW rule (FLUX_RULE=2), Sherlock milestones_push_2low.sbatch.
# data/milestones_push_2low/va{va}_vf{vf}_s{sep}.txt from decode_pair_plane (init 0, dtcheck 0.25,
# tmax 200 sep): outcome time width height peak M1 M2 M3 M4.  d = 1.5 sep bond lengths
# (armchair seed string perpendicular to e1, report e62359a).
# Phases (annihilated trials): 1 start->M1 merge, 2 M1->M2 split 1+2 types (M1->M3 if M2
# skipped), 3 M2->M3 2-type piece breaks up, 4 M3->M4 last anyons annihilate.
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NAMES = ["1  start → merge", "2  merged → split 1+2 types", "3  2-type piece breaks up", "4  last anyons annihilate"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
S3 = 1.5   # bond lengths per unit of sep

data = {}
for f in glob.glob("data/milestones_push_2low/va*_vf*_s*.txt"):
    va, vf, s = re.findall(r"va([\d.]+)_vf([\d.]+)_s(\d+)\.txt", f)[0]
    a = np.loadtxt(f, ndmin=2)
    # drop separations where most trials overflow the window (outcome 3; e.g. sep >= 256
    # at WMAX 8192) -- the push string outgrows it before the pair decodes
    if len(a) and (a[:, 0] == 3).mean() < 0.5: data[(va, vf), int(s)] = a
pts = sorted({k[0] for k in data}, key=lambda p: -float(p[0]))
# only points where (nearly) every trial decodes; below v_c (e.g. v_a = 0.5) the composites
# stay compact, wander, and mostly time out before merging
pts = [p for p in pts if all((a[:, 0] == 0).mean() >= 0.9 for (q, s), a in data.items() if q == p)]

def phases(a):
    ok = a[(a[:, 0] == 0) & (a[:, 5] >= 0) & (a[:, 7] >= 0)]
    m1, m2, m3, m4 = ok[:, 5], ok[:, 6], ok[:, 7], ok[:, 8]
    skip = m2 < 0
    end2 = np.where(skip, m3, m2)
    return np.stack([m1, end2 - m1, np.where(skip, 0, m3 - m2), m4 - m3], axis=1), skip.mean(), (a[:, 0] == 0).mean()

fig, ax = plt.subplots(len(pts), 2, figsize=(13, 5 * len(pts)), squeeze=False,
                       gridspec_kw={"width_ratios": [1.25, 1]})
for r, p in enumerate(pts):
    ss = sorted(s for q, s in data if q == p)
    d = np.array(ss) * S3
    P = [phases(data[p, s]) for s in ss]
    M = np.array([x[0].mean(axis=0) for x in P])
    T = M.sum(axis=1)
    print("v_a=%s v_f=%s" % p)
    for s, x, m in zip(ss, P, M):
        print("  d=%6.1f n=%3d annih=%.2f skipM2=%.2f  T/d=%.2f  phases/d %s" % (
            s * S3, len(x[0]), x[2], x[1], m.sum() / (s * S3), np.round(m / (s * S3), 2)))
    big = d >= 50
    fits = [np.polyfit(np.log(d[big]), np.log(np.maximum(y[big], 1e-9)), 1)[0] for y in [T] + list(M.T)]
    print("  exponents (d>=50): total %.2f, phases %s" % (fits[0], np.round(fits[1:], 2)))

    a = ax[r, 0]
    a.plot(d, T, "-o", color=INK, lw=2, ms=6, mec="white", mew=1.5, label="total  (α = %.2f)" % fits[0])
    for k in range(4):
        E = [x[0][:, k] for x in P]
        a.errorbar(d, M[:, k], yerr=[e.std() / len(e) ** 0.5 for e in E], fmt="-o", color=SERIES[k],
                   lw=2, ms=6, mec="white", mew=1.5, label="%s  (α = %.2f)" % (NAMES[k], fits[k + 1]))
    dd = np.array([0.8 * d[0], 1.25 * d[-1]])
    for e, lab in [(1, "∝ $\\ell$"), (2, "∝ $\\ell^2$")]:
        y = 0.6 * T[-1] * (dd / dd[-1]) ** e
        a.plot(dd, y, ":", color=REF, lw=1.2)
        a.annotate(lab, (dd[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=INK2,
                   va="center", ha="left")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.7 * d[0], 1.7 * d[-1])
    a.set_ylim(max(0.3, M[M > 0].min() / 2), T.max() * 3)
    a.set_xlabel("initial separation $\\ell$ (bond lengths)")
    a.set_ylabel("mean duration (sweeps)")
    a.set_title("$v_a^0$ = %s, $v_f^0$ = %s: phase durations (±1 s.e.; α fit over $\\ell$ ≥ 50)" % p, loc="left")
    a.grid(color=GRID, lw=0.8, which="both")
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, loc="upper left", fontsize=9)

    b = ax[r, 1]
    share = M / T[:, None]
    x = np.arange(len(ss)); bottom = np.zeros(len(ss))
    for k in range(4):
        b.bar(x, share[:, k], 0.7, bottom=bottom, color=SERIES[k], edgecolor="white", lw=2)
        for i in range(len(ss)):
            if share[i, k] > 0.06:
                b.text(i, bottom[i] + share[i, k] / 2, "%.0f%%" % (100 * share[i, k]), ha="center",
                       va="center", fontsize=8, color="white" if k in (0, 2) else INK)
        bottom += share[:, k]
    for i in range(len(ss)):
        b.text(i, 1.01, "%.1f" % (T[i] / d[i]), ha="center", va="bottom", fontsize=8, color=INK2)
    b.set_xticks(x, ["%.0f" % v for v in d])
    b.set_xlabel("initial separation $\\ell$ (bond lengths)")
    b.set_ylabel("share of mean decoding time")
    b.set_title("where the time goes (number on top: T/$\\ell$)", loc="left", pad=16)
    b.set_ylim(0, 1)
    b.spines[["top", "right"]].set_visible(False)

h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SERIES]
fig.legend(h, NAMES, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005))
fig.suptitle("e1e2e3 composite pair, TWO-LOW flux rule: decoding milestones (annihilated trials; components checked every 0.25 sweeps)",
             x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.98))
save(fig, "milestones_push_2low", dpi=130)
