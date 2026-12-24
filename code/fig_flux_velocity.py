"""Transverse flux-string velocity vs push rate v_f for the two-low rule (rotated lattice, report
e62359a): a face flips when at least two of its three -e_i side edges carry its flux.
(a) raw honeycomb-lattice data: string position (mean height along e1) minus its initial value,
    vs time up to t = 800 (linear axes), for each seed (data/rotated/str_r2_vf*_s*.txt from ./rotated, string mode;
    columns t position flux_edges_per_column).
(b) fitted velocities: lattice (slope over the second half of each run, mean +- s.e. over
    seeds) and the 1D chain MC (data/chain2/rule2.txt from code/analysis/chain2_mc.c; columns
    N vf rule v v/vf flux_per_col; seeds averaged), with the exact small-v_f slope 3 sqrt3/4.
Velocities in bond lengths per sweep, for a string perpendicular to e1."""
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save
from matplotlib.colors import LogNorm

s3 = 3 ** .5
INK, INK2, GRID, C2 = "#191919", "#666666", "#e6e6e6", "#e8762b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

raw = {}
for f in glob.glob("data/rotated/str_r2_vf*_s*.txt"):
    vf = float(re.search(r"_vf([\d.]+)_s", f).group(1))
    rows = [l.split() for l in open(f)]
    d = np.array([r for r in rows if len(r) == 3 and r[0][0].isdigit()], float)
    if len(d) < 10 or d[-1, 0] < 800: continue
    raw.setdefault(vf, []).append(d)
vfs = sorted(raw)
lat = []
for vf in vfs:
    sl = [np.polyfit(d[d[:, 0] >= d[-1, 0] / 2, 0], d[d[:, 0] >= d[-1, 0] / 2, 1], 1)[0] for d in raw[vf]]
    lat.append((vf, np.mean(sl), np.std(sl, ddof=1) / len(sl) ** .5))
lat = np.array(lat)
a = np.loadtxt("data/chain2/rule2.txt", usecols=(1, 3))
cvf = np.unique(a[:, 0]); cv = np.array([a[a[:, 0] == x, 1].mean() for x in cvf])

fig, (p, q) = plt.subplots(1, 2, figsize=(12, 4.8))
norm = LogNorm(min(vfs), max(vfs)); cm = plt.get_cmap("viridis")
for vf in vfs:
    for d in raw[vf]:
        m = d[:, 0] <= 800                       # every run covers t <= 800
        p.plot(d[m, 0], d[m, 1] - d[0, 1], color=cm(norm(vf)), lw=1, alpha=.8)
    d = raw[vf][0]; d = d[d[:, 0] <= 800]
    if d[-1, 1] - d[0, 1] > 400:
        p.annotate("%g" % vf, (d[-1, 0], d[-1, 1] - d[0, 1]), xytext=(4, 0), textcoords="offset points",
                   fontsize=8, color=INK2, va="center")
p.text(805, 120, "$v_f^0$ ≤ 0.25", fontsize=8, color=INK2, va="center")
p.set_xlim(0, 880); p.set_ylim(0, 11500)
p.set_xlabel("time (sweeps)"); p.set_ylabel("string displacement along e1 (bond lengths)")
p.set_title("(a) honeycomb lattice, raw: each seed (4 per $v_f^0$), labelled by $v_f^0$", fontsize=10, loc="left")
p.grid(color=GRID, lw=0.8, which="major"); p.set_axisbelow(True)

x = np.linspace(0, 10.5, 50)
q.plot(x, 3 * s3 / 4 * x, color=INK2, lw=1, ls="--", zorder=1, label=r"exact small-$v_f^0$: $v_f = \frac{3\sqrt{3}}{4}\,v_f^0$")
q.plot(cvf, cv, color=C2, lw=2, alpha=.55, label="1D chain Monte Carlo", zorder=2)
q.errorbar(lat[:, 0], lat[:, 1], lat[:, 2], fmt="o", ms=6, color=C2, mec="white", mew=1,
           label="honeycomb lattice (late-time slope, ±1 s.e.)", zorder=3)
q.set_xlim(0, 10.5); q.set_ylim(0, 14.5)
q.set_xlabel(r"flux slide rate  $v_f^0$  (per plaquette per sweep)")
q.set_ylabel("string velocity $v_f$ (bond lengths / sweep)")
q.set_title("(b) fitted velocity", fontsize=10, loc="left")
q.legend(frameon=False, loc="upper left")
q.grid(color=GRID, lw=0.8); q.set_axisbelow(True)
for ax in (p, q):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.suptitle("Two-low rule: flux string perpendicular to $e_1$", fontsize=11, x=0.01, ha="left")
fig.tight_layout()
save(fig, "flux_velocity", dpi=150)
