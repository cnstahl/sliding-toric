# Effective velocity of a lone e1 anyon on the report's lattice (e62359a: horizontal edges, e1 up),
# leading and trailing.  decode_pair_plane, v_f = 0, time series trial t n_flux n_anyons height:
#   data/lone_e1/v{v}.txt   init 5: a bare e1 anyon, which leaves a straight string behind it
#                           (20 trials, tmax 2000, dtcheck 10)
#   data/trail_e1/v{v}.txt  init 7: the e1 anyon at the bottom end of a straight e1 zigzag
#                           2500 two-edge units long, i.e. climbing its own trail
#                           (20 trials, tmax 500, dtcheck 10; never reaches the top end)
# The anyon zigzags straight up over the unique edge with positive overlap with e1, each step
# rising sqrt3/2.  The straight string is immune to plaquette cooling, so only the anyon's
# end moves.  Leading: the slide (rate v_a) adds an edge and edge cooling (rate 1) removes the
# last one, so v = (sqrt3/2)(v_a - 1) above v_c = 1.  Trailing: the slide and edge cooling
# both step the anyon forward onto the string and delete that edge, so v = (sqrt3/2)(v_a + 1).
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#2370cd", "#d9622b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
S3 = 3 ** 0.5

def load(d):
    runs = {float(re.search(r"v([\d.]+)\.txt", f).group(1)): np.loadtxt(f) for f in glob.glob(d + "/v*.txt")}
    vs = sorted(runs); rate = []
    for v in vs:
        a = runs[v]; t = a[:, 1]; m = t >= t.max() / 2
        s = [np.polyfit(t[(a[:, 0] == k) & m], a[(a[:, 0] == k) & m, 4], 1)[0] for k in np.unique(a[:, 0])]
        rate.append((np.mean(s), np.std(s) / len(s) ** 0.5))
    return runs, vs, np.array(rate)
lead, vl, rl = load("data/lone_e1")
trail, vt, rt = load("data/trail_e1")
for name, vs, r in (("leading", vl, rl), ("trailing", vt, rt)):
    print(name); [print("  v_a=%-5g v=%.3f +- %.3f" % (v, *x)) for v, x in zip(vs, r)]

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.15]})
cm = plt.get_cmap("viridis")
for a, runs, vs, title, lab_min in ((ax[0], lead, vl, "(a) leading: lone e1 anyon", 1.25),
                                     (ax[1], trail, vt, "(b) trailing: e1 anyon climbing its own string", 0)):
    for j, v in enumerate(vs):
        d = runs[v]; ts = np.unique(d[:, 1].round(0))
        h = [d[d[:, 1].round(0) == x, 4].mean() for x in ts]
        a.plot(ts, h, color=cm(v / 4), lw=2)
        if v >= lab_min and v in (0, 0.5, 1, 1.25, 1.5, 2, 3, 4):
            a.annotate("$v_a^0$ = %g" % v, (ts[-1], h[-1]), xytext=(4, 0), textcoords="offset points",
                       fontsize=8, color=INK2, va="center")
    a.set_xlim(0, ts[-1] * 1.2)
    a.set_xlabel("time (sweeps)"); a.set_ylabel("mean height of the e1 anyon (bond lengths)")
    a.set_title(title + ", 20 trials per $v_a^0$", loc="left", fontsize=10)
    a.grid(color=GRID, lw=0.8); a.spines[["top", "right"]].set_visible(False)
ax[0].text(2030, -40, "$v_a^0$ ≤ 1.1", fontsize=8, color=INK2, va="top", ha="left")

b = ax[2]
x = np.linspace(0, 4.1, 400)
b.plot(x, S3 / 2 * (x + 1), color=ORANGE, lw=1.5, alpha=.7, label=r"trailing theory: $v_a^+ = \frac{\sqrt{3}}{2}(v_a^0 + 1)$")
b.plot(x, S3 / 2 * np.maximum(x - 1, 0), color=BLUE, lw=1.5, alpha=.7, label=r"leading theory: $v_a^- = \frac{\sqrt{3}}{2}(v_a^0 - 1)$")
b.errorbar(vt, rt[:, 0], yerr=rt[:, 1], fmt="s", ms=7, mfc=ORANGE, mec="white", mew=1.2, ecolor=ORANGE,
           label="trailing, simulation")
b.errorbar(vl, rl[:, 0], yerr=rl[:, 1], fmt="o", ms=7, mfc=BLUE, mec="white", mew=1.2, ecolor=BLUE,
           label="leading, simulation")
b.set_xlabel("anyon slide rate  $v_a^0$  (per vertex per sweep)")
b.set_ylabel("anyon velocity $v_a^\\pm$ along $e_1$ (bond lengths per sweep)")
b.set_title("(c) effective velocity (late-time slope, ±1 s.e.)", loc="left", fontsize=10)
b.set_xlim(0, 4.2); b.set_ylim(0, 4.6)
b.grid(color=GRID, lw=0.8); b.spines[["top", "right"]].set_visible(False)
b.legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout()
save(fig, "lone_e1", dpi=140)
