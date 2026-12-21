# Effective velocity of a lone e1 anyon on the report's lattice (e62359a: horizontal
# edges, e1 up), decode_pair_plane init 5; data/lone_e1/v{v}.txt: trial t n_flux n_anyons height.
# The anyon zigzags straight up over the unique edge with positive overlap with e1, each
# step at 30 degrees to e1, i.e. sqrt3/2 of height.  Its trailing string is straight and
# immune to plaquette cooling and the flux slide, and its edge count is a birth-death
# chain: forward (slide) rate v_a, backward (edge-cool retracing the last edge) rate 1.
# So the string grows at v_a - 1 edges per sweep and the anyon climbs at
# (sqrt3/2)(v_a - 1) bond lengths per sweep above v_c = 1.  Previous lattice orientation
# (unrotated, same slide rule): 0.75 (v_a - 1).
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
BLUE, ORANGE = "#2370cd", "#d9622b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

runs = {}
for f in glob.glob("data/lone_e1/v*.txt"):
    runs[float(re.search(r"v([\d.]+)\.txt", f).group(1))] = np.loadtxt(f)
vs = sorted(runs)
rate = []
for v in vs:
    d = runs[v]; t = d[:, 1]; m = t >= t.max() / 2
    s = [np.polyfit(t[(d[:, 0] == k) & m], d[(d[:, 0] == k) & m, 4], 1)[0] for k in np.unique(d[:, 0])]
    rate.append((np.mean(s), np.std(s) / len(s) ** 0.5))
rate = np.array(rate)

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
a = ax[0]
cm = plt.get_cmap("viridis")
for j, v in enumerate(vs):
    d = runs[v]
    ts = np.unique(d[:, 1].round(0))
    h = [d[d[:, 1].round(0) == x, 4].mean() for x in ts]
    a.plot(ts, h, color=cm(j / (len(vs) - 1)), lw=2)
    if v >= 1.25: a.annotate("v_a = %g" % v, (ts[-1], h[-1]), xytext=(4, 0), textcoords="offset points",
               fontsize=8, color=INK2, va="center")
a.text(ts[-1], 70, "v_a ≤ 1.1", fontsize=8, color=INK2, va="bottom", ha="left")
a.set_xlim(0, ts[-1] * 1.18)
a.set_xlabel("time (sweeps)")
a.set_ylabel("mean height of the e1 anyon (bond lengths)")
a.set_title("Lone e1 anyon, 20 trials per v_a", loc="left")
a.grid(color=GRID, lw=0.8); a.spines[["top", "right"]].set_visible(False)

b = ax[1]
x = np.linspace(0, max(vs) * 1.02, 400)
b.plot(x, 3 ** 0.5 / 2 * np.maximum(x - 1, 0), color=BLUE, lw=2, label="theory: (√3/2)(v_a − 1),  v_c = 1")
b.plot(x, 0.75 * np.maximum(x - 1, 0), color=REF, lw=1.5, ls="--",
       label="previous (unrotated) lattice: 0.75 (v_a − 1)")
b.errorbar(vs, rate[:, 0], yerr=rate[:, 1], fmt="o", ms=8, mfc=ORANGE, mec="white", mew=1.5,
           ecolor=ORANGE, label="simulation (late-time slope, ±1 s.e.)")
b.set_xlabel("anyon slide rate  v_a  (per vertex per sweep)")
b.set_ylabel("anyon velocity (bond lengths per sweep)")
b.set_title("Effective velocity: linear above v_c = 1", loc="left")
b.grid(color=GRID, lw=0.8); b.spines[["top", "right"]].set_visible(False)
b.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("img/lone_e1.png", dpi=130)
print("wrote img/lone_e1.png")
