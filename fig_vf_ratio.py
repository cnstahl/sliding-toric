"""Effective flux-string velocity per unit push rate, v_eff / v_f, for the three flux rules:
  * previous (unrotated) lattice, two-edge rule  -- 1D chain MC (data/chain/J_N4000.txt, v = 3J)
    plus the lattice check (data_unrotated/pushstring); v = 1.5 v_f (1 - rho_d), rho_d measured
  * rotated lattice (report e62359a), all three low edges -- exact ASEP, v = (sqrt3/4) v_f
  * rotated lattice, any two low edges -- (3 sqrt3/4) v_f at small v_f, drifts up slowly
Rotated data: data/rotated/str_r{2,3}_vf*_s*.txt from ./rotated (string mode), slope over the
second half of each run.  Rotated 1D chain MC: data/chain2/rule{3,2,2_nowell}.txt from
analysis/chain2_mc.c (columns N vf rule v v/vf flux_per_col; seeds averaged).  All velocities in bond lengths per sweep, for the string
perpendicular to e1."""
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

s3 = 3 ** .5
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
C_OLD, C3, C2 = "#7a7a7a", "#2a78d6", "#e8762b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

def rotated(r):
    by = {}
    for f in glob.glob(f"data/rotated/str_r{r}_vf*_s*.txt"):
        vf = float(re.search(r"_vf([\d.]+)_s", f).group(1))
        rows = [l.split() for l in open(f)]
        d = np.array([r for r in rows if len(r) == 3 and r[0][0].isdigit()], float)
        if len(d) < 10 or d[-1, 0] < 800: continue   # every run goes to t >= 800; skip ones in progress
        m = d[:, 0] >= d[-1, 0] / 2
        by.setdefault(vf, []).append((np.polyfit(d[m, 0], d[m, 1], 1)[0], d[m, 2].mean()))
    out = []
    for vf in sorted(by):
        a = np.array(by[vf]); v = a[:, 0] / vf
        out.append((vf, v.mean(), v.std(ddof=1) / len(v) ** .5 if len(v) > 1 else 0, a[:, 1].mean()))
    return np.array(out)

c = np.loadtxt("data/chain/J_N4000.txt")
old_vf, old_r = c[:, 1], 3 * c[:, 2] / c[:, 1]
lat = []
for f in glob.glob("data_unrotated/pushstring/vf*.txt"):
    vf = float(re.search(r"vf([\d.]+)\.txt", f).group(1))
    d = np.loadtxt(f); t = d[:, 1]; m = t > t.max() / 2
    sl = [np.polyfit(t[(d[:, 0] == k) & m], d[(d[:, 0] == k) & m, 4], 1)[0] for k in np.unique(d[:, 0])]
    lat.append((vf, np.mean(sl) / vf, np.std(sl) / np.sqrt(len(sl)) / vf))
lat = np.array(sorted(lat))
r3, r2 = rotated(3), rotated(2)

def chain(name):
    a = np.loadtxt(f"data/chain2/{name}.txt", usecols=(1, 4))
    vf = np.unique(a[:, 0])
    return vf, np.array([a[a[:, 0] == x, 1].mean() for x in vf])
ch3, ch2, ch2n = chain("rule3"), chain("rule2"), chain("rule2_nowell")
for name, a in (("three low", r3), ("two low", r2)):
    print(name); [print("  v_f=%-6g v/v_f=%.4f +- %.4f  flux/col=%.3f" % tuple(row)) for row in a]

fig, ax = plt.subplots(figsize=(8.6, 5.8))
X = (0.004, 14)
ax.axhline(3 * s3 / 4, color=C2, lw=1, ls="--", alpha=.7)
ax.axhline(s3 / 4, color=C3, lw=1, ls="--", alpha=.7)
ax.axhline(1.5, color=C_OLD, lw=1, ls="--", alpha=.7)
ax.text(X[1] / 1.15, 3 * s3 / 4 - .06, r"$3\sqrt{3}/4 \approx 1.30$  (two low, small-$v_f$ limit)", color=C2, fontsize=9, va="top", ha="right")
ax.text(X[1] / 1.15, s3 / 4 - .025, r"$\sqrt{3}/4 \approx 0.433$  (three low, exact ASEP)", color=C3, fontsize=9, va="top", ha="right")
ax.text(X[0] * 1.15, 1.5 + .02, "1.5  (previous rule, small-$v_f$ limit: flat string)", color=C_OLD, fontsize=9, va="bottom")

ax.plot(old_vf, old_r, color=C_OLD, lw=2, label="previous lattice, two-edge rule (1D chain MC)")
ax.errorbar(lat[:, 0], lat[:, 1], lat[:, 2], fmt="s", ms=6, color=C_OLD, mec="white", mew=1,
            label="previous lattice, two-edge rule (honeycomb lattice)")
ax.plot(*ch2, color=C2, lw=2, label="rotated, any two low edges (1D chain MC)")
ax.plot(*ch2n, color=C2, lw=1.2, ls=":", label="  same chain without the one-column well/peak moves")
ax.errorbar(r2[:, 0], r2[:, 1], r2[:, 2], fmt="o", ms=6, color=C2, mec="white", mew=1,
            label="rotated, any two low edges (honeycomb lattice)")
ax.plot(*ch3, color=C3, lw=2, label="rotated, all three low edges (1D chain MC)")
ax.errorbar(r3[:, 0], r3[:, 1], r3[:, 2], fmt="o", ms=6, color=C3, mec="white", mew=1,
            label="rotated, all three low edges (honeycomb lattice)")
ax.set_xscale("log"); ax.set_xlim(*X); ax.set_ylim(0, 1.72)
ax.set_xlabel(r"flux slide rate  $v_f$  (per plaquette per sweep)")
ax.set_ylabel(r"$v_\mathrm{eff}\,/\,v_f$   (bond lengths per push)")
ax.set_title(r"Flux string perpendicular to $e_1$: velocity per unit push rate", fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 0.3))
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("img/vf_ratio.png", dpi=150)
print("wrote img/vf_ratio.png")
