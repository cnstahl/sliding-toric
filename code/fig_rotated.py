"""Rotated (horizontal-edge) honeycomb: flux-string and anyon velocities.
Data: data/rotated from ./rotated (see rotated.c)."""
import glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save
s3 = 3 ** .5
C3, C2, CA = "#2a6fdb", "#d9822b", "#3b3b3b"

def string_v(r, vf):
    vs = []
    for f in glob.glob(f"data/rotated/str_r{r}_vf{vf}_s*.txt"):
        d = np.loadtxt(f); m = d[:, 0] >= 100
        vs.append(np.polyfit(d[m, 0], d[m, 1], 1)[0])
    return np.mean(vs), np.std(vs, ddof=1) / len(vs) ** .5

def anyon_v(va):
    vs = []
    for f in glob.glob(f"data/rotated/any_va{va}_s*.txt"):
        d = np.array([l.split() for l in open(f) if "annih" not in l], float)
        m = (d[:, 0] >= 10) & (d[:, 0] <= 100)
        vs.append(np.polyfit(d[m, 0], d[m, 1], 1)[0])
    return np.mean(vs), np.std(vs, ddof=1) / len(vs) ** .5

VF = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
VA = [0, 0.5, 1, 1.5, 2, 3, 4]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
x = np.linspace(0, 4.2, 50)
a.plot(x, s3 / 4 * x, color=C3, lw=1.5, alpha=.6)
a.plot(x, 3 * s3 / 4 * x, color=C2, lw=1.5, alpha=.6, ls="--")
for r, c, lab in [(3, C3, "all three low edges"), (2, C2, "any two low edges")]:
    v = np.array([string_v(r, vf) for vf in VF])
    a.errorbar(VF, v[:, 0], v[:, 1], fmt="o", ms=6, color=c, mec="white", mew=1, label=lab)
a.text(3.5, s3 / 4 * 3.5 - .55, r"$\frac{\sqrt{3}}{4}v_f^0$", color=C3, ha="right", fontsize=12)
a.text(3.0, 3 * s3 / 4 * 3.0 + .25, r"$\frac{3\sqrt{3}}{4}v_f^0$ (small $v_f^0$)", color=C2, ha="right", fontsize=11)
a.set_xlabel(r"flux slide rate  $v_f^0$"); a.set_ylabel("string velocity $v_f$ (edge lengths / sweep)")
a.set_title("Flux string perpendicular to $e_1$", fontsize=11)
a.legend(frameon=False, loc="upper left"); a.set_xlim(0, 4.3); a.set_ylim(0, 5.8)
xa = np.linspace(0, 4.2, 50)
b.plot(xa, s3 / 2 * (xa - 1), color=CA, lw=1.5, alpha=.5)
v = np.array([anyon_v(va) for va in VA])
b.errorbar(VA, v[:, 0], v[:, 1], fmt="o", ms=6, color=CA, mec="white", mew=1)
b.axhline(0, color="0.8", lw=.8, zorder=0)
b.text(3.4, s3 / 2 * 2.4 - .45, r"$\frac{\sqrt{3}}{2}(v_a^0-1)$", color=CA, fontsize=12)
b.set_xlabel(r"anyon slide rate  $v_a^0$"); b.set_ylabel("anyon velocity $v_a^-$ (edge lengths / sweep)")
b.set_title(r"Leading $e_1$ anyon of a pair ($v_f^0=1$)", fontsize=11)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25, lw=.6)
fig.tight_layout(); save(fig, "rotated_velocities", dpi=150)
