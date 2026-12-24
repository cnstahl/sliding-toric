# Offline decoding on an L x L torus (decode_torus.c): i.i.d. X^i errors at rate p per
# colour per edge, dynamics until no anyons remain, success = trivial sector.
# data/torus/va{va}_vf{vf}_L{L}_p{p}.txt: outcome t n_err n_flux_left bits
# Usage: python3 code/fig_torus_decoder.py [va vf [datadir [pc]]]   (defaults 1.5 1 data/torus_bw_all_sherlock;
#   data/torus_sherlock holds the merged Sherlock runs, figures get a _sherlock suffix)
# Main figure: (a) p_fail vs p; (b) p_fail vs L and (c) mean decoding time vs L, for p < pc only
#   (pc default 0.065, the crossing of the BW Sherlock scan).
import glob, re, sys
from torus_load import load, CSUF
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figsave import save

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e", "#0a2c5c", "#061a3a"]
va, vf = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("1.5", "1")
DDIR = sys.argv[3] if len(sys.argv) > 3 else "data/torus_bw_all_sherlock"
PC = float(sys.argv[4]) if len(sys.argv) > 4 else 0.065
PRAMP = ["#e9b3d8", "#dc93c6", "#cd72b3", "#bb549f", "#a33a8a", "#882476", "#6c1260", "#510848"]
SUF = ("_bw" if "bw" in DDIR else "") + ("_pooled" if "pooled" in DDIR else "") + ("_all" if "_all" in DDIR else "") + ("_sherlock" if "sherlock" in DDIR else "")

D = load(DDIR, va, vf)   # (L, p) -> dict(n, n1, n2, nfx, tsum, tfull); full and quiet (-q) files
NN = lambda s: s["n"]; NF = lambda s: s["n1"] + s["n2"]      # timeouts count as failures
TM = lambda s: s["tsum"] / s["n"]
TE = lambda s: s["tfull"].std() / np.sqrt(s["n"]) if len(s["tfull"]) > 1 else np.nan   # std from the full-format trials
Ls = sorted({L for L, _ in D})

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.8))
print(f"v_a^0={va} v_f^0={vf}")
print(" L     p      n   P_fail   timeout  fail_w_flux  mean_t  median_t")
for k, L in enumerate(Ls):
    ps = sorted(p for LL, p in D if LL == L)
    pf, er, tm = [], [], []
    for p in ps:
        s = D[(L, p)]; n = NN(s)
        f = NF(s) / n
        pf.append(f); er.append(np.sqrt(max(f * (1 - f), 1 / n) / n))
        tm.append(TM(s))
        med = np.median(s["tfull"]) if len(s["tfull"]) else np.nan
        print(f"{L:3d} {p:6.3f} {n:7d} {f:8.4f} {s['n2']/n:8.4f} {s['nfx']:6d}/{NF(s):<5d}"
              f" {TM(s):8.1f} {med:8.1f}")
    c = RAMP[k]
    pf = np.array(pf); er = np.array(er)
    ps = np.array(ps); ns = np.array([NN(D[(L, p)]) for p in ps]); m = pf > 0
    # zero failures: plot the 1/n upper bound as an open downward triangle, joined by the line
    y = np.where(m, pf, 1 / ns)
    ax1.plot(ps, y, color=c, lw=2, label=f"$L={L}$")
    ax1.errorbar(ps[m], pf[m], yerr=er[m], color=c, ls="none", marker="o", ms=4, capsize=0)
    ax1.plot(ps[~m], y[~m], ls="none", marker="v", ms=6, mfc="white", mec=c, mew=1.5)
# (b), (c): subthreshold p only, one curve per p, labelled at the right end
# only the coarse p grid (the values run at the smallest L), so the fine-scan points do not add curves
psub = sorted({p for L, p in D if L == Ls[0] and p < PC - 1e-9})
for k, p in enumerate(psub):
    c = PRAMP[min(k + max(0, len(PRAMP) - len(psub)), len(PRAMP) - 1)]
    Lp = np.array([L for L in Ls if (L, p) in D])
    a = [D[(L, p)] for L in Lp]
    n = np.array([NN(x) for x in a]); nf = np.array([NF(x) for x in a])
    tm = np.array([TM(x) for x in a]); te = np.array([TE(x) for x in a])
    m = nf > 0
    if m.any():
        ax2.errorbar(Lp[m], nf[m] / n[m], yerr=np.sqrt(nf[m]) / n[m], color=c, lw=2, marker="o", ms=4, capsize=0)
        ax2.text(Lp[m][-1] + 3, nf[m][-1] / n[m][-1], f"{p:g}", color=INK2, fontsize=8, va="center")
    ax2.plot(Lp[~m], 1 / n[~m], ls="none", marker="v", ms=6, mfc="white", mec=c, mew=1.5)
    ax3.errorbar(Lp, tm, yerr=te, color=c, lw=2, marker="o", ms=4, capsize=0)
    ax3.text(Lp[-1] * 1.05, tm[-1], f"{p:g}", color=INK2, fontsize=8, va="center")
ax2.set_yscale("log"); ax2.set_xlim(0, Ls[-1] * 1.12); ax2.set_ylim(3e-5, 0.2)
ax3.set_xscale("log", base=2); ax3.set_yscale("log")
ax3.set_xticks(Ls); ax3.set_xticklabels([str(L) for L in Ls]); ax3.minorticks_off()
ax3.set_xlim(Ls[0] * 0.85, Ls[-1] * 1.4)
ax1.set_yscale("log")
for ax in (ax1, ax2, ax3):
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ax1.set_xlabel("$p$ (per colour per edge)"); ax2.set_xlabel("$L$"); ax3.set_xlabel("$L$")
ax1.set_ylabel("failure probability $p_\\mathrm{fail}$"); ax2.set_ylabel("$p_\\mathrm{fail}$")
ax3.set_ylabel("mean decoding time $T_\\mathrm{decode}$")
ax2.text(0.98, 0.98, "curves labelled by $p$\nopen triangles: no failures, at $1/n$", transform=ax2.transAxes,
         ha="right", va="top", fontsize=8, color=INK2)
ax1.legend(frameon=False, fontsize=9)
ax1.set_xlim(0.02, 0.1); ax1.set_ylim(5e-4, 1.3)
ax1.text(0.02, 0.98, "open triangles: no failures,\nplotted at $1/n$", transform=ax1.transAxes,
         ha="left", va="top", fontsize=8, color=INK2)
ax1.set_title(f"(a) $v_a^0={va},\\ v_f^0={vf}$", loc="left", fontsize=10)
ax2.set_title(f"(b) $p_\\mathrm{{fail}}$ vs $L$, $p < {PC:g}$", loc="left", fontsize=10)
ax3.set_title(f"(c) decoding time vs $L$, $p < {PC:g}$", loc="left", fontsize=10)
fig.tight_layout()
save(fig, f"torus_decoder_va{va}_vf{vf}".replace(".", "p") + SUF + CSUF)

# standalone p_fail vs p, linear axes, so the crossing is visible
fig, ax = plt.subplots(figsize=(5, 3.8))
for k, L in enumerate(Ls):
    ps = np.array(sorted(p for LL, p in D if LL == L))
    ns = np.array([NN(D[(L, p)]) for p in ps])
    pf = np.array([NF(D[(L, p)]) for p in ps]) / ns
    er = np.sqrt(np.maximum(pf * (1 - pf), 1 / ns) / ns)
    ax.errorbar(ps, pf, yerr=er, color=RAMP[k], lw=2, marker="o", ms=4, capsize=0, label=f"$L={L}$")
ax.set_xlim(0, 0.125); ax.set_ylim(0, 0.9)
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlabel("$p$ (per colour per edge)"); ax.set_ylabel("$p_\\mathrm{fail}$")
ax.set_title(f"$v_a^0={va},\\ v_f^0={vf}$", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
save(fig, f"torus_pfail_va{va}_vf{vf}".replace(".", "p") + SUF + CSUF)

# p_fail vs L at fixed p: shows whether failure keeps falling with L below the crossing
pall = sorted({p for _, p in D})
fig, ax = plt.subplots(figsize=(5.4, 3.9))
SEQ = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e", "#0a2c5c"]
for k, p in enumerate(pall):
    Lp = np.array([L for L in Ls if (L, p) in D])
    a = [D[(L, p)] for L in Lp]
    n = np.array([NN(x) for x in a]); nf = np.array([NF(x) for x in a])
    m = nf > 0
    if not m.any(): continue
    pf = nf / n; er = np.sqrt(np.maximum(nf, 1)) / n
    c = SEQ[k % len(SEQ)]
    ax.errorbar(Lp[m], pf[m], yerr=er[m], color=c, lw=2, marker="o", ms=4, capsize=0)
    ax.text(Lp[m][-1] * 1.06, pf[m][-1], f"{p:g}", color=INK2, fontsize=8, va="center")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(Ls); ax.set_xticklabels([str(L) for L in Ls]); ax.minorticks_off()
ax.set_xlim(Ls[0] * 0.85, Ls[-1] * 1.45)
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlabel("$L$"); ax.set_ylabel("$p_\\mathrm{fail}$")
ax.set_title(f"$v_a^0={va},\\ v_f^0={vf}$; curves labelled by $p$", loc="left", fontsize=10)
fig.tight_layout()
save(fig, f"torus_pfail_vs_L_va{va}_vf{vf}".replace(".", "p") + SUF + CSUF)
