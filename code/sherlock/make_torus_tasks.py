# Pack the (L, p, trials) work for code/sherlock/torus.sbatch into array tasks of ~TARGET seconds.
# Cost per trial ~ K L^2 <t>, K from local timing; <t>(L, p) from the local (1.5, 1) scan,
# interpolated in log p and extrapolated in L with the 32 -> 48 power law.
# Writes code/sherlock/torus_tasks.txt: one line per task, items "L,p,chunk,ntrials" separated by spaces.
# Usage: python3 code/sherlock/make_torus_tasks.py [timing_dir [out]]  (defaults data/torus, code/sherlock/torus_tasks.txt)
import sys
import numpy as np
DDIR = sys.argv[1] if len(sys.argv) > 1 else "data/torus"
OUTF = sys.argv[2] if len(sys.argv) > 2 else "code/sherlock/torus_tasks.txt"
K, TARGET = 0.45e-6, 1500.0
PS = [0.02, 0.03, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.08, 0.10]
NTR = {8: 20000, 16: 20000, 24: 20000, 32: 20000, 48: 10000, 64: 10000, 96: 5000, 128: 2000}
grid = ["0.02", "0.03", "0.04", "0.05", "0.06", "0.08", "0.10"]
T = {L: np.array([np.loadtxt(f"{DDIR}/va1.5_vf1_L{L}_p{p}.txt", usecols=1).mean() for p in grid]) for L in (8,16,24,32,48)}
grid = [float(p) for p in grid]
def tmean(L, p):
    f = lambda LL: np.exp(np.interp(np.log(p), np.log(grid), np.log(T[LL])))
    if L in T: return f(L)
    b = np.log(f(48) / f(32)) / np.log(48 / 32)
    return f(48) * (L / 48) ** b
items = []
for L, n in NTR.items():
    for p in PS:
        c1 = K * L * L * tmean(L, p)               # seconds per trial
        nch = int(np.ceil(n * c1 / TARGET))
        for c in range(nch):
            m = n // nch + (c < n % nch)
            items.append((m * c1, f"{L},{p:.3f}".rstrip("0") + f",{c},{m}"))
items.sort(reverse=True)
bins = []
for cost, it in items:
    for b in bins:
        if b[0] + cost <= TARGET: b[0] += cost; b[1].append(it); break
    else: bins.append([cost, [it]])
with open(OUTF, "w") as fo:
    for b in bins: fo.write(" ".join(b[1]) + "\n")
tot = sum(c for c, _ in items)
print(f"{len(items)} items, {len(bins)} tasks, total {tot/3600:.0f} CPU-h (local speed), "
      f"task est. min {min(b[0] for b in bins)/60:.1f} max {max(b[0] for b in bins)/60:.1f} min")
for L in NTR: print(L, " ".join(f"{p:g}:{K*L*L*tmean(L,p):.2g}s" for p in PS))
