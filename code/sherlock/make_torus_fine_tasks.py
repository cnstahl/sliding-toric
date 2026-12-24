# Work list for the fine scan around the BW threshold (p_c ~ 0.065 at va=1.5, vf=1).
# Same packing as make_torus_tasks.py, but <t>(L, p) comes from the Sherlock BW scan
# (data/torus_bw_sherlock), extrapolated past L=128 with the 96 -> 128 power law.
# Usage: python3 code/sherlock/make_torus_fine_tasks.py [out [L:n,L:n,... [p,p,...]]]
#   (defaults code/sherlock/torus_fine_tasks.txt and the fine-scan grid below)
import sys
import numpy as np
DDIR = "data/torus_bw_sherlock"
OUTF = sys.argv[1] if len(sys.argv) > 1 else "code/sherlock/torus_fine_tasks.txt"
import os
K, TARGET = 0.45e-6, float(os.environ.get("TARGET", 1500.0))
PS = [0.058, 0.060, 0.062, 0.064, 0.066, 0.068, 0.070, 0.072]
NTR = {32: 40000, 48: 40000, 64: 20000, 96: 10000, 128: 6000}
if len(sys.argv) > 2: NTR = {int(a): int(b) for a, b in (x.split(":") for x in sys.argv[2].split(","))}
if len(sys.argv) > 3: PS = [float(x) for x in sys.argv[3].split(",")]
grid = ["0.055", "0.06", "0.065", "0.07", "0.08"]
def load_t(L, p):
    t = []
    for ln in open(f"{DDIR}/va1.5_vf1_L{L}_p{p}.txt"):
        w = ln.split()
        if len(w) >= 5: t.append(float(w[1]))
    return np.mean(t)
T = {L: np.array([load_t(L, p) for p in grid]) for L in (32, 48, 64, 96, 128)}
grid = [float(p) for p in grid]
def tmean(L, p):
    f = lambda LL: np.exp(np.interp(np.log(p), np.log(grid), np.log(T[LL])))
    if L in T: return f(L)
    b = np.log(f(128) / f(96)) / np.log(128 / 96)
    return f(128) * (L / 128) ** b
items = []
for L, n in NTR.items():
    for p in PS:
        c1 = K * L * L * tmean(L, p)
        nch = int(np.ceil(n * c1 / TARGET))
        for c in range(nch):
            m = n // nch + (c < n % nch)
            items.append((m * c1, f"{L},{p:.3f},{c},{m}"))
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
for L, n in NTR.items(): print(L, n, f"{sum(n*K*L*L*tmean(L,p) for p in PS)/3600:.1f} CPU-h", " ".join(f"{p:g}:{tmean(L,p):.0f}" for p in PS))
