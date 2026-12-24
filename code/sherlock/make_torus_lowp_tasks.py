# Work list for the low-p scan (BW rule, va=1.5, vf=1): effective failure weight w(L) from
# p_fail ~ p^w at fixed L.  Trials per (L, p) are set for ~100 failures where affordable (cap 1e7),
# from a rough p^w extrapolation of the BW Sherlock scan.  Mean decoding time per trial is
# taken from that scan at p = 0.02 (an overestimate at lower p).  Runs use decode_torus -q, which
# prints only failing trials and a summary line.
# Usage: python3 code/sherlock/make_torus_lowp_tasks.py [out]   (default code/sherlock/torus_lowp_tasks.txt)
import sys
import numpy as np
OUTF = sys.argv[1] if len(sys.argv) > 1 else "code/sherlock/torus_lowp_tasks.txt"
K, TARGET = 0.45e-6, 1500.0
# (L, p): trials
NTR = {
    (8, 0.005): 4_000_000, (8, 0.007): 2_000_000, (8, 0.01): 1_000_000, (8, 0.014): 300_000, (8, 0.02): 200_000,
    (16, 0.01): 2_000_000, (16, 0.014): 1_000_000, (16, 0.02): 300_000, (16, 0.028): 100_000,
    (24, 0.01): 10_000_000, (24, 0.014): 4_000_000, (24, 0.02): 1_000_000, (24, 0.028): 200_000,
    (32, 0.014): 10_000_000, (32, 0.02): 3_000_000, (32, 0.028): 400_000, (32, 0.04): 100_000,
    (48, 0.02): 6_000_000, (48, 0.028): 2_000_000, (48, 0.04): 200_000,
}
TM = {8: 5.0, 16: 8.3, 24: 10.5, 32: 12.2, 48: 15.0}      # mean t at p = 0.02 (BW Sherlock scan)
items = []
for (L, p), n in NTR.items():
    c1 = K * L * L * TM[L] * (p / 0.02) ** 0.3 + 2e-8 * 9 * L * L   # dynamics + error generation
    nch = int(np.ceil(n * c1 / TARGET))
    for c in range(nch):
        m = n // nch + (c < n % nch)
        items.append((m * c1, f"{L},{p:g},{c},{m}"))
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
for L in TM: print(L, f"{sum(n * (K*L*L*TM[L]*(p/0.02)**0.3) for (LL, p), n in NTR.items() if LL == L)/3600:.1f} CPU-h")
