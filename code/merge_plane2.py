# Merge the Sherlock sweep output (data/plane2_raw/v{v}_c{chunk}.txt, columns
# sep outcome time width height peak [span_e1 span_perp]) into data/plane2/v{v}_s{sep}.txt
# in the per-point format of decode_pair_plane.
#
# The r3 sweep had tasks requeued after a node hiccup (sh03-04n19, 2026-12-18 ~23:30):
# a requeued task reruns from the start with the same seeds while the original kept
# appending, and some unflushed lines were lost.  So:
#   * exact duplicate lines are dropped (same seed -> identical trial line);
#   * malformed lines (two writes interleaved) are dropped;
#   * a point is written once no chunk is still working on it.  Chunks whose array task
#     has completed are listed in data/plane2_raw/FINISHED ("v c" per line, written by
#     code/sherlock/fetch_r3.sh from sacct); any other chunk is working on its last sep if
#     that sep is short, else on the next sep.
# Lost lines are a contiguous block of seeds, not selected by outcome, so short points
# are unbiased; their trial counts are printed.

import collections
import glob
import os
import re

SRC, DST = "data/plane2_raw", "data/plane2"
TRIALS = 250
SS = [4, 8, 12, 16, 24, 32, 48]     # as in code/sherlock/plane_sweep.sbatch

finished = set()
if os.path.exists(SRC + "/FINISHED"):
    finished = {tuple(l.split()) for l in open(SRC + "/FINISHED") if l.strip()}

rows = collections.defaultdict(lambda: collections.defaultdict(list))   # (v, s) -> chunk -> lines
busy = set()
for f in glob.glob(SRC + "/v*_c*.txt"):
    v, c = re.search(r"/v([\d.]+)_c(\d+)\.txt", f).groups()
    seen, last = set(), None
    for line in open(f):
        p = line.split()
        if len(p) not in (6, 8) or line in seen or int(p[0]) not in SS:
            continue
        seen.add(line)
        last = int(p[0])
        rows[v, last][int(c)].append(" ".join(p[1:]))
    if (v, c) not in finished:
        if last is None:
            busy.add((v, SS[0]))
        elif len(rows[v, last][int(c)]) < TRIALS:
            busy.add((v, last))
        elif last != SS[-1]:
            busy.add((v, SS[SS.index(last) + 1]))

os.makedirs(DST, exist_ok=True)
done = 0
for (v, s), ch in sorted(rows.items(), key=lambda k: (float(k[0][0]), k[0][1])):
    n = sum(len(x) for x in ch.values())
    if any(bv == v and s >= bs for bv, bs in busy):   # a busy chunk hasn't reached seps beyond its current one
        print("in progress: v=%s sep=%d (%d trials so far)" % (v, s, n))
        continue
    with open("%s/v%s_s%d.txt" % (DST, v, s), "w") as out:
        for c in sorted(ch):
            out.write("\n".join(ch[c]) + "\n")
    done += 1
    if n < 4 * TRIALS:
        print("short: v=%s sep=%d  %d trials (%s)" % (v, s, n, ", ".join("c%d:%d" % (c, len(x)) for c, x in sorted(ch.items()))))
print("wrote %d points" % done)
