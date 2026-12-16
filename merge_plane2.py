# Merge the Sherlock sweep output (data/plane2_raw/v{v}_c{chunk}.txt, columns
# sep outcome time width height peak) into data/plane2/v{v}_s{sep}.txt in the
# per-point format of decode_pair_plane.  Only points where every chunk has all its
# trials are written, so a sweep that is still running gives the finished points.
# A line cut off mid-write is dropped.

import collections
import glob
import os
import re
import sys

SRC, DST = "data/plane2_raw", "data/plane2"
NCHUNK, TRIALS = 4, 250

rows = collections.defaultdict(lambda: collections.defaultdict(list))   # (v, s) -> chunk -> lines
for f in glob.glob(SRC + "/v*_c*.txt"):
    v, c = re.search(r"/v([\d.]+)_c(\d+)\.txt", f).groups()
    for line in open(f):
        p = line.split()
        if len(p) != 6:
            continue
        rows[v, int(p[0])][int(c)].append(" ".join(p[1:]))

os.makedirs(DST, exist_ok=True)
done = partial = 0
for (v, s), ch in sorted(rows.items(), key=lambda k: (float(k[0][0]), k[0][1])):
    if len(ch) == NCHUNK and all(len(x) == TRIALS for x in ch.values()):
        with open("%s/v%s_s%d.txt" % (DST, v, s), "w") as out:
            for c in sorted(ch):
                out.write("\n".join(ch[c]) + "\n")
        done += 1
    else:
        partial += 1
        print("incomplete: v=%s sep=%d  (%s)" % (v, s, ", ".join("c%d:%d" % (c, len(x)) for c, x in sorted(ch.items()))))
print("wrote %d complete points, skipped %d incomplete" % (done, partial))
