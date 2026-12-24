# Per-(L, p) statistics from decode_torus output files, in either format:
#   full:  one line per trial "outcome t n_err n_flux_left bits" (5 columns)
#   quiet (-q): one line per failing trial (6 columns, trial index appended) plus a summary "S ntrials nfail sum_t"
# Files may mix both (pooled runs).  outcome 0 trivial, 1 nontrivial, 2 timeout.
import glob, os, re
import numpy as np

# Failure criterion for outcome-1 trials (timeouts are handled by the callers):
#   "all" (default): any of the six sector parities odd.
#   "maj" (env TORUS_CRIT=maj): only the deconfined e1e2e3 logical counts.  Per cut, a pattern with 1 odd
#   colour is cleared to the trivial sector by the minimum-weight completion (apply that colour), 2 odd
#   colours are completed by the third colour into a logical (state 7) string, 3 odd is a logical.  So a
#   cut fails iff >= 2 of its colours are odd, and the trial fails iff either cut fails.
CRIT = os.environ.get("TORUS_CRIT", "all")
CSUF = "_maj" if CRIT == "maj" else ""

def majfail(bits):
    b = int(bits, 16)
    return any(sum(b >> (2 * i + k) & 1 for i in range(3)) >= 2 for k in (0, 1))

def stats(f):
    n = n1 = n2 = nfx = 0; ts = 0.0; tfull = []
    for l in open(f):
        w = l.split()
        if not w: continue
        if w[0] == "S":
            n += int(w[1]); ts += float(w[3])
        elif len(w) == 5:
            o = int(w[0]); n += 1; ts += float(w[1]); tfull.append(float(w[1]))
            n1 += o == 1 and (CRIT != "maj" or majfail(w[4])); n2 += o == 2; nfx += o != 0 and int(w[3]) > 0
        elif len(w) == 6:   # quiet failure line; its trial is counted in the S line
            o = int(w[0]); n1 += o == 1 and (CRIT != "maj" or majfail(w[4])); n2 += o == 2; nfx += o != 0 and int(w[3]) > 0
    return dict(n=n, n1=n1, n2=n2, nfx=nfx, tsum=ts, tfull=np.array(tfull))

def load(ddir, va="1.5", vf="1"):
    D = {}
    for f in glob.glob(f"{ddir}/va{va}_vf{vf}_L*_p*.txt"):
        L, p = re.findall(r"_L(\d+)_p([\d.]+)\.txt", f)[0]
        s = stats(f)
        if s["n"]: D[(int(L), float(p))] = s
    return D
