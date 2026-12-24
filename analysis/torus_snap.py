"""Read decode_torus snapshot files: header int32 L; frames of (double t, uint8 st[3L^2], uint8 q[2L^2])."""
import numpy as np
def load(fn):
    raw = open(fn, "rb").read()
    L = int(np.frombuffer(raw[:4], np.int32)[0]); NE, NV = 3 * L * L, 2 * L * L
    fs = 8 + NE + NV; n = (len(raw) - 4) // fs
    a = np.frombuffer(raw[4:4 + n * fs], np.uint8).reshape(n, fs)
    t = a[:, :8].copy().view(np.float64)[:, 0]
    return L, t, a[:, 8:8 + NE], a[:, 8 + NE:]
FTYPE = np.array([0, 1, 2, 3, 3, 2, 1, 0])   # odd colour out + 1 (colour i in bit i)
