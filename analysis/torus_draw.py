"""Draw a decode_torus snapshot: flux edges coloured by type, anyons as markers."""
import numpy as np
from matplotlib.collections import LineCollection
from torus_snap import FTYPE
R3 = np.sqrt(3)
COL = ["#ec4647", "#008a17", "#257de0"]          # colour 1, 2, 3 = red, green, blue (project convention)
# edge endpoints relative to the hexagon centre: T, UR, LR
EOFF = np.array([[[-0.5, R3/2], [0.5, R3/2]], [[0.5, R3/2], [1, 0]], [[1, 0], [0.5, -R3/2]]])
def centres(L):
    c, r = np.divmod(np.arange(L * L), L)
    return np.stack([1.5 * c, R3 * (r + (c & 1) / 2)], 1)
def draw(ax, L, st, q, lw=1.2, ms=5):
    C = centres(L); ft = FTYPE[st]
    for i in range(3):
        e = np.nonzero(ft == i + 1)[0]
        if len(e): ax.add_collection(LineCollection(C[e // 3][:, None, :] + EOFF[e % 3], colors=COL[i], linewidths=lw))
    v = np.nonzero(q)[0]
    pos = C[v // 2] + np.where((v % 2)[:, None] == 0, [1, 0], [0.5, R3 / 2])
    for i in range(3):
        m = (q[v] >> i) & 1 == 1
        ax.plot(pos[m, 0], pos[m, 1], "o", ms=ms, mfc=COL[i], mec="#191919", mew=0.8, ls="none")
    ax.set_xlim(-1, 1.5 * L); ax.set_ylim(-1, R3 * L + 1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#cccccc")
