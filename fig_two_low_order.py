# A hexagon where the two-low-edge flux slide is order dependent: red (e1) and blue (e3)
# both qualify, using disjoint edges of their low sides.  Report frame: e1 up, e2 330, e3 210.
import numpy as np
import matplotlib.pyplot as plt
from figsave import save

R, G, B = 0, 1, 2
COL = {None: "0.82", R: "#d62728", G: "#2ca02c", B: "#1f77b4"}
NAME = {R: "red", G: "green", B: "blue"}

# flat-topped hexagon, vertices at 0,60,...,300 degrees
ang = np.radians(np.arange(0, 360, 60))
V = np.c_[np.cos(ang), np.sin(ang)]
# edges by outward-normal angle: (vertex a, vertex b)
EDGES = {"top": (1, 2), "ul": (2, 3), "ll": (3, 4), "bot": (4, 5), "lr": (5, 0), "ur": (0, 1)}
# external stubs (radial edge at each vertex) that carry the strings in and out
STUB = {0: "s0", 2: "s2", 3: "s3", 5: "s5"}

def flip(edge_type, c):
    """apply colour c's spin flip to an edge carrying flux type edge_type (None = no flux)"""
    if edge_type is None:
        return c
    if edge_type == c:
        return None
    return 3 - edge_type - c      # the third colour

LOW = {R: ("bot", "ll", "lr"), B: ("lr", "top", "ur")}   # -e1 and -e3 sides

def qualifies(st, c):
    return sum(st[k] == c for k in LOW[c]) >= 2

def fire(st, c):
    return {k: (flip(t, c) if k in EDGES else t) for k, t in st.items()}

init = {k: None for k in EDGES}
init.update(bot=R, ll=R, top=B, ur=B)
init.update(s5=R, s3=R, s2=B, s0=B)

def red_first(st):
    st = fire(st, R)
    return fire(st, B) if qualifies(st, B) else st

def blue_first(st):
    st = fire(st, B)
    return fire(st, R) if qualifies(st, R) else st

both = fire(fire(init, R), B)
assert qualifies(init, R) and qualifies(init, B)

def nflux(st):
    return sum(st[k] is not None for k in EDGES)

panels = [
    (init, "initial: red and blue both qualify"),
    (red_first(init), "red first: blue no longer qualifies"),
    (blue_first(init), "blue first: red no longer qualifies"),
    (both, "both at once (what rotated.c does)"),
]

fig, axs = plt.subplots(1, 4, figsize=(14, 4.4))
for a, (st, title) in zip(axs, panels):
    # low-side shading for the initial panel
    if st is init:
        for c in (R, B):
            for k in LOW[c]:
                i, j = EDGES[k]
                a.plot(*np.c_[V[i], V[j]],
                       color=COL[c], lw=14, alpha=0.10, solid_capstyle="round", zorder=0)
    for k, (i, j) in EDGES.items():
        a.plot(*np.c_[V[i], V[j]], color=COL[st[k]], lw=5 if st[k] is not None else 2.2,
               solid_capstyle="round", zorder=2)
    for v, k in STUB.items():
        p, q = V[v], 1.55 * V[v]
        a.plot(*np.c_[p, q], color=COL[st[k]], lw=5, solid_capstyle="round", zorder=2)
    a.plot(*V.T, "o", color="0.25", ms=4, zorder=3)
    a.set_title(title, fontsize=11)
    a.text(0, -1.82, f"{nflux(st)} flux edges on the hexagon", ha="center", fontsize=10, color="0.3")
    a.set_aspect("equal"); a.axis("off")
    a.set_xlim(-1.75, 1.75); a.set_ylim(-1.95, 1.65)

# direction key on the first panel
a = axs[0]
o = np.array([-1.15, -1.25])
for vec, c, lab, off in (((0, 1), R, r"$e_1$", (0.12, 0.05)), ((-np.sqrt(3) / 2, -0.5), B, r"$e_3$", (-0.05, -0.2))):
    tip = o + 0.42 * np.array(vec)
    a.annotate("", tip, o, arrowprops=dict(arrowstyle="-|>", color=COL[c], lw=1.6))
    a.text(*(tip + off), lab, color=COL[c], fontsize=12, va="center")

fig.text(0.5, 0.01, "red = e1 flux, blue = e3 flux, green = both (red+blue fuse to green); "
         "faint bands mark each colour's low side", ha="center", fontsize=10, color="0.3")
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "two_low_order", dpi=150)
for st, t in panels:
    print(t.split("\n")[0], {k: (NAME[v] if v is not None else "-") for k, v in st.items() if k in EDGES})
