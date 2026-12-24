"""Build decode_torus states by hand: lattice helpers mirroring decode_torus.c, string walks, snapshot writer."""
import numpy as np
R3 = np.sqrt(3)
class Lat:
    def __init__(s, L):
        s.L = L; s.NE, s.NV = 3 * L * L, 2 * L * L
        s.st = np.zeros(s.NE, np.uint8)
    def hid(s, c, r): return (c % s.L) * s.L + (r % s.L)
    def N(s, h): c, r = divmod(h, s.L); return s.hid(c, r + 1)
    def S(s, h): c, r = divmod(h, s.L); return s.hid(c, r - 1)
    def SE(s, h): c, r = divmod(h, s.L); return s.hid(c + 1, r - 1 + (c & 1))
    def NW(s, h): c, r = divmod(h, s.L); return s.hid(c - 1, r + (c & 1))
    def vert_edges(s, v):
        h = v >> 1
        return [3 * h + 1, 3 * h + 2, 3 * s.SE(h)] if v % 2 == 0 else [3 * h, 3 * h + 1, 3 * s.N(h) + 2]
    def edge_verts(s, e):
        h, k = divmod(e, 3)
        if k == 0: return 2 * s.NW(h), 2 * h + 1
        if k == 1: return 2 * h + 1, 2 * h
        return 2 * h, 2 * s.S(h) + 1
    def vpos(s, v):
        h = v >> 1; c, r = divmod(h, s.L)
        x, y = 1.5 * c, R3 * (r + (c & 1) / 2)
        return np.array([x + 1, y]) if v % 2 == 0 else np.array([x + 0.5, y + R3 / 2])
    def other(s, e, v): a, b = s.edge_verts(e); return b if a == v else a
    def edir(s, e, v):          # direction (deg) of edge e leaving vertex v, minimal image
        d = s.vpos(s.other(e, v)) - s.vpos(v)
        W, H = 1.5 * s.L, R3 * s.L
        d[0] -= W * np.round(d[0] / W); d[1] -= H * np.round(d[1] / H)
        return np.degrees(np.arctan2(d[1], d[0])) % 360
    def best(s, v, ang, exclude=()):
        es = [e for e in s.vert_edges(v) if e not in exclude]
        return max(es, key=lambda e: np.cos(np.radians(s.edir(e, v) - ang)))
    def walk(s, v, ang, n, state, first=None):
        """Lay n edges from v heading along ang (deg), each XORed with state; returns end vertex and edges."""
        es, prev = [], None
        for j in range(n):
            e = first if (j == 0 and first is not None) else s.best(v, ang, exclude=(prev,) if prev is not None else ())
            s.st[e] ^= state; es.append(e); prev = e; v = s.other(e, v)
        return v, es
    def charges(s):
        q = np.zeros(s.NV, np.uint8)
        for e in range(s.NE):
            if s.st[e]:
                a, b = s.edge_verts(e); q[a] ^= s.st[e]; q[b] ^= s.st[e]
        return q
    def write(s, fn):
        with open(fn, "wb") as f:
            f.write(np.int32(s.L).tobytes()); f.write(np.float64(0).tobytes())
            f.write(s.st.tobytes()); f.write(s.charges().tobytes())

def stuck_core(L=96, n=8, m=12, c0=48, r0=48):
    """The t=50 core of trial 466 with inner strings of n edges and legs of m edges.
    Central backward R vertex of hexagon (c0, r0): type-1 (red) inner string along -e1 (270 deg),
    type-2 (green) along -e2 (150), type-3 (blue) along -e3 (30), each in the complementary state
    (7 ^ (1 << i)) so the junctions carry no charge.  Outer junctions: top-left (end of green) has a
    red leg up and a blue leg along e3; top-right (end of blue) a red leg up and a green leg along e2;
    bottom (end of red) a blue leg along e3 and a green leg along e2.  Legs are single-colour X^i
    strings ending in e_i anyons.  Returns (lattice, central vertex)."""
    lat = Lat(L); v0 = 2 * lat.hid(c0, r0)
    E1, E2, E3 = 90, 330, 210
    ends = {}
    for i, ang in ((0, 270), (1, 150), (2, 30)):
        ends[i], es = lat.walk(v0, ang, n, 7 ^ (1 << i))
        ends[i] = (ends[i], es[-1])
    def legs(vend, inner, a1, s1, a2, s2):
        e1 = lat.best(vend, a1, exclude=(inner,))
        e2 = [e for e in lat.vert_edges(vend) if e not in (inner, e1)][0]
        lat.walk(vend, a1, m, s1, first=e1); lat.walk(vend, a2, m, s2, first=e2)
    legs(*ends[1], E1, 1, E3, 4)    # top-left: red up, blue along e3
    legs(*ends[2], E1, 1, E2, 2)    # top-right: red up, green along e2
    legs(*ends[0], E3, 4, E2, 2)    # bottom: blue along e3, green along e2
    return lat, v0
