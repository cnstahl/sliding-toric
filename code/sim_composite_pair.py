# Seed two composite e1e2e3 anyons 12 bond lengths apart in the middle of a big
# honeycomb and run the dynamics of the report (e62359a: horizontal edges, e1 up):
# slide / edge-cool / plaquette-cool / flux-slide, all interleaved.  Positions are
# stored in the report's frame (the cell frame rotated by +90 degrees).  Dumps the charge and flux
# configuration once per time step; fig_composite_pair_movie.py makes the mp4.

import random
import time
import numpy as np

LX, LY = 200, 200         # unit cells, so N_e = 3 L^2 edges and N_p = L^2 plaquettes
VELOCITY = 1.1            # v_a: anyon-slide steps per vertex per sweep
VF = 0.0                  # v_f: flux-slide steps per plaquette per sweep
SEP = 8                   # armchair string of SEP two-edge units perpendicular to e1: 1.5*8 = 12 bond lengths
FRAMES = 400              # one frame per time step
SEED = 1
OUT = "data/composite_pair.npz"

random.seed(SEED)
NC = LX * LY
NE = 3 * NC
NV = 2 * NC
NP = NC
ROOT3 = 3.0 ** 0.5

# sum_i F_e^i for the 8 states of an edge: 0 when all three colours agree, else 1
FLUX = [0, 1, 1, 1, 1, 1, 1, 0]
# which colour is the odd one out, i.e. the flux type: 0 is flux-free
FLUXTYPE = [0, 3, 2, 1, 1, 2, 3, 0]

def cell(x, y):
    return (x % LX) * LY + (y % LY)

OFF = ((0, 0), (1, -1), (0, -1))   # bond b runs from A(x,y) to B(x+dx,y+dy)

sb = [0] * NE      # 3*edge: start of this edge's three spins
ea = [0] * NE      # 3*vertex at the A end: start of its three charges
eb = [0] * NE      # 3*vertex at the B end
bt = [0] * NE      # bond type
ends = [None] * NE
for x in range(LX):
    for y in range(LY):
        c = cell(x, y)
        for b, (dx, dy) in enumerate(OFF):
            e = 3 * c + b
            va, vb = 2 * c, 2 * cell(x + dx, y + dy) + 1
            sb[e], ea[e], eb[e], bt[e], ends[e] = 3 * e, 3 * va, 3 * vb, b, (va, vb)

vedge = [[0, 0, 0] for _ in range(NV)]   # vedge[w][b]: the bond-b edge at vertex w
for e in range(NE):
    vedge[ea[e] // 3][bt[e]] = e
    vedge[eb[e] // 3][bt[e]] = e

pbase = []         # the six spin bases of each hexagon
for x in range(LX):
    for y in range(LY):
        pbase.append(tuple(3 * e for e in (
            3 * cell(x, y) + 0, 3 * cell(x, y) + 1,
            3 * cell(x, y + 1) + 2, 3 * cell(x, y + 1) + 1,
            3 * cell(x + 1, y) + 0, 3 * cell(x + 1, y) + 2)))

# vertex positions in the report's frame (horizontal, height along e1), wrapped into the
# WX = 1.5 LY by WY = sqrt3 LX rectangle.  Cell frame: A at (sqrt3 (x + y/2), 1.5 y), B one
# bond above; rotating by +90 degrees sends (X, Y) -> (-Y, X).
WX, WY = 1.5 * LY, ROOT3 * LX
xy = np.empty((NV, 2), dtype=np.float32)
for x in range(LX):
    for y in range(LY):
        c = cell(x, y)
        px, py = ROOT3 * x + 0.5 * ROOT3 * y, 1.5 * y
        xy[2 * c] = ((-py) % WX, px % WY)
        xy[2 * c + 1] = ((-py - 1.0) % WX, px % WY)

# edge midpoints, for drawing the flux
mid = np.empty((NE, 2), dtype=np.float32)
for e in range(NE):
    va, vb = ends[e]
    dx = xy[vb, 0] - xy[va, 0]
    if abs(dx) > 0.5 * WX:
        dx -= WX * np.sign(dx)
    dy = xy[vb, 1] - xy[va, 1]
    if abs(dy) > 0.5 * WY:
        dy -= WY * np.sign(dy)
    mid[e] = (xy[va, 0] + 0.5 * dx) % WX, (xy[va, 1] + 0.5 * dy) % WY

spin = [0] * (3 * NE)
charge = [0] * (3 * NV)

# a string with all three colours flipped carries no flux and leaves one
# e1e2e3 composite at each end
# armchair string perpendicular to e1 (vertical in the cell frame), as in decode_pair_plane.c
x0, y0 = LX // 2 + SEP // 4, LY // 2 - SEP // 2
path = []
for j in range(SEP):
    xj, yj = x0 - j // 2, y0 + j
    path.append(3 * cell(xj, yj) + 0)
    path.append(3 * cell(xj, yj + 1) + 2 if j % 2 == 0 else 3 * cell(xj - 1, yj + 1) + 1)
for e in path:
    for i in range(3):
        spin[3 * e + i] ^= 1
        charge[ea[e] + i] ^= 1
        charge[eb[e] + i] ^= 1
seed_xy = np.array([xy[2 * cell(x0, y0)], xy[2 * cell(x0 - SEP // 2, y0 + SEP)]], dtype=np.float32)

randrange = random.randrange
rnd = random.random

# anyon-slide (report e62359a): pick a vertex and move every e_i on it one step over the
# unique edge with positive overlap with e_i.  The report's lattice (horizontal edges,
# e1 up) is this cell frame rotated by +90 degrees: e1 = +x here, so A vertices (2c) use
# bond (i+1)%3 and B vertices bond (i+2)%3.
def slide_step():
    w = randrange(NV)
    q = [charge[3 * w + i] for i in range(3)]
    for i in range(3):
        if not q[i]:
            continue
        b = (i + 1) % 3 if w % 2 == 0 else (i + 2) % 3
        e = vedge[w][b]
        s0, a0, b0 = sb[e], ea[e], eb[e]
        spin[s0 + i] ^= 1
        charge[a0 + i] ^= 1
        charge[b0 + i] ^= 1

# flux-slide (report): on one hexagon, for each i, apply B_f^i if all three edges on its
# -e_i side carry type-i flux.  In pbase order (k0 left vertical, k1 lower-left, k2
# upper-left, k3 upper-right, k4 right vertical, k5 lower-right, cell frame where e1 = +x)
# the sides are -e1 {0,1,2}, -e2 {2,3,4}, -e3 {1,4,5}; at most one colour can qualify.
FSIDE = ((0, 1, 2), (2, 3, 4), (1, 4, 5))
FTYPE = [0, 3, 2, 1, 1, 2, 3, 0]
def flux_slide_step():
    pb = pbase[randrange(NP)]
    keys = [spin[b0] << 2 | spin[b0 + 1] << 1 | spin[b0 + 2] for b0 in pb]
    for i in range(3):
        if all(FTYPE[keys[k]] == i + 1 for k in FSIDE[i]):
            for b0 in pb:
                spin[b0 + i] ^= 1

# T=0 Glauber on H_sim over the 8 states of one edge: flux on the edge plus the
# anyons at its two vertices, uniform among the minimisers
def edge_cool_step():
    e = randrange(NE)
    s0, a0, b0 = sb[e], ea[e], eb[e]
    key = spin[s0] << 2 | spin[s0 + 1] << 1 | spin[s0 + 2]
    c0 = charge[a0] + charge[b0]
    c1 = charge[a0 + 1] + charge[b0 + 1]
    c2 = charge[a0 + 2] + charge[b0 + 2]
    if not (FLUX[key] or c0 or c1 or c2):
        return                                  # energy 0, and it is the unique minimum
    best, choices = 99, []
    for m in range(8):
        en = (FLUX[key ^ m] + (2 - c0 if m & 4 else c0)
              + (2 - c1 if m & 2 else c1) + (2 - c2 if m & 1 else c2))
        if en < best:
            best, choices = en, [m]
        elif en == best:
            choices.append(m)
    m = choices[0] if len(choices) == 1 else choices[randrange(len(choices))]
    for i in range(3):
        if m & (4 >> i):
            spin[s0 + i] ^= 1
            charge[a0 + i] ^= 1
            charge[b0 + i] ^= 1

# T=0 Glauber over the 8 products of B_f^i on one hexagon; these leave every
# anyon untouched, so only the flux on the six edges matters
def plaq_cool_step():
    pb = pbase[randrange(NP)]
    keys = [spin[b0] << 2 | spin[b0 + 1] << 1 | spin[b0 + 2] for b0 in pb]
    if not (FLUX[keys[0]] or FLUX[keys[1]] or FLUX[keys[2]]
            or FLUX[keys[3]] or FLUX[keys[4]] or FLUX[keys[5]]):
        m = 7 if rnd() < 0.5 else 0             # flux-free: only m = 0 and m = 7 tie at 0
    else:
        best, choices = 99, []
        for mm in range(8):
            en = (FLUX[keys[0] ^ mm] + FLUX[keys[1] ^ mm] + FLUX[keys[2] ^ mm]
                  + FLUX[keys[3] ^ mm] + FLUX[keys[4] ^ mm] + FLUX[keys[5] ^ mm])
            if en < best:
                best, choices = en, [mm]
            elif en == best:
                choices.append(mm)
        m = choices[0] if len(choices) == 1 else choices[randrange(len(choices))]
    if m:
        for b0 in pb:
            for i in range(3):
                if m & (4 >> i):
                    spin[b0 + i] ^= 1

frames = np.empty((FRAMES, (3 * NV + 7) // 8), dtype=np.uint8)
fluxframes = np.empty((FRAMES, NE), dtype=np.uint8)      # 0, or the flux type 1/2/3
counts = np.empty((FRAMES, 4), dtype=np.int32)

slide_acc = 0.0
plaq_acc = 0.0
flux_acc = 0.0
PLAQ_RATE = NP / NE
t0 = time.time()
for t in range(FRAMES):
    q = np.frombuffer(bytes(charge), dtype=np.uint8)
    frames[t] = np.packbits(q)
    fl = np.frombuffer(bytes([FLUXTYPE[spin[b] * 4 + spin[b + 1] * 2 + spin[b + 2]]
                              for b in range(0, 3 * NE, 3)]), dtype=np.uint8)
    fluxframes[t] = fl
    counts[t] = (*q.reshape(NV, 3).sum(axis=0), (fl > 0).sum())
    if t % 10 == 0:
        print("t=%4d  n=%s  %.1f s" % (t, counts[t], time.time() - t0), flush=True)

    for _ in range(NE):
        slide_acc += VELOCITY * NV / NE
        while slide_acc >= 1.0:
            slide_step()
            slide_acc -= 1.0
        edge_cool_step()
        flux_acc += VF * PLAQ_RATE
        while flux_acc >= 1.0:
            flux_slide_step()
            flux_acc -= 1.0
        plaq_acc += PLAQ_RATE
        while plaq_acc >= 1.0:
            plaq_cool_step()
            plaq_acc -= 1.0

np.savez_compressed(OUT, frames=frames, fluxframes=fluxframes, counts=counts, xy=xy,
                    mid=mid, seed_xy=seed_xy, LX=LX, LY=LY, NV=NV, NE=NE, WX=WX, WY=WY,
                    velocity=VELOCITY, vf=VF, seed=SEED)
print("wrote %s  (%d frames, %.1f s)" % (OUT, FRAMES, time.time() - t0))
