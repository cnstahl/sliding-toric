# Seed two composite e1e2e3 anyons 12 bond lengths apart in the middle of a big
# honeycomb and run the dynamics of the report: slide / edge-cool / plaquette-cool,
# all interleaved, v slide steps per edge-cool step.  Dumps the charge and flux
# configuration once per time step; fig_composite_pair_movie.py makes the mp4.

import random
import time
import numpy as np

LX, LY = 200, 200         # unit cells, so N_e = 3 L^2 edges and N_p = L^2 plaquettes
VELOCITY = 1.0            # v: slide steps per edge-cool step
SEP = 7                   # pair separation in a1 steps; 7*sqrt(3) = 12.12 bond lengths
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

OFF = ((0, 0), (1, -1), (0, -1))   # bond b runs from the A vertex along e_b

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

pbase = []         # the six spin bases of each hexagon
for x in range(LX):
    for y in range(LY):
        pbase.append(tuple(3 * e for e in (
            3 * cell(x, y) + 0, 3 * cell(x, y) + 1,
            3 * cell(x, y + 1) + 2, 3 * cell(x, y + 1) + 1,
            3 * cell(x + 1, y) + 0, 3 * cell(x + 1, y) + 2)))

# vertex positions, wrapped into the LX*sqrt3 by LY*1.5 rectangle
xy = np.empty((NV, 2), dtype=np.float32)
for x in range(LX):
    for y in range(LY):
        c = cell(x, y)
        px, py = ROOT3 * x + 0.5 * ROOT3 * y, 1.5 * y
        xy[2 * c] = (px % (ROOT3 * LX), py)
        xy[2 * c + 1] = (px % (ROOT3 * LX), py + 1.0)

# edge midpoints, for drawing the flux
mid = np.empty((NE, 2), dtype=np.float32)
for e in range(NE):
    va, vb = ends[e]
    dx = xy[vb, 0] - xy[va, 0]
    if abs(dx) > 0.5 * ROOT3 * LX:
        dx -= ROOT3 * LX * np.sign(dx)
    dy = xy[vb, 1] - xy[va, 1]
    if abs(dy) > 0.75 * LY:
        dy -= 1.5 * LY * np.sign(dy)
    mid[e] = (xy[va, 0] + 0.5 * dx) % (ROOT3 * LX), (xy[va, 1] + 0.5 * dy) % (1.5 * LY)

spin = [0] * (3 * NE)
charge = [0] * (3 * NV)

# a string with all three colours flipped carries no flux and leaves one
# e1e2e3 composite at each end
x0, y0 = LX // 2 - SEP // 2, LY // 2
path = []
for k in range(SEP):
    path.append(3 * cell(x0 + k, y0) + 1)
    path.append(3 * cell(x0 + k + 1, y0) + 2)
for e in path:
    for i in range(3):
        spin[3 * e + i] ^= 1
        charge[ea[e] + i] ^= 1
        charge[eb[e] + i] ^= 1
seed_xy = np.array([xy[2 * cell(x0, y0)], xy[2 * cell(x0 + SEP, y0)]], dtype=np.float32)

randrange = random.randrange
rnd = random.random

# apply X_e^i wherever the vertex upstream of e in the -e_i direction holds an e_i.
# On a type-b edge that upstream vertex is the A end for colour b and the B end
# for the other two, since e_b . e_i is 1 or -1/2 and never zero.
def slide_step():
    e = randrange(NE)
    b, a0, b0, s0 = bt[e], ea[e], eb[e], sb[e]
    for i in range(3):
        if charge[(a0 if b == i else b0) + i]:
            spin[s0 + i] ^= 1
            charge[a0 + i] ^= 1
            charge[b0 + i] ^= 1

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
        slide_acc += VELOCITY
        while slide_acc >= 1.0:
            slide_step()
            slide_acc -= 1.0
        edge_cool_step()
        plaq_acc += PLAQ_RATE
        while plaq_acc >= 1.0:
            plaq_cool_step()
            plaq_acc -= 1.0

np.savez_compressed(OUT, frames=frames, fluxframes=fluxframes, counts=counts, xy=xy,
                    mid=mid, seed_xy=seed_xy, LX=LX, LY=LY, NV=NV, NE=NE,
                    velocity=VELOCITY, seed=SEED)
print("wrote %s  (%d frames, %.1f s)" % (OUT, FRAMES, time.time() - t0))
