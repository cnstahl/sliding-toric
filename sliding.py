# Sliding toric codes: three coupled toric codes on a honeycomb lattice, in the
# Z basis.  spin[edge][colour] = +-1, an e_i anyon sits where q_v^i = prod_e s_e^i
# is -1, and an edge carries flux when its three colours do not all agree.
# Dynamics of the report: slide / edge-cool / plaquette-cool, all interleaved.

import random

LX, LY = 12, 12           # unit cells
VELOCITY = 1.0            # v: slide steps per edge-cool step
INIT_FLIP = 0.1           # prob. a spin starts at -1; sets the initial anyon density
STEPS = 40
PRINT_EVERY = 2
SEED = 1

random.seed(SEED)
NC = LX * LY
NE = 3 * NC
NV = 2 * NC
NP = NC
FLUX = [0, 1, 1, 1, 1, 1, 1, 0]   # sum_i F_e^i over the 8 states of an edge

def cell(x, y):
    return (x % LX) * LY + (y % LY)

OFF = ((0, 0), (1, -1), (0, -1))   # bond b runs from the A vertex along e_b
sb, ea, eb, bt = [0] * NE, [0] * NE, [0] * NE, [0] * NE
for x in range(LX):
    for y in range(LY):
        c = cell(x, y)
        for b, (dx, dy) in enumerate(OFF):
            e = 3 * c + b
            sb[e], bt[e] = 3 * e, b
            ea[e], eb[e] = 6 * c, 3 * (2 * cell(x + dx, y + dy) + 1)

pbase = []
for x in range(LX):
    for y in range(LY):
        pbase.append(tuple(3 * e for e in (
            3 * cell(x, y) + 0, 3 * cell(x, y) + 1,
            3 * cell(x, y + 1) + 2, 3 * cell(x, y + 1) + 1,
            3 * cell(x + 1, y) + 0, 3 * cell(x + 1, y) + 2)))

spin = [1 if random.random() < INIT_FLIP else 0 for _ in range(3 * NE)]
charge = [0] * (3 * NV)
for e in range(NE):
    for i in range(3):
        if spin[3 * e + i]:
            charge[ea[e] + i] ^= 1
            charge[eb[e] + i] ^= 1

drift = [0.0, 0.0, 0.0]   # displacement along e_i from slide moves that did not annihilate
randrange = random.randrange
rnd = random.random

# apply X_e^i wherever the vertex upstream of e in the -e_i direction holds an e_i
def slide_step():
    e = randrange(NE)
    b, a0, b0, s0 = bt[e], ea[e], eb[e], sb[e]
    for i in range(3):
        up, down = (a0, b0) if b == i else (b0, a0)
        if charge[up + i]:
            if not charge[down + i]:
                drift[i] += 1.0 if b == i else 0.5
            spin[s0 + i] ^= 1
            charge[a0 + i] ^= 1
            charge[b0 + i] ^= 1

# T=0 Glauber over the 8 states of one edge: its flux plus the anyons at its two vertices
def edge_cool_step():
    e = randrange(NE)
    s0, a0, b0 = sb[e], ea[e], eb[e]
    key = spin[s0] << 2 | spin[s0 + 1] << 1 | spin[s0 + 2]
    c0 = charge[a0] + charge[b0]
    c1 = charge[a0 + 1] + charge[b0 + 1]
    c2 = charge[a0 + 2] + charge[b0 + 2]
    if not (FLUX[key] or c0 or c1 or c2):
        return
    best, choices = 99, []
    for m in range(8):
        en = (FLUX[key ^ m] + (2 - c0 if m & 4 else c0)
              + (2 - c1 if m & 2 else c1) + (2 - c2 if m & 1 else c2))
        if en < best:
            best, choices = en, [m]
        elif en == best:
            choices.append(m)
    m = choices[randrange(len(choices))]
    for i in range(3):
        if m & (4 >> i):
            spin[s0 + i] ^= 1
            charge[a0 + i] ^= 1
            charge[b0 + i] ^= 1

# T=0 Glauber over the 8 products of B_f^i on one hexagon; anyons are untouched
def plaq_cool_step():
    pb = pbase[randrange(NP)]
    keys = [spin[b0] << 2 | spin[b0 + 1] << 1 | spin[b0 + 2] for b0 in pb]
    if not any(FLUX[k] for k in keys):
        m = 7 if rnd() < 0.5 else 0
    else:
        best, choices = 99, []
        for mm in range(8):
            en = sum(FLUX[k ^ mm] for k in keys)
            if en < best:
                best, choices = en, [mm]
            elif en == best:
                choices.append(mm)
        m = choices[randrange(len(choices))]
    if m:
        for b0 in pb:
            for i in range(3):
                if m & (4 >> i):
                    spin[b0 + i] ^= 1

def observables():
    n, ncomp = [0, 0, 0], 0
    for v in range(0, 3 * NV, 3):
        a, b, c = charge[v], charge[v + 1], charge[v + 2]
        n[0] += a
        n[1] += b
        n[2] += c
        ncomp += a & b & c
    f = sum(FLUX[spin[b] << 2 | spin[b + 1] << 1 | spin[b + 2]] for b in range(0, 3 * NE, 3))
    return n, ncomp, f

print("# honeycomb %dx%d: %d vertices, %d edges, %d plaquettes" % (LX, LY, NV, NE, NP))
print("# velocity %.2f, interleaved slide / edge-cool / plaquette-cool" % VELOCITY)
print("#%5s %7s %7s %7s %7s %7s %7s %7s %7s"
      % ("t", "n1", "n2", "n3", "n123", "flux", "v1", "v2", "v3"))

slide_acc = plaq_acc = 0.0
PLAQ_RATE = NP / NE
last, nsum = list(drift), [0.0, 0.0, 0.0]
for t in range(STEPS + 1):
    n, ncomp, f = observables()
    for i in range(3):
        nsum[i] += n[i]
    if t % PRINT_EVERY == 0:
        v = [(drift[i] - last[i]) / nsum[i] if nsum[i] else 0.0 for i in range(3)]
        print(" %5d %7d %7d %7d %7d %7d %7.3f %7.3f %7.3f" % (t, n[0], n[1], n[2], ncomp, f, *v))
        last, nsum = list(drift), [0.0, 0.0, 0.0]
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
