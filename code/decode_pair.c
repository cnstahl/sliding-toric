// Decoding trials for the sliding dynamics on an L x L torus: seed two composite
// e1e2e3 anyons joined by a string of SEP two-edge units perpendicular to e1, run
// slide / edge-cool / plaquette-cool (/ flux-slide) interleaved, and stop when the last
// anyon is gone.
// Geometry as in decode_pair_plane.c (report e62359a: horizontal edges, e1 up, which is
// +x in cell coordinates).  Anyon-slide: per edge-cool step, (2/3) v slide steps
// (v N_v per N_e), each picking a vertex and moving every anyon e_i on it over the unique
// edge with positive overlap with e_i (A: bond (i+1)%3, B: bond (i+2)%3).  Flux-slide:
// vf N_p per N_e, B_f^i if all three -e_i side edges carry type-i flux.  The seed is the
// armchair string of decode_pair_plane.c (vertical in cell coordinates, 1.5 SEP long).
// -DUNROTATED: previous geometry (zigzag seed along a row, e_i along bond i, random B
// edge, no flux slide); -DEDGE_SLIDE (implies UNROTATED) the rules before that.
//
// Outcome of a trial:
//   success  all anyons gone and every colour's error chain is homologically trivial
//   wrap     all anyons gone but some colour's chain winds the torus (logical error)
//   timeout  anyons still present after TMAX time steps
// The homology of colour i is read off as the parity of flipped spins of colour i
// on two non-contractible cuts that the seeded string does not cross.  Plaquette
// moves flip a hexagon boundary, which crosses each cut an even number of times.
//
// usage: decode_pair L v sep ntrials tmax seed [vf]
// prints one line per trial: outcome(0/1/2) time n_anyons_max flux_at_end

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#ifdef EDGE_SLIDE
#define UNROTATED
#endif

static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3];
    rs[2] ^= t; rs[3] = rotl(rs[3], 45);
    return r;
}
static inline uint32_t randn(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
static void seed_rng(uint64_t s) {
    for (int i = 0; i < 4; i++) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rs[i] = z ^ (z >> 31);
    }
}

static int LX, LY, NC, NE, NV, NP;
static int *ea, *eb, *bt, *pb;      // ea/eb: vertex index of the A/B end
static int *ve;                     // ve[3w+b]: the bond-b edge at vertex w
static uint8_t *spin, *charge;      // spin[3e+i], charge[3v+i]
static uint8_t *cutx, *cuty;        // edge lies on the x / y cut
static long nany;                   // total anyon count, all colours
static const int FLUX[8] = {0, 1, 1, 1, 1, 1, 1, 0};

static int cell(int x, int y) { return ((x % LX + LX) % LX) * LY + ((y % LY + LY) % LY); }

static inline void flip(int e, int i) {
    spin[3 * e + i] ^= 1;
    int a = 3 * ea[e] + i, b = 3 * eb[e] + i;
    nany += charge[a] ? -1 : 1; charge[a] ^= 1;
    nany += charge[b] ? -1 : 1; charge[b] ^= 1;
}

static void slide_step(void) {
    int e = randn(NE), b = bt[e];
    for (int i = 0; i < 3; i++)
        if (charge[3 * (b == i ? ea[e] : eb[e]) + i]) flip(e, i);
}

static void vertex_slide_step(void) {
    int w = randn(NV), q[3];
    for (int i = 0; i < 3; i++) q[i] = charge[3 * w + i];
    for (int i = 0; i < 3; i++) {
        if (!q[i]) continue;
#ifdef UNROTATED
        int b = (w & 1) ? (i + 1 + randn(2)) % 3 : i;   // A: the e_i edge; B: a bond other than i
#else
        int b = (w & 1) ? (i + 2) % 3 : (i + 1) % 3;    // the unique edge with positive overlap
#endif
        flip(ve[3 * w + b], i);
    }
}

static void edge_cool_step(void) {
    int e = randn(NE), s = 3 * e, a = 3 * ea[e], b = 3 * eb[e];
    int key = spin[s] << 2 | spin[s + 1] << 1 | spin[s + 2];
    int c0 = charge[a] + charge[b], c1 = charge[a + 1] + charge[b + 1], c2 = charge[a + 2] + charge[b + 2];
    if (!(FLUX[key] | c0 | c1 | c2)) return;
    int best = 99, ch[8], nch = 0;
    for (int m = 0; m < 8; m++) {
        int en = FLUX[key ^ m] + (m & 4 ? 2 - c0 : c0) + (m & 2 ? 2 - c1 : c1) + (m & 1 ? 2 - c2 : c2);
        if (en < best) { best = en; nch = 0; }
        if (en == best) ch[nch++] = m;
    }
    int m = nch == 1 ? ch[0] : ch[randn(nch)];
    for (int i = 0; i < 3; i++) if (m & (4 >> i)) flip(e, i);
}

static void plaq_cool_step(void) {
    int *p = pb + 6 * randn(NP), keys[6], any = 0, m;
    for (int k = 0; k < 6; k++) {
        int s = 3 * p[k];
        keys[k] = spin[s] << 2 | spin[s + 1] << 1 | spin[s + 2];
        any |= FLUX[keys[k]];
    }
    if (!any) m = (next() >> 63) ? 7 : 0;
    else {
        int best = 99, ch[8], nch = 0;
        for (int mm = 0; mm < 8; mm++) {
            int en = 0;
            for (int k = 0; k < 6; k++) en += FLUX[keys[k] ^ mm];
            if (en < best) { best = en; nch = 0; }
            if (en == best) ch[nch++] = mm;
        }
        m = nch == 1 ? ch[0] : ch[randn(nch)];
    }
    if (m)
        for (int k = 0; k < 6; k++)
            for (int i = 0; i < 3; i++)
                if (m & (4 >> i)) spin[3 * p[k] + i] ^= 1;   // plaquette moves never touch charge
}

static const int FLUXTYPE[8] = {0, 3, 2, 1, 1, 2, 3, 0};
static void flux_slide_step(void) {   // -e_i sides in pb order: e1 {0,1,2}, e2 {2,3,4}, e3 {1,4,5}
    static const int SIDE[3][3] = {{0, 1, 2}, {2, 3, 4}, {1, 4, 5}};
    int *p = pb + 6 * randn(NP), keys[6], m = 0;
    for (int k = 0; k < 6; k++) { int s = 3 * p[k]; keys[k] = spin[s] << 2 | spin[s + 1] << 1 | spin[s + 2]; }
    for (int i = 0; i < 3; i++)
        if (FLUXTYPE[keys[SIDE[i][0]]] == i + 1 && FLUXTYPE[keys[SIDE[i][1]]] == i + 1
            && FLUXTYPE[keys[SIDE[i][2]]] == i + 1) m |= 4 >> i;
    if (m)
        for (int k = 0; k < 6; k++)
            for (int i = 0; i < 3; i++)
                if (m & (4 >> i)) spin[3 * p[k] + i] ^= 1;
}

static int nflux(void) {
    int f = 0;
    for (int e = 0; e < NE; e++) f += FLUX[spin[3 * e] << 2 | spin[3 * e + 1] << 1 | spin[3 * e + 2]];
    return f;
}

static int wound(void) {
    for (int i = 0; i < 3; i++) {
        int px = 0, py = 0;
        for (int e = 0; e < NE; e++) {
            if (cutx[e]) px ^= spin[3 * e + i];
            if (cuty[e]) py ^= spin[3 * e + i];
        }
        if (px || py) return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s L v sep ntrials tmax seed\n", argv[0]); return 1; }
    LX = LY = atoi(argv[1]);
    double v = atof(argv[2]);
    int sep = atoi(argv[3]), ntr = atoi(argv[4]);
    double tmax = atof(argv[5]);
    seed_rng(strtoull(argv[6], 0, 10));
    double vf = argc > 7 ? atof(argv[7]) : 0;
    NC = LX * LY; NE = 3 * NC; NV = 2 * NC; NP = NC;
    ea = malloc(NE * sizeof(int)); eb = malloc(NE * sizeof(int)); bt = malloc(NE * sizeof(int));
    pb = malloc(6 * NP * sizeof(int));
    ve = malloc(3 * NV * sizeof(int));
    spin = malloc(3 * NE); charge = malloc(3 * NV); cutx = calloc(NE, 1); cuty = calloc(NE, 1);
    static const int OFF[3][2] = {{0, 0}, {1, -1}, {0, -1}};
    for (int x = 0; x < LX; x++)
        for (int y = 0; y < LY; y++) {
            int c = cell(x, y);
            for (int b = 0; b < 3; b++) {
                int e = 3 * c + b;
                bt[e] = b; ea[e] = 2 * c; eb[e] = 2 * cell(x + OFF[b][0], y + OFF[b][1]) + 1;
                ve[3 * ea[e] + b] = e; ve[3 * eb[e] + b] = e;
                // only b=1 changes the cell column, only b=1,2 change the row
                if (b == 1 && x == LX - 1) cutx[e] = 1;
                if (b != 0 && y == 0) cuty[e] = 1;
            }
            int *p = pb + 6 * c;
            p[0] = 3 * cell(x, y) + 0; p[1] = 3 * cell(x, y) + 1; p[2] = 3 * cell(x, y + 1) + 2;
            p[3] = 3 * cell(x, y + 1) + 1; p[4] = 3 * cell(x + 1, y) + 0; p[5] = 3 * cell(x + 1, y) + 2;
        }
    if (sep < 1 || sep > LX - 4) { fprintf(stderr, "sep out of range\n"); return 1; }
    double plaq_rate = (double)NP / NE, fsacc = 0;
    for (int tr = 0; tr < ntr; tr++) {
        memset(spin, 0, 3 * NE); memset(charge, 0, 3 * NV); nany = 0;
#ifdef UNROTATED
        int x0 = LX / 2 - sep / 2, y0 = LY / 2;
        for (int k = 0; k < sep; k++) {
            int e1 = 3 * cell(x0 + k, y0) + 1, e2 = 3 * cell(x0 + k + 1, y0) + 2;
            for (int i = 0; i < 3; i++) { flip(e1, i); flip(e2, i); }
        }
#else
        int x0 = LX / 2 + sep / 4, y0 = LY / 2 - sep / 2;   // armchair, as in decode_pair_plane
        for (int j = 0; j < sep; j++) {
            int xj = x0 - j / 2, yj = y0 + j;
            int e1 = 3 * cell(xj, yj) + 0;
            int e2 = j % 2 == 0 ? 3 * cell(xj, yj + 1) + 2 : 3 * cell(xj - 1, yj + 1) + 1;
            for (int i = 0; i < 3; i++) { flip(e1, i); flip(e2, i); }
        }
#endif
        if (wound()) { fprintf(stderr, "seed string crosses a cut\n"); return 1; }
        double sacc = 0, pacc = 0;
        long micro = 0, maxmicro = (long)(tmax * NE), nmax = nany;
        while (nany && micro < maxmicro) {
#ifdef EDGE_SLIDE
            sacc += v;
            while (sacc >= 1.0) { slide_step(); sacc -= 1.0; }
#else
            sacc += v * NV / NE;
            while (sacc >= 1.0) { vertex_slide_step(); sacc -= 1.0; }
#endif
            edge_cool_step();
#ifndef UNROTATED
            fsacc += vf * plaq_rate;
            while (fsacc >= 1.0) { flux_slide_step(); fsacc -= 1.0; }
#endif
            pacc += plaq_rate;
            while (pacc >= 1.0) { plaq_cool_step(); pacc -= 1.0; }
            micro++;
            if (nany > nmax) nmax = nany;
        }
        int out = nany ? 2 : wound();
        printf("%d %.4f %ld %d\n", out, (double)micro / NE, nmax, nflux());
    }
    return 0;
}
