// decode_torus.c -- the report's dynamics as an offline decoder on an L x L torus.
//
// Geometry: rotated.c (flat-topped hexagons, e1 = up), W = H = L hexagon columns x
// rows, L even.  Hexagon (c,r) has centre (1.5c, sqrt3 (r + (c&1)/2)).
// Rules (report, commit 8f129d3):
//   anyon slide at a vertex: each e_i on it moves over the unique edge with positive
//     overlap with e_i;
//   flux slide at a face, one random colour i per event: apply B_f^i if at least two of
//     the three -e_i side edges carry type-i flux (two-low rule);
//   edge cool / face cool: zero-T Glauber over the 8 options, ties broken at random.
// One time step = v_a^0 N_v anyon slides + 3 v_f^0 N_f flux slides + N_e edge cools
// + N_f face cools, randomly interleaved (each attempt advances t by 1/total).
//
// Trial: clean state, each X_e^i applied independently with probability p, then the
// dynamics until no anyons remain (or t = tmax).  The X^i chain of each colour is then a
// cycle; its homology is read off from its parity on two noncontractible dual cuts:
//   cut A (winds vertically):   UR and LR edges of the hexagons in column L-1
//   cut B (winds horizontally): UR of (c,0) for even c, LR of (c,0) for odd c
// Success = all six parities even.
//
// usage: decode_torus [-bw] L va vf p ntrials tmax seed
//   -bw turns on the backward-vertex rule (see anyon_slide); without it the dynamics are unchanged.
// one line per trial:  outcome t n_err n_flux_left bits
//   outcome 0 = trivial sector, 1 = nontrivial sector, 2 = timeout (anyons left)
//   bits = 6-bit mask, bit (2i) cut A colour i, bit (2i+1) cut B colour i
//   -q (quiet): print only the failing trials (outcome != 0), each with its index in the run
//   appended, then a summary line "S ntrials nfail sum_t".
// usage: decode_torus test L  -- self-checks of the homology readout
// Replay mode: decode_torus L va vf p ntrials tmax seed trial0 [snapdt snapfile]
//   trial tr = trial0, trial0+1, ... is seeded on its own from (seed, tr), so any one trial
//   can be rerun; the trial index is appended to each output line.  With snapdt > 0 the
//   state is written to snapfile every snapdt time steps (and at the end):
//   header int32 L; per frame: double t, uint8 st[3 L^2], uint8 q[2 L^2].
// Pair mode (deconfined pair + continuous noise): see pair_mode below.
// Steady mode (steady-state densities under continuous noise): see steady_mode below.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static int W, H, NP, NE, NV;
static uint8_t *st, *q;     // edge states (3 bits, colour i in bit i); vertex charges
static long nany;           // number of (vertex, colour) charges

static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3];
    rs[2] ^= t; rs[3] = rotl(rs[3], 45);
    return r;
}
static inline uint32_t randn(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
static inline double unif(void) { return (next() >> 11) * (1.0 / 9007199254740992.0); }
static void seed_rng(uint64_t s) {
    for (int i = 0; i < 4; i++) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rs[i] = z ^ (z >> 31);
    }
}

static inline int hid(int c, int r) { c = (c % W + W) % W; r = (r % H + H) % H; return c * H + r; }
static inline int hc(int h) { return h / H; }
static inline int hr(int h) { return h % H; }
static inline int N_(int h) { return hid(hc(h), hr(h) + 1); }
static inline int S_(int h) { return hid(hc(h), hr(h) - 1); }
static inline int SE_(int h) { int c = hc(h), r = hr(h); return hid(c + 1, r - 1 + (c & 1)); }
static inline int NE_(int h) { int c = hc(h), r = hr(h); return hid(c + 1, r + (c & 1)); }
static inline int NW_(int h) { int c = hc(h), r = hr(h); return hid(c - 1, r + (c & 1)); }
static inline int SW_(int h) { int c = hc(h), r = hr(h); return hid(c - 1, r - 1 + (c & 1)); }

// six edges of hexagon h: T, UR, LR, B, LL, UL
static inline void hex_edges(int h, int e[6]) {
    e[0] = 3 * h; e[1] = 3 * h + 1; e[2] = 3 * h + 2;
    e[3] = 3 * S_(h); e[4] = 3 * SW_(h) + 1; e[5] = 3 * NW_(h) + 2;
}
// -e_i sides, as indices into hex_edges: -e1: B,LL,LR; -e2: UL,T,LL; -e3: UR,T,LR
static const int SIDE[3][3] = {{3, 4, 2}, {5, 0, 4}, {1, 0, 2}};
// vertices: 2h = R(h), 2h+1 = TR(h)
static inline void edge_verts(int e, int v[2]) {
    int h = e / 3, k = e % 3;
    if (k == 0) { v[0] = 2 * NW_(h); v[1] = 2 * h + 1; }
    else if (k == 1) { v[0] = 2 * h + 1; v[1] = 2 * h; }
    else { v[0] = 2 * h; v[1] = 2 * S_(h) + 1; }
}
static inline int fwd_edge(int v, int i) {
    int h = v >> 1;
    if (!(v & 1)) return i == 0 ? 3 * h + 1 : i == 1 ? 3 * SE_(h) : 3 * h + 2;
    return i == 0 ? 3 * N_(h) + 2 : i == 1 ? 3 * h + 1 : 3 * h;
}
static inline int flux(int s) { return s != 0 && s != 7; }
static inline int ftype(int s) {   // colour index + 1 of the odd one out, 0 if none
    switch (s) { case 1: case 6: return 1; case 2: case 5: return 2; case 4: case 3: return 3; }
    return 0;
}
static inline int popc(int x) { return __builtin_popcount(x); }

static inline void flip(int e, int m) {     // apply X_e^i for each colour i in m
    if (!m) return;
    int v[2]; edge_verts(e, v);
    st[e] ^= m;
    nany -= popc(q[v[0]]) + popc(q[v[1]]);
    q[v[0]] ^= m; q[v[1]] ^= m;
    nany += popc(q[v[0]]) + popc(q[v[1]]);
}
static inline void face_flip(int h, int m) {   // B_f: no charges move
    int e[6]; hex_edges(h, e);
    for (int k = 0; k < 6; k++) st[e[k]] ^= m;
}

static void plaq_cool(int h) {
    int e[6], best = 99, nb = 0, cand[8];
    hex_edges(h, e);
    for (int m = 0; m < 8; m++) {
        int E = 0;
        for (int k = 0; k < 6; k++) E += flux(st[e[k]] ^ m);
        if (E < best) { best = E; nb = 0; }
        if (E == best) cand[nb++] = m;
    }
    int m = nb == 1 ? cand[0] : cand[randn(nb)];
    if (m) face_flip(h, m);
}
static void flux_slide(int h, int i) {
    int e[6], cnt = 0;
    hex_edges(h, e);
    for (int j = 0; j < 3; j++) cnt += ftype(st[e[SIDE[i][j]]]) == i + 1;
    if (cnt >= 2) face_flip(h, 1 << i);
}
static void edge_cool(int e) {
    int v[2]; edge_verts(e, v);
    int q0 = q[v[0]], q1 = q[v[1]], s = st[e];
    if (!flux(s) && !q0 && !q1) return;
    int best = 99, nb = 0, cand[8];
    for (int m = 0; m < 8; m++) {
        int E = flux(s ^ m) + popc(q0 ^ m) + popc(q1 ^ m);
        if (E < best) { best = E; nb = 0; }
        if (E == best) cand[nb++] = m;
    }
    flip(e, nb == 1 ? cand[0] : cand[randn(nb)]);
}
// Backward-vertex rule (BW = 1).  A vertex is backward if its three edges carry flux of types
// 1, 2, 3, each type-i edge leaving the vertex with negative overlap with e_i:
//   R vertex (edges 0, 120, 240 deg):   type 1 on 240 = LR(h), type 2 on 120 = UR(h), type 3 on 0 = T(SE)
//   TR vertex (edges 60, 180, 300 deg): type 1 on 300 = UR(h), type 2 on 180 = T(h),  type 3 on 60 = LR(N)
// The face in the +e_i direction is the one not containing the type-i edge:
//   R: +e1 NE(h), +e2 SE(h), +e3 h        TR: +e1 N(h), +e2 NE(h), +e3 h
// A vertex slide at a backward vertex with no anyons applies B^1, B^2, B^3 to those faces.
static int BW = 0;
static int backward(int v, int f[3]) {
    int h = v >> 1, e[3];
    if (!(v & 1)) { e[0] = 3 * h + 2; e[1] = 3 * h + 1; e[2] = 3 * SE_(h); f[0] = NE_(h); f[1] = SE_(h); f[2] = h; }
    else          { e[0] = 3 * h + 1; e[1] = 3 * h;     e[2] = 3 * N_(h) + 2; f[0] = N_(h); f[1] = NE_(h); f[2] = h; }
    for (int i = 0; i < 3; i++) if (ftype(st[e[i]]) != i + 1) return 0;
    return 1;
}
static void face_flip(int h, int m);
static void anyon_slide(int v) {
    int c = q[v], f[3];
    if (BW && !c && backward(v, f)) { for (int i = 0; i < 3; i++) face_flip(f[i], 1 << i); return; }
    for (int i = 0; i < 3; i++) if (c & (1 << i)) flip(fwd_edge(v, i), 1 << i);
}

static int sector(void) {
    int pa = 0, pb = 0;
    for (int r = 0; r < H; r++) { int h = hid(W - 1, r); pa ^= st[3 * h + 1] ^ st[3 * h + 2]; }
    for (int c = 0; c < W; c++) { int h = hid(c, 0); pb ^= st[3 * h + 1 + (c & 1)]; }
    int bits = 0;
    for (int i = 0; i < 3; i++) bits |= ((pa >> i & 1) << (2 * i)) | ((pb >> i & 1) << (2 * i + 1));
    return bits;
}

static void setup(int L) {
    W = H = L; NP = W * H; NE = 3 * NP; NV = 2 * NP;
    st = calloc(NE, 1); q = calloc(NV, 1);
}
static void clear(void) { memset(st, 0, NE); memset(q, 0, NV); nany = 0; }

static int selftest(int L) {
    setup(L); seed_rng(1);
    int ok = 1;
    // walk an e_i anyon forward until it returns: a noncontractible loop
    for (int i = 0; i < 3; i++) {
        clear();
        int v0 = 2 * hid(1, 1) + 1, v = v0, n = 0;
        do { int e = fwd_edge(v, i), vv[2]; edge_verts(e, vv); flip(e, 1 << i); v = vv[0] == v ? vv[1] : vv[0]; n++; }
        while (v != v0 && n < 100 * L);
        printf("e%d walk: %d steps, nany %ld, sector bits %02x\n", i + 1, n, nany, sector());
        ok &= nany == 0 && sector() != 0;
    }
    // random contractible stuff: face flips keep the sector trivial
    clear();
    for (int k = 0; k < 10 * NP; k++) face_flip(randn(NP), 1 + randn(7));
    printf("random B_f: nany %ld bits %02x\n", nany, sector()); ok &= nany == 0 && sector() == 0;
    // a horizontal loop: hexagon row 0 boundary strip -- the top edges of the strip of
    // hexagons in row 0 cross cut A once per... use product of B_f over a full column
    clear();
    for (int r = 0; r < H; r++) face_flip(hid(3, r), 1);   // boundary of a column: two vertical loops
    printf("column of B_f: bits %02x (expect 00)\n", sector()); ok &= sector() == 0;
    // a horizontal loop: the top half of the boundary of the hexagon row 0 strip
    // (edges of row-0 hexagons shared with row-1 hexagons), in colour i
    for (int i = 0; i < 3; i++) {
        clear();
        uint8_t *mark = calloc(NE, 1);
        for (int c = 0; c < W; c++) { int e[6]; hex_edges(hid(c, 1), e); for (int k = 0; k < 6; k++) mark[e[k]] = 1; }
        for (int c = 0; c < W; c++) { int e[6]; hex_edges(hid(c, 0), e); for (int k = 0; k < 6; k++) if (mark[e[k]]) flip(e[k], 1 << i); }
        free(mark);
        printf("horizontal loop colour %d: nany %ld bits %02x (expect %02x)\n", i + 1, nany, sector(), 1 << (2 * i));
        ok &= nany == 0 && sector() == 1 << (2 * i);
    }
    printf(ok ? "selftest OK\n" : "selftest FAILED\n");
    return !ok;
}

// resume va vf bw snapin t0 vertex tmax seed snapdt snapout
//   Load the first frame of snapin with t >= t0, apply the backward move at vertex (if >= 0; it must
//   be backward with no anyons), then run the dynamics (backward rule on if bw = 1) until no
//   anyons remain or tmax more time steps, writing snapshots every snapdt to snapout.
static int resume(int argc, char **argv) {
    if (argc < 12) { fprintf(stderr, "usage: decode_torus resume va vf bw snapin t0 vertex tmax seed snapdt snapout\n"); return 1; }
    double va = atof(argv[2]), vf = atof(argv[3]); BW = atoi(argv[4]);
    FILE *in = fopen(argv[5], "rb"); if (!in) { perror(argv[5]); return 1; }
    double t0 = atof(argv[6]); int vx = atoi(argv[7]); double tmax = atof(argv[8]);
    seed_rng(strtoull(argv[9], 0, 10)); double snapdt = atof(argv[10]);
    int32_t L32; if (fread(&L32, 4, 1, in) != 1) return 1;
    setup(L32);
    double tf = -1;
    while (fread(&tf, 8, 1, in) == 1 && fread(st, 1, NE, in) == (size_t)NE && fread(q, 1, NV, in) == (size_t)NV)
        if (tf >= t0) break;
    fclose(in);
    nany = 0; for (int v = 0; v < NV; v++) nany += popc(q[v]);
    fprintf(stderr, "loaded frame t=%.3f, nany %ld\n", tf, nany);
    FILE *snap = fopen(argv[11], "wb"); fwrite(&L32, 4, 1, snap);
    double t = 0;
    fwrite(&t, 8, 1, snap); fwrite(st, 1, NE, snap); fwrite(q, 1, NV, snap);    // before the move
    if (vx >= 0) {
        int f[3];
        if (q[vx] || !backward(vx, f)) { fprintf(stderr, "vertex %d is not backward with no anyons\n", vx); return 1; }
        for (int i = 0; i < 3; i++) face_flip(f[i], 1 << i);
        fwrite(&t, 8, 1, snap); fwrite(st, 1, NE, snap); fwrite(q, 1, NV, snap);  // right after it
    }
    double R1 = NP, R2 = R1 + NE, R3 = R2 + 3 * vf * NP, Rtot = R3 + va * NV, dt = 1.0 / Rtot, tsnap = snapdt;
    while (nany && t < tmax) {
        double u = unif() * Rtot;
        if (u < R1) plaq_cool(randn(NP));
        else if (u < R2) edge_cool(randn(NE));
        else if (u < R3) flux_slide(randn(NP), randn(3));
        else anyon_slide(randn(NV));
        t += dt;
        if (t >= tsnap) { fwrite(&t, 8, 1, snap); fwrite(st, 1, NE, snap); fwrite(q, 1, NV, snap); tsnap += snapdt; }
    }
    fwrite(&t, 8, 1, snap); fwrite(st, 1, NE, snap); fwrite(q, 1, NV, snap);
    fclose(snap);
    int nfl = 0; for (int e = 0; e < NE; e++) nfl += flux(st[e]);
    printf("%d %.3f %d %02x\n", nany ? 2 : sector() ? 1 : 0, t, nfl, sector());
    return 0;
}


// pair [-bw] L va vf ell gamma ton ntrials tmax seed
//   Deconfined-pair removal with continuous noise.  Seed two composite e1e2e3 anyons joined by an
//   all-colour string of ell two-edge units perpendicular to e1 (armchair, endpoints 1.5 ell apart;
//   edges alternate 0 deg and +-60 deg), centred on the torus.  Then run the dynamics with every
//   X_e^i also applied at rate gamma (per edge per colour per time step) for 0 <= t < ton, then with
//   no noise until no anyons remain (or t = tmax).  Success = trivial sector (the seed string does
//   not cross either cut).  ell = 0 gives the noise-only control.
//   one line per trial: outcome t_end n_noise nflux_left bits t_clear
//   (t_clear: first time all anyons were gone, -1 if never before ton; with noise this can be
//   a moment between noise events, so it is an upper bound on the pair's removal time only when
//   gamma = 0).
static int pair_mode(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[2], "-bw")) { BW = 1; argv++; argc--; }
    if (argc < 11) { fprintf(stderr, "usage: decode_torus pair [-bw] L va vf ell gamma ton ntrials tmax seed\n"); return 1; }
    int L = atoi(argv[2]); double va = atof(argv[3]), vf = atof(argv[4]);
    int ell = atoi(argv[5]); double gam = atof(argv[6]), ton = atof(argv[7]);
    int ntr = atoi(argv[8]); double tmax = atof(argv[9]);
    seed_rng(strtoull(argv[10], 0, 10));
    if (L % 2 || ell > L - 4) { fprintf(stderr, "need L even and ell <= L - 4\n"); return 1; }
    setup(L);
    double R1 = NP, R2 = R1 + NE, R3 = R2 + 3 * vf * NP, R4 = R3 + va * NV;
    for (int tr = 0; tr < ntr; tr++) {
        clear();
        int h = hid((L - ell) / 2, L / 2);           // start at R(h); R vertex has T(SE(h)) at 0 deg
        for (int k = 0; k < ell; k++) {
            int h1 = SE_(h); flip(3 * h1, 7);         // 0 deg: R(h) -> TR(h1)
            if (k % 2 == 0) { h = N_(h1); flip(3 * h + 2, 7); }   // 60 deg: TR(h1) -> R(N(h1)) via LR(N(h1))
            else { h = h1; flip(3 * h + 1, 7); }                 // 300 deg: TR(h1) -> R(h1) via UR(h1)
        }
        double t = 0, tclear = ell ? -1 : 0; long nn = 0;
        while (t < tmax) {
            int noisy = t < ton;
            if (!noisy && !nany) break;
            double Rtot = R4 + (noisy ? 3 * gam * NE : 0), u = unif() * Rtot;
            if (u < R1) plaq_cool(randn(NP));
            else if (u < R2) edge_cool(randn(NE));
            else if (u < R3) flux_slide(randn(NP), randn(3));
            else if (u < R4) anyon_slide(randn(NV));
            else { flip(randn(NE), 1 << randn(3)); nn++; }
            t += 1.0 / Rtot;
            if (tclear < 0 && !nany) tclear = t;
        }
        int nfl = 0; for (int e = 0; e < NE; e++) nfl += flux(st[e]);
        int bits = sector();
        printf("%d %.3f %ld %d %02x %.3f\n", nany ? 2 : bits ? 1 : 0, t, nn, nfl, bits, tclear);
    }
    return 0;
}

// steady [-bw] L va vf gamma tburn tmeas dts seed [toff]
//   Steady state under continuous noise.  Clean start, then the dynamics with every X_e^i also applied
//   at rate gamma (per edge per colour per time step, Poisson events interleaved as in pair mode).
//   Every dts time steps after tburn, until tburn + tmeas, print one line
//     t  rho_a  rho_f  n1 n2 n3  f1 f2 f3
//   rho_a = anyon charges (all colours) per vertex, rho_f = fraction of edges carrying flux,
//   n_i = number of e_i charges, f_i = number of type-i flux edges.
//   Optional toff: the noise is switched off at t = toff (to test whether a state survives without noise).
static int steady_mode(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[2], "-bw")) { BW = 1; argv++; argc--; }
    if (argc < 10) { fprintf(stderr, "usage: decode_torus steady [-bw] L va vf gamma tburn tmeas dts seed\n"); return 1; }
    int L = atoi(argv[2]); double va = atof(argv[3]), vf = atof(argv[4]), gam = atof(argv[5]);
    double tburn = atof(argv[6]), tmeas = atof(argv[7]), dts = atof(argv[8]);
    seed_rng(strtoull(argv[9], 0, 10));
    double toff = argc > 10 ? atof(argv[10]) : 1e300;
    if (L % 2) { fprintf(stderr, "L must be even\n"); return 1; }
    setup(L); clear();
    double R1 = NP, R2 = R1 + NE, R3 = R2 + 3 * vf * NP, R4 = R3 + va * NV;
    double t = 0, tnext = tburn, tend = tburn + tmeas;
    while (t < tend) {
        double Rtot = R4 + (t < toff ? 3 * gam * NE : 0), dt = 1.0 / Rtot, u = unif() * Rtot;
        if (u < R1) plaq_cool(randn(NP));
        else if (u < R2) edge_cool(randn(NE));
        else if (u < R3) flux_slide(randn(NP), randn(3));
        else if (u < R4) anyon_slide(randn(NV));
        else flip(randn(NE), 1 << randn(3));
        t += dt;
        if (t >= tnext) {
            long n[3] = {0, 0, 0}, f[3] = {0, 0, 0}, nfl = 0;
            for (int v = 0; v < NV; v++) for (int i = 0; i < 3; i++) n[i] += q[v] >> i & 1;
            for (int e = 0; e < NE; e++) { int k = ftype(st[e]); if (k) { f[k - 1]++; nfl++; } }
            printf("%.2f %.6g %.6g %ld %ld %ld %ld %ld %ld\n", t, (double)nany / NV, (double)nfl / NE,
                   n[0], n[1], n[2], f[0], f[1], f[2]);
            tnext += dts;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "test")) return selftest(atoi(argv[2]));
    if (argc >= 2 && !strcmp(argv[1], "steady")) return steady_mode(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "resume")) return resume(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "pair")) return pair_mode(argc, argv);
    int QUIET = 0;
    for (int k = 0; k < 2; k++) {
        if (argc >= 2 && !strcmp(argv[1], "-bw")) { BW = 1; argv++; argc--; }
        if (argc >= 2 && !strcmp(argv[1], "-q")) { QUIET = 1; argv++; argc--; }
    }
    if (argc < 8) { fprintf(stderr, "usage: decode_torus L va vf p ntrials tmax seed\n"); return 1; }
    int L = atoi(argv[1]);
    double va = atof(argv[2]), vf = atof(argv[3]), p = atof(argv[4]);
    int ntr = atoi(argv[5]); double tmax = atof(argv[6]);
    seed_rng(strtoull(argv[7], 0, 10));
    if (L % 2) { fprintf(stderr, "L must be even\n"); return 1; }
    long trial0 = argc > 8 ? atol(argv[8]) : -1;
    double snapdt = argc > 10 ? atof(argv[9]) : 0;
    FILE *snap = snapdt > 0 ? fopen(argv[10], "wb") : NULL;
    uint64_t seed0 = strtoull(argv[7], 0, 10);
    setup(L);
    if (snap) { int32_t L32 = L; fwrite(&L32, 4, 1, snap); }
    double R1 = NP, R2 = R1 + NE, R3 = R2 + 3 * vf * NP, Rtot = R3 + va * NV, dt = 1.0 / Rtot;
    long nfail = 0; double tsum = 0;
    for (int tr = 0; tr < ntr; tr++) {
        clear();
        if (trial0 >= 0) seed_rng(seed0 * 0x9E3779B97F4A7C15ULL + (uint64_t)(trial0 + tr) * 0xD1B54A32D192ED03ULL);
        int nerr = 0;
        for (int e = 0; e < NE; e++) for (int i = 0; i < 3; i++) if (unif() < p) { flip(e, 1 << i); nerr++; }
        double t = 0, tsnap = 0;
        while (nany && t < tmax) {
            if (snap && t >= tsnap) { fwrite(&t, 8, 1, snap); fwrite(st, 1, NE, snap); fwrite(q, 1, NV, snap); tsnap += snapdt; }
            double u = unif() * Rtot;
            if (u < R1) plaq_cool(randn(NP));
            else if (u < R2) edge_cool(randn(NE));
            else if (u < R3) flux_slide(randn(NP), randn(3));
            else anyon_slide(randn(NV));
            t += dt;
        }
        int nfl = 0; for (int e = 0; e < NE; e++) nfl += flux(st[e]);
        int bits = sector();
        if (snap) { fwrite(&t, 8, 1, snap); fwrite(st, 1, NE, snap); fwrite(q, 1, NV, snap); }
        int out = nany ? 2 : bits ? 1 : 0;
        nfail += out != 0; tsum += t;
        if (QUIET && !out) continue;
        printf("%d %.3f %d %d %02x", out, t, nerr, nfl, bits);
        if (trial0 >= 0 || QUIET) printf(" %ld", trial0 >= 0 ? trial0 + tr : (long)tr);
        printf("\n");
    }
    if (QUIET) printf("S %d %ld %.3f\n", ntr, nfail, tsum);
    if (snap) fclose(snap);
    return 0;
}
