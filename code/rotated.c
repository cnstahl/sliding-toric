// rotated.c -- three coupled toric codes on a honeycomb with horizontal edges
// (flat-topped hexagons), as in Report e62359a.  Full 3-colour model: 3-bit
// edge states, zero-T Glauber edge cooling (8 states), zero-T Glauber plaquette
// cooling (8 B_f options), anyon slide (unique positive-overlap edge), flux slide.
//
// Torus of W columns (even) x H rows of hexagons.  Hexagon (c,r) has centre
// (1.5c, sqrt3 (r + (c&1)/2)), edge length 1.
//
// One sweep = v_a Nv anyon slides + v_f Np flux slides + Ne edge cools + Np plaq
// cools, randomly interleaved (each attempt advances t by 1/total).
//
// Flux-slide rule:  RULE=3 -> flip B_f^i if all three -e_i side edges carry
// type-i flux (the report);  RULE=2 -> if at least two of them do.
//
// Modes:
//   rotated string W H vf rule tmax seed    : one noncontractible type-1 string
//        (perpendicular to e1), random zero-tilt directed initial shape.
//        prints "t mean_height flux_edges_per_column" (height in edge lengths) every sweep.
//   rotated anyon  W H va vf L tmax seed    : e1 pair joined by a straight
//        L-edge string along e1; prints "t y_top" every 0.5 sweep.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static int W, H, NP, NE, NV;
static uint8_t *st;          // edge states, 3*h + k, k: 0=T 1=UR 2=LR
static const double S3 = 1.7320508075688772;

static uint64_t rs;
static inline uint64_t rng(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static inline double unif(void) { return (rng() >> 11) * (1.0 / 9007199254740992.0); }
static inline int randn(int n) { return (int)(unif() * n); }

static inline int hid(int c, int r) { c = (c % W + W) % W; r = (r % H + H) % H; return c * H + r; }
static inline int hc(int h) { return h / H; }
static inline int hr(int h) { return h % H; }
static inline int N_(int h) { return hid(hc(h), hr(h) + 1); }
static inline int S_(int h) { return hid(hc(h), hr(h) - 1); }
static inline int NE_(int h) { int c = hc(h), r = hr(h); return hid(c + 1, r + (c & 1)); }
static inline int SE_(int h) { int c = hc(h), r = hr(h); return hid(c + 1, r - 1 + (c & 1)); }
static inline int NW_(int h) { int c = hc(h), r = hr(h); return hid(c - 1, r + (c & 1)); }
static inline int SW_(int h) { int c = hc(h), r = hr(h); return hid(c - 1, r - 1 + (c & 1)); }

// six edges of hexagon h: T, UR, LR, B, LL, UL (midpoint angles 90,30,330,270,210,150)
static void hex_edges(int h, int e[6]) {
    e[0] = 3 * h; e[1] = 3 * h + 1; e[2] = 3 * h + 2;
    e[3] = 3 * S_(h); e[4] = 3 * SW_(h) + 1; e[5] = 3 * NW_(h) + 2;
}
// -e_i sides, as indices into hex_edges: -e1 (270): B,LL,LR; -e2 (150): UL,T,LL; -e3 (30): UR,T,LR
static const int SIDE[3][3] = {{3, 4, 2}, {5, 0, 4}, {1, 0, 2}};

// vertices: 2h = R(h) (angle 0), 2h+1 = TR(h) (angle 60)
static void vert_edges(int v, int e[3]) {
    int h = v >> 1;
    if (!(v & 1)) { e[0] = 3 * h + 1; e[1] = 3 * h + 2; e[2] = 3 * SE_(h); }
    else          { e[0] = 3 * h;     e[1] = 3 * h + 1; e[2] = 3 * N_(h) + 2; }
}
static void edge_verts(int e, int v[2]) {
    int h = e / 3, k = e % 3;
    if (k == 0) { v[0] = 2 * NW_(h); v[1] = 2 * h + 1; }
    else if (k == 1) { v[0] = 2 * h + 1; v[1] = 2 * h; }
    else { v[0] = 2 * h; v[1] = 2 * S_(h) + 1; }
}
// edge carrying e_i anyon forward from vertex v (unique positive overlap with e_i)
//  R:  e1 -> UR(h) (120deg), e2 -> T(SE) (0deg), e3 -> LR(h) (240deg)
//  TR: e1 -> LR(N) (60deg),  e2 -> UR(h) (300deg), e3 -> T(h) (180deg)
static int fwd_edge(int v, int i) {
    int h = v >> 1;
    if (!(v & 1)) return i == 0 ? 3 * h + 1 : i == 1 ? 3 * SE_(h) : 3 * h + 2;
    return i == 0 ? 3 * N_(h) + 2 : i == 1 ? 3 * h + 1 : 3 * h;
}
static inline int anyq(int v) { int e[3]; vert_edges(v, e); return st[e[0]] ^ st[e[1]] ^ st[e[2]]; }
static inline int flux(int s) { return s != 0 && s != 7; }
static inline int ftype(int s) { // 0 none, else colour index+1 that is the odd one out
    switch (s) { case 1: case 6: return 1; case 2: case 5: return 2; case 4: case 3: return 3; }
    return 0;
}
static inline int popc(int x) { return __builtin_popcount(x); }

static int RULE = 3;

static void plaq_cool(int h) {
    int e[6], best = 99, nb = 0, cand[8];
    hex_edges(h, e);
    for (int m = 0; m < 8; m++) {
        int E = 0;
        for (int k = 0; k < 6; k++) E += flux(st[e[k]] ^ m);
        if (E < best) { best = E; nb = 0; }
        if (E == best) cand[nb++] = m;
    }
    int m = cand[randn(nb)];
    if (m) for (int k = 0; k < 6; k++) st[e[k]] ^= m;
}
static void flux_slide(int h) {
    int e[6], m = 0;
    hex_edges(h, e);
    for (int i = 0; i < 3; i++) {
        int cnt = 0;
        for (int j = 0; j < 3; j++) cnt += ftype(st[e[SIDE[i][j]]]) == i + 1;
        if (cnt >= RULE) m |= 1 << i;
    }
    if (m) for (int k = 0; k < 6; k++) st[e[k]] ^= m;
}
static void edge_cool(int e) {
    int v[2]; edge_verts(e, v);
    int q0 = anyq(v[0]), q1 = anyq(v[1]), s = st[e];
    int best = 99, nb = 0, cand[8];
    for (int m = 0; m < 8; m++) {
        int E = flux(s ^ m) + popc(q0 ^ m) + popc(q1 ^ m);
        if (E < best) { best = E; nb = 0; }
        if (E == best) cand[nb++] = m;
    }
    st[e] ^= cand[randn(nb)];
}
static void anyon_slide(int v) {
    int q = anyq(v);
    for (int i = 0; i < 3; i++) if (q & (1 << i)) st[fwd_edge(v, i)] ^= 1 << i;
}

// one attempt; returns nothing.  rates per sweep: va*NV, vf*NP, NE, NP
static double va_, vf_, Rtot;
static inline void attempt(void) {
    double u = unif() * Rtot;
    if (u < NP) plaq_cool(randn(NP));
    else if ((u -= NP) < NE) edge_cool(randn(NE));
    else if ((u -= NE) < vf_ * NP) flux_slide(randn(NP));
    else anyon_slide(randn(NV));
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: see header\n"); return 1; }
    int mode_string = !strcmp(argv[1], "string");
    W = atoi(argv[2]); H = atoi(argv[3]);
    NP = W * H; NE = 3 * NP; NV = 2 * NP;
    st = calloc(NE, 1);
    double tmax; int L = 0;
    if (mode_string) {
        va_ = 0; vf_ = atof(argv[4]); RULE = atoi(argv[5]); tmax = atof(argv[6]); rs = 88172645463325252ULL ^ (uint64_t)atoll(argv[7]) * 0x9E3779B97F4A7C15ULL;
    } else {
        va_ = atof(argv[4]); vf_ = atof(argv[5]); L = atoi(argv[6]); tmax = atof(argv[7]); rs = 88172645463325252ULL ^ (uint64_t)atoll(argv[8]) * 0x9E3779B97F4A7C15ULL;
    }
    for (int i = 0; i < 10; i++) rng();
    Rtot = NP + NE + vf_ * NP + va_ * NV;
    long per = (long)llround(Rtot);   // attempts per sweep (rounded; Rtot is integer for our parameters)

    if (mode_string) {
        // random zero-sum slope sequence -> column tops k_c (units sqrt3/2), k_c = c mod 2
        int *s = malloc(W * sizeof(int)), *k = malloc(W * sizeof(int));
        for (int c = 0; c < W; c++) s[c] = c < W / 2 ? 1 : -1;
        for (int c = W - 1; c > 0; c--) { int j = randn(c + 1), t = s[c]; s[c] = s[j]; s[j] = t; }
        int base = H;  // k = 2r + (c&1); aim for rows near H/2
        k[0] = base; for (int c = 1; c < W; c++) k[c] = k[c - 1] + s[c - 1];
        int *rt = malloc(W * sizeof(int));   // top row of S in column c (unwrapped)
        for (int c = 0; c < W; c++) rt[c] = (k[c] - (c & 1)) / 2;
        // sigma(c,r) = r <= rt[c] using unwrapped rows; edges between differing sigma get colour-1 bit
        #define SIG(c, r) ((r) <= rt[((c) % W + W) % W])
        for (int c = 0; c < W; c++) for (int r = 0; r < H; r++) {
            int h = hid(c, r), sg = SIG(c, r);
            // T: (c,r+1); UR: NE = (c+1, r+(c&1)); LR: SE = (c+1, r-1+(c&1))
            st[3 * h]     = sg ^ SIG(c, r + 1);
            st[3 * h + 1] = sg ^ SIG(c + 1, r + (c & 1));
            st[3 * h + 2] = sg ^ SIG(c + 1, r - 1 + (c & 1));
        }
        // continuous per-column crossing estimate y_c (row units: r + 0.5 + (c&1)/2)
        double *yc = malloc(W * sizeof(double));
        for (int c = 0; c < W; c++) yc[c] = rt[c] + 0.5 + 0.5 * (c & 1);
        for (int t = 0; t <= (int)tmax; t++) {
            if (t > 0) for (long a = 0; a < per; a++) attempt();
            double sum = 0; int bad = 0;
            for (int c = 0; c < W; c++) {
                double best = 1e9, by = yc[c];
                for (int r = 0; r < H; r++) if (ftype(st[3 * hid(c, r)]) == 1) {
                    double y = r + 0.5 + 0.5 * (c & 1);
                    double d = fmod(y - yc[c], H); if (d > H / 2.0) d -= H; if (d < -H / 2.0) d += H;
                    if (fabs(d) < fabs(best)) { best = d; by = yc[c] + d; }
                }
                if (best > 1e8) bad = 1;
                yc[c] = by; sum += by;
            }
            int nfl = 0; for (int e = 0; e < NE; e++) nfl += flux(st[e]);
            printf("%d %.6f %.4f%s\n", t, S3 * sum / W, (double)nfl / W, bad ? " LOST" : "");
        }
        // sanity: no anyons should exist
        int na = 0; for (int v = 0; v < NV; v++) na += anyq(v) != 0;
        fprintf(stderr, "final anyon vertices: %d\n", na);
    } else {
        // e1 pair: start at R(c0, r0), walk L forward e1 edges flipping colour-1 bit
        int v = 2 * hid(W / 2, 10);
        for (int j = 0; j < L; j++) {
            int e = fwd_edge(v, 0), vv[2]; edge_verts(e, vv);
            st[e] ^= 1; v = vv[0] == v ? vv[1] : vv[0];
        }
        double yprev = -1, yun = 0; int first = 1;
        long half = per / 2;
        for (int t2 = 0; t2 <= (int)(2 * tmax); t2++) {
            if (t2 > 0) for (long a = 0; a < half; a++) attempt();
            // find e1 anyons; take the one that unwrapped-continues the previous top position
            double best = 1e9, ytop = 0; int n1 = 0, nother = 0;
            for (int w = 0; w < NV; w++) {
                int q = anyq(w); if (!q) continue;
                if (q != 1) nother++;
                if (!(q & 1)) continue;
                n1++;
                int h = w >> 1;
                double y = S3 * (hr(h) + 0.5 * (hc(h) & 1)) + (w & 1 ? S3 / 2 : 0);
                if (first) { if (y > ytop || n1 == 1) ytop = y; }
                else {
                    double d = fmod(y - yprev, S3 * H); if (d > S3 * H / 2) d -= S3 * H; if (d < -S3 * H / 2) d += S3 * H;
                    if (fabs(d) < fabs(best)) { best = d; ytop = y; }
                }
            }
            if (n1 == 0) { printf("%.1f annihilated\n", t2 / 2.0); break; }
            if (first) { yun = ytop; first = 0; }
            else { yun += best; }
            yprev = ytop;
            printf("%.1f %.6f %d %d\n", t2 / 2.0, yun, n1, nother);
        }
    }
    return 0;
}
