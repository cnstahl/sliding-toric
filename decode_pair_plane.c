// The decoding trials of decode_pair.c on an unbounded honeycomb plane, so that
// nothing can wrap.  Cells are created in a hash table the first time a spin in
// them flips, so the lattice grows wherever the anyons and flux go.
//
// The dynamics is the continuous-time limit of the interleaved schedule: every edge
// is cooled at rate 1 and slid at rate v, every plaquette is cooled at rate 1, per
// unit time (one time step = N_e edge-cool attempts).  Only moves that can change
// something are simulated: an edge is active if it carries flux or has an anyon at
// either end, a plaquette if one of its edges carries flux.  Elsewhere an edge-cool
// or slide is a no-op, and a plaquette-cool can only apply B^1B^2B^3, which changes
// neither the anyons nor the flux and so never feeds back into the dynamics.
//
// usage: decode_pair_plane v sep ntrials tmax seed [wmax]
// prints one line per trial:
//   outcome(0 annihilated / 2 timeout / 3 span exceeded wmax)  time  width  height  max_active
// width/height: extent of the touched cells along the two cell axes.  On an L x L
// torus a chain can only wind if it spans >= L cells along some axis, so
// P(max(width,height) >= L) bounds P(wrap) from above.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3];
    rs[2] ^= t; rs[3] = rotl(rs[3], 45);
    return r;
}
static inline uint32_t randn(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
static inline double unif(void) { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static void seed_rng(uint64_t s) {
    for (int i = 0; i < 4; i++) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rs[i] = z ^ (z >> 31);
    }
}

static const int FLUX[8] = {0, 1, 1, 1, 1, 1, 1, 0};
static const int OFF[3][2] = {{0, 0}, {1, -1}, {0, -1}};   // bond b: A(x,y) -> B(x+dx,y+dy)

// ---- cells: spin[3b+i] and charge[3s+i] packed into bits, s=0 A vertex, s=1 B
typedef struct {
    int32_t x, y;
    uint16_t spin;
    uint8_t charge, used;
    int32_t eidx[3], pidx;     // position in the active lists, -1 if inactive
} Cell;

static Cell *tab;
static uint64_t cap, ncell;
static int xmin, xmax, ymin, ymax;

static inline uint64_t hxy(int x, int y) {
    uint64_t h = (uint64_t)(uint32_t)x * 0x9e3779b97f4a7c15ULL ^ (uint64_t)(uint32_t)y * 0xc2b2ae3d27d4eb4fULL;
    return h ^ (h >> 29);
}
static void tab_init(uint64_t c) {
    cap = c; ncell = 0;
    tab = calloc(cap, sizeof(Cell));
}
static Cell *find(int x, int y) {          // NULL if never created
    for (uint64_t i = hxy(x, y) & (cap - 1);; i = (i + 1) & (cap - 1)) {
        if (!tab[i].used) return NULL;
        if (tab[i].x == x && tab[i].y == y) return &tab[i];
    }
}
static Cell *get(int x, int y);
static void grow(void) {
    Cell *old = tab; uint64_t oc = cap;
    tab_init(2 * oc);
    for (uint64_t i = 0; i < oc; i++)
        if (old[i].used) {
            uint64_t j = hxy(old[i].x, old[i].y) & (cap - 1);
            while (tab[j].used) j = (j + 1) & (cap - 1);
            tab[j] = old[i]; ncell++;
        }
    free(old);
}
static Cell *get(int x, int y) {           // create on demand
    if (2 * (ncell + 1) > cap) grow();
    uint64_t i = hxy(x, y) & (cap - 1);
    for (;; i = (i + 1) & (cap - 1)) {
        if (!tab[i].used) break;
        if (tab[i].x == x && tab[i].y == y) return &tab[i];
    }
    Cell *c = &tab[i];
    c->x = x; c->y = y; c->used = 1; c->spin = 0; c->charge = 0;
    c->eidx[0] = c->eidx[1] = c->eidx[2] = c->pidx = -1;
    ncell++;
    if (x < xmin) xmin = x; if (x > xmax) xmax = x;
    if (y < ymin) ymin = y; if (y > ymax) ymax = y;
    return c;
}
// Pointers into tab die when it grows, so code keeps coordinates and looks up again.

static inline int spin3(int x, int y, int b) {     // 3-bit edge state, colour 0 in bit 2
    Cell *c = find(x, y);
    return c ? (c->spin >> (3 * b)) & 7 : 0;
}
static inline int chg(int x, int y, int s, int i) {
    Cell *c = find(x, y);
    return c ? (c->charge >> (3 * s + i)) & 1 : 0;
}
static inline int anyq(int x, int y, int s) {
    Cell *c = find(x, y);
    return c ? (c->charge >> (3 * s)) & 7 : 0;
}

// ---- active lists
typedef struct { int32_t x, y, b; } Item;
static Item *E, *P;
static long nE, nP, capE, capP;
static long nany;

static void list_add(Item **L, long *n, long *capL, int x, int y, int b) {
    if (*n == *capL) { *capL *= 2; *L = realloc(*L, *capL * sizeof(Item)); }
    (*L)[*n] = (Item){x, y, b};
    (*n)++;
}
static void set_edge(int x, int y, int b, int on) {
    Cell *c = on ? get(x, y) : find(x, y);
    if (!c) return;
    if (on && c->eidx[b] < 0) {
        c->eidx[b] = nE;
        list_add(&E, &nE, &capE, x, y, b);
    } else if (!on && c->eidx[b] >= 0) {
        long k = c->eidx[b];
        c->eidx[b] = -1;
        Item last = E[--nE];
        if (k < nE) { E[k] = last; find(last.x, last.y)->eidx[last.b] = k; }
    }
}
static void set_plaq(int x, int y, int on) {
    Cell *c = on ? get(x, y) : find(x, y);
    if (!c) return;
    if (on && c->pidx < 0) {
        c->pidx = nP;
        list_add(&P, &nP, &capP, x, y, 0);
    } else if (!on && c->pidx >= 0) {
        long k = c->pidx;
        c->pidx = -1;
        Item last = P[--nP];
        if (k < nP) { P[k] = last; find(last.x, last.y)->pidx = k; }
    }
}

// the six edges of hexagon (x,y), in the order of pbase in the torus code
static void hex_edges(int x, int y, int ex[6], int ey[6], int eb[6]) {
    static const int D[6][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 2}, {0, 1, 1}, {1, 0, 0}, {1, 0, 2}};
    for (int k = 0; k < 6; k++) { ex[k] = x + D[k][0]; ey[k] = y + D[k][1]; eb[k] = D[k][2]; }
}
// the two hexagons containing edge (x,y,b)
static void edge_hexes(int x, int y, int b, int px[2], int py[2]) {
    px[0] = x; py[0] = y;
    if (b == 0) { px[1] = x - 1; py[1] = y; }
    else if (b == 1) { px[1] = x; py[1] = y - 1; }
    else { px[0] = x; py[0] = y - 1; px[1] = x - 1; py[1] = y; }
}

static void refresh_edge(int x, int y, int b) {
    int on = FLUX[spin3(x, y, b)] || anyq(x, y, 0) || anyq(x + OFF[b][0], y + OFF[b][1], 1);
    set_edge(x, y, b, on);
}
static void refresh_plaq(int x, int y) {
    int ex[6], ey[6], eb[6], on = 0;
    hex_edges(x, y, ex, ey, eb);
    for (int k = 0; k < 6 && !on; k++) on = FLUX[spin3(ex[k], ey[k], eb[k])];
    set_plaq(x, y, on);
}
// every edge at vertex (x,y,s)
static void refresh_vertex(int x, int y, int s) {
    for (int b = 0; b < 3; b++) {
        if (s == 0) refresh_edge(x, y, b);
        else refresh_edge(x - OFF[b][0], y - OFF[b][1], b);
    }
}

// flip colours in mask m (bit 2 = colour 0) on edge (x,y,b), moving charges
static void flip_edge(int x, int y, int b, int m) {
    if (!m) return;
    int bx = x + OFF[b][0], by = y + OFF[b][1];
    get(bx, by);                               // may grow the table: look up after
    Cell *ca = get(x, y);
    Cell *cb = find(bx, by);
    for (int i = 0; i < 3; i++)
        if (m & (4 >> i)) {
            ca->spin ^= 1 << (3 * b + 2 - i);  // spin3 reads colour 0 from bit 2
            int qa = 1 << i, qb = 1 << (3 + i);
            nany += (ca->charge & qa) ? -1 : 1; ca->charge ^= qa;
            nany += (cb->charge & qb) ? -1 : 1; cb->charge ^= qb;
        }
    refresh_vertex(x, y, 0);
    refresh_vertex(bx, by, 1);
    int px[2], py[2];
    edge_hexes(x, y, b, px, py);
    refresh_plaq(px[0], py[0]);
    refresh_plaq(px[1], py[1]);
}

static void slide(int x, int y, int b) {
    int bx = x + OFF[b][0], by = y + OFF[b][1], m = 0;
    for (int i = 0; i < 3; i++)
        if (b == i ? chg(x, y, 0, i) : chg(bx, by, 1, i)) m |= 4 >> i;
    flip_edge(x, y, b, m);
}

static void edge_cool(int x, int y, int b) {
    int bx = x + OFF[b][0], by = y + OFF[b][1];
    int key = spin3(x, y, b);
    int c[3];
    for (int i = 0; i < 3; i++) c[i] = chg(x, y, 0, i) + chg(bx, by, 1, i);
    if (!(FLUX[key] | c[0] | c[1] | c[2])) return;
    int best = 99, ch[8], nch = 0;
    for (int m = 0; m < 8; m++) {
        int en = FLUX[key ^ m] + (m & 4 ? 2 - c[0] : c[0]) + (m & 2 ? 2 - c[1] : c[1]) + (m & 1 ? 2 - c[2] : c[2]);
        if (en < best) { best = en; nch = 0; }
        if (en == best) ch[nch++] = m;
    }
    flip_edge(x, y, b, nch == 1 ? ch[0] : ch[randn(nch)]);
}

static void plaq_cool(int x, int y) {
    int ex[6], ey[6], eb[6], keys[6];
    hex_edges(x, y, ex, ey, eb);
    for (int k = 0; k < 6; k++) keys[k] = spin3(ex[k], ey[k], eb[k]);
    int best = 99, ch[8], nch = 0;
    for (int mm = 0; mm < 8; mm++) {
        int en = 0;
        for (int k = 0; k < 6; k++) en += FLUX[keys[k] ^ mm];
        if (en < best) { best = en; nch = 0; }
        if (en == best) ch[nch++] = mm;
    }
    int m = nch == 1 ? ch[0] : ch[randn(nch)];
    if (!m) return;
    for (int k = 0; k < 6; k++) get(ex[k], ey[k]);
    for (int k = 0; k < 6; k++) {
        Cell *c = find(ex[k], ey[k]);
        for (int i = 0; i < 3; i++)
            if (m & (4 >> i)) c->spin ^= 1 << (3 * eb[k] + 2 - i);
    }
    // flux changed on these six edges: their own activity and their hexagons
    for (int k = 0; k < 6; k++) {
        refresh_edge(ex[k], ey[k], eb[k]);
        int px[2], py[2];
        edge_hexes(ex[k], ey[k], eb[k], px, py);
        refresh_plaq(px[0], py[0]);
        refresh_plaq(px[1], py[1]);
    }
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s v sep ntrials tmax seed [wmax]\n", argv[0]); return 1; }
    double v = atof(argv[1]);
    int sep = atoi(argv[2]), ntr = atoi(argv[3]);
    double tmax = atof(argv[4]);
    seed_rng(strtoull(argv[5], 0, 10));
    int wmax = argc > 6 ? atoi(argv[6]) : 256;
    capE = capP = 1024;
    E = malloc(capE * sizeof(Item)); P = malloc(capP * sizeof(Item));
    for (int tr = 0; tr < ntr; tr++) {
        tab_init(1 << 12);
        nE = nP = 0; nany = 0;
        xmin = ymin = 1 << 30; xmax = ymax = -(1 << 30);
        int x0 = -(sep / 2), y0 = 0;
        for (int k = 0; k < sep; k++) {          // same seed string as the torus code
            flip_edge(x0 + k, y0, 1, 7);
            flip_edge(x0 + k + 1, y0, 2, 7);
        }
        double t = 0;
        long peak = nE + nP;
        while (nany && t < tmax && xmax - xmin < wmax && ymax - ymin < wmax) {
            double R = (1 + v) * nE + nP;
            t += -log(unif()) / R;
            double u = unif() * R;
            if (u < nE) { Item e = E[randn(nE)]; edge_cool(e.x, e.y, e.b); }
            else if (u < (1 + v) * nE) { Item e = E[randn(nE)]; slide(e.x, e.y, e.b); }
            else { Item p = P[randn(nP)]; plaq_cool(p.x, p.y); }
            if (nE + nP > peak) peak = nE + nP;
        }
        printf("%d %.4f %d %d %ld\n", !nany ? 0 : t >= tmax ? 2 : 3, t, xmax - xmin + 1, ymax - ymin + 1, peak);
        fflush(stdout);
        free(tab);
    }
    return 0;
}
