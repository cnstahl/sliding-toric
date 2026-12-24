// The decoding trials of decode_pair.c on an unbounded honeycomb plane, so that
// nothing can wrap.  Cells are created in a hash table the first time a spin in
// them flips, so the lattice grows wherever the anyons and flux go.
//
// GEOMETRY (default, report e62359a): the report's honeycomb has horizontal edges and
// e1 = up.  Here the cells are the same as before (bond 0 vertical in cell coordinates),
// so the report's picture is this one rotated by +90 degrees: in cell coordinates
// e1 = +x, e2 = 240 deg, e3 = 120 deg, and the report's "height" along e1 is the
// cell-frame x coordinate  X = sqrt3 (x + y/2)  (A and B of a cell share X).
// Every vertex has a unique edge with positive overlap with each e_i:
//   A vertex: e_i -> bond (i+1)%3      B vertex: e_i -> bond (i+2)%3
// and every hexagon has three edges on its -e_i side (hex_edges order, k0 left vertical,
// k1 lower-left, k2 upper-left, k3 upper-right, k4 right vertical, k5 lower-right):
//   -e1 {0,1,2}   -e2 {2,3,4}   -e3 {1,4,5}
// The seeded strings (init 0, 2-4) run along an armchair line perpendicular to e1
// (vertical in cell coordinates): sep units of two edges, endpoints 1.5 sep apart.
// -DUNROTATED gives the previous geometry (e_i along bond i, B vertex picks one of two
// edges at random, two-edge -e_i sides, zigzag seed strings sqrt3 sep apart);
// -DEDGE_SLIDE (implies UNROTATED) the rules before that.
//
// The dynamics is the continuous-time limit of the interleaved schedule of the report:
// per unit time (one time step = N_e edge-cool attempts) every edge is cooled at rate 1,
// every plaquette is cooled at rate 1, every vertex gets an anyon-slide at rate v_a and
// every plaquette a flux-slide at rate v_f.
//   anyon-slide at vertex w: every anyon e_i on w moves one step along +e_i, over the
//     unique edge with positive overlap with e_i.
//   flux-slide at plaquette f: for each i, if all three edges of f on its -e_i side carry
//     type-i flux, apply B_f^i.  At most one colour can qualify (the sides overlap
//     pairwise in one edge, and an edge carries one flux type), so order is irrelevant.
// Compiling with -DEDGE_SLIDE gives the previous rules instead: a slide at rate v per
// edge that applies X_e^i for each e_i anyon at the edge's -e_i end, and push_flux at rate
// v_f per plaquette per colour, one colour per event.  Only moves that can change
// something are simulated: an edge is active if it carries flux or has an anyon at
// either end, a plaquette if one of its edges carries flux.  Elsewhere an edge-cool
// or slide is a no-op, and a plaquette-cool can only apply B^1B^2B^3, which changes
// neither the anyons nor the flux and so never feeds back into the dynamics.
//
// usage: decode_pair_plane v_a sep ntrials tmax seed [wmax [dtcheck [init [vf]]]]
// vf is the flux-slide rate per plaquette (default 0).
// prints one line per trial:
//   outcome(0 annihilated / 2 timeout / 3 span exceeded wmax)  time  width  height  max_active
//   [M1 M2 M3 M4 if dtcheck > 0]  span_e1  span_perp
// width/height: the largest extent, over the run, of the current activity (anyons,
// flux, and the edges and plaquettes next to them) along the two cell axes, sampled
// every time unit; span_e1 / span_perp: the same maximum extent measured along e1 and
// perpendicular to it, in bond lengths.  A trial is stopped (outcome 3) when it exceeds wmax.  While the
// activity fits inside an L x L box the plane and torus dynamics coincide, and any
// closed chain on the plane is trivial on the torus, so a trial with
// max(width,height) < L would decode correctly on the L x L torus too.
//
// Cells left behind by moving anyons are never updated (only active edges and
// plaquettes are), and every time unit the hash table is compacted when most of its
// cells are dead: no charge, no flux, not in an active list.  Dropping such a cell
// resets its flux-free edges to state 0, which is equivalent to state 7 for every
// move (FLUX is invariant under flipping all three colours); only the record of the
// chain's homology is lost, and the plane never uses it.
// With dtcheck > 0 the components are found every dtcheck time units and four more
// columns give the milestone times (-1 if skipped or never reached):
//   M1 the two components have merged into one
//   M2 then split into two, one holding a single anyon type and one the other two
//   M3 no component holds more than one anyon type
//   M4 all anyons gone (equal to time when outcome is 0)
// init selects the initial state:
//   0  two e1e2e3 composites joined by a flux-free string of length sep (default)
//   1  a single e1e2e3 composite at the origin (its string runs off to infinity and,
//      being flux-free, does not affect the dynamics).  sep is ignored, and instead of
//      one line per trial it prints a time series every dtcheck:
//        trial t n_flux n_anyons width height
//   2  two e1 anyons joined by a string of type-1 flux of length sep, along the
//      same path as init 0, perpendicular to the e1 slide direction
//   3  as 2, but prints a time series every dtcheck instead of one line per trial:
//        trial t n_flux_off_string n_anyons mean_height
//      n_flux_off_string counts flux edges not on the seeded string, i.e. mostly the
//      legs the anyons drag along e1; mean_height is the anyons' mean height (along e1)
//      above the seeded string's mean, in bond lengths
//   4  as 2, time series every dtcheck of the string's middle half:
//        trial t n_flux n_flux_middle mean_height_middle
//      (flux edges whose position along the string lies within its middle half;
//      height along e1 of the edge midpoints above the seeded string's mean, in bond lengths)
//   6  (rotated only) as 2, but the type-1 string is a straight zigzag along e2, i.e. tilted
//      30 degrees from transverse (the trail an e2 anyon leaves), with round(sep sqrt3/2)
//      two-edge units so the endpoints are about 1.5 sep apart as in init 2
//   5  a single e1 anyon on the A vertex of cell (0,0); sep ignored; time series every
//      dtcheck:  trial t n_flux n_anyons height
//      (height along e1 of the e1 anyon above its starting vertex in bond lengths, or
//      the last value if it is gone)
//   7  (rotated only) a trailing e1 anyon: as 5, but the anyon sits at the bottom end of a
//      straight type-1 zigzag running sep two-edge units up along e1 (the trail a lone e1
//      leaves), whose top end carries no anyon, so the anyon climbs its own string.  Same
//      time series as 5; keep tmax short enough that it never reaches the top end

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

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
static const double R3 = 1.7320508075688772;
// position of vertex (x,y,s) in the report's frame (e1 = up): (horizontal, height)
static inline void vpos(int x, int y, int s, double *hz, double *ht) {
#ifdef UNROTATED
    *hz = R3 * (x + 0.5 * y); *ht = 1.5 * y + s;
#else
    *ht = R3 * (x + 0.5 * y); *hz = -(1.5 * y + s);
#endif
}

// ---- cells: spin[3b+i] and charge[3s+i] packed into bits, s=0 A vertex, s=1 B
typedef struct {
    int32_t x, y;
    uint16_t spin;
    uint8_t charge, used;
    int32_t eidx[3], pidx;     // position in the active lists, -1 if inactive
} Cell;

static Cell *tab;
static uint64_t cap, ncell;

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

// anyon-slide at the vertex picked as end s of active edge (x,y,b); a no-op if that
// vertex carries no anyon.  The charges are read before anything moves.
static void vertex_slide(int x, int y, int b, int s) {
    int vx = x + (s ? OFF[b][0] : 0), vy = y + (s ? OFF[b][1] : 0);
    int q = anyq(vx, vy, s);
    for (int i = 0; i < 3; i++) {
        if (!(q & (1 << i))) continue;
#ifdef UNROTATED
        if (!s) { flip_edge(vx, vy, i, 4 >> i); continue; }
        int bb = (i + 1 + randn(2)) % 3;    // the two B edges with positive overlap with e_i
#else
        if (!s) { flip_edge(vx, vy, (i + 1) % 3, 4 >> i); continue; }
        int bb = (i + 2) % 3;               // the unique B edge with positive overlap with e_i
#endif
        flip_edge(vx - OFF[bb][0], vy - OFF[bb][1], bb, 4 >> i);
    }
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

// push_flux for colour i on hexagon (x,y): if both edges on the -e_i side of the face
// carry type-(i+1) flux (colour i the odd one out), flip colour i on all six edges.
// The -e_i sides, in hex_edges order: e1 (up) {1,5}, e2 (down-right) {0,2}, e3 (down-left) {3,4}.
static const int FLUXTYPE[8] = {0, 3, 2, 1, 1, 2, 3, 0};
static void push_flux(int x, int y, int i) {
    static const int SIDE[3][2] = {{1, 5}, {0, 2}, {3, 4}};
    int ex[6], ey[6], eb[6];
    hex_edges(x, y, ex, ey, eb);
    for (int q = 0; q < 2; q++) {
        int k = SIDE[i][q];
        if (FLUXTYPE[spin3(ex[k], ey[k], eb[k])] != i + 1) return;
    }
    for (int k = 0; k < 6; k++) get(ex[k], ey[k]);
    for (int k = 0; k < 6; k++) find(ex[k], ey[k])->spin ^= 1 << (3 * eb[k] + 2 - i);
    for (int k = 0; k < 6; k++) {
        refresh_edge(ex[k], ey[k], eb[k]);
        int px[2], py[2];
        edge_hexes(ex[k], ey[k], eb[k], px, py);
        refresh_plaq(px[0], py[0]);
        refresh_plaq(px[1], py[1]);
    }
}

// flux-slide on hexagon (x,y): all colours whose condition holds, decided up front.
// -DFLUX_RULE=2 (rotated only): the two-low rule, one colour per event -- colour col fires
// if at least two of its three -e_col side edges carry type-col flux.  Each colour then
// has its own rate v_f per hexagon, so red/blue ordering conflicts never arise.
#ifndef FLUX_RULE
#define FLUX_RULE 3
#endif
static void flux_slide(int x, int y, int col) {
    int ex[6], ey[6], eb[6], keys[6], m = 0;
    hex_edges(x, y, ex, ey, eb);
    for (int k = 0; k < 6; k++) keys[k] = spin3(ex[k], ey[k], eb[k]);
#if FLUX_RULE == 2
#ifdef UNROTATED
#error "FLUX_RULE=2 is for the rotated lattice"
#endif
    static const int SIDE[3][3] = {{0, 1, 2}, {2, 3, 4}, {1, 4, 5}};
    int cnt = 0;
    for (int j = 0; j < 3; j++) cnt += FLUXTYPE[keys[SIDE[col][j]]] == col + 1;
    if (cnt >= 2) m = 4 >> col;
#elif defined(UNROTATED)
    static const int SIDE[3][2] = {{1, 5}, {0, 2}, {3, 4}};
    for (int i = 0; i < 3; i++)
        if (FLUXTYPE[keys[SIDE[i][0]]] == i + 1 && FLUXTYPE[keys[SIDE[i][1]]] == i + 1) m |= 4 >> i;
#else
    static const int SIDE[3][3] = {{0, 1, 2}, {2, 3, 4}, {1, 4, 5}};
    for (int i = 0; i < 3; i++)
        if (FLUXTYPE[keys[SIDE[i][0]]] == i + 1 && FLUXTYPE[keys[SIDE[i][1]]] == i + 1
            && FLUXTYPE[keys[SIDE[i][2]]] == i + 1) m |= 4 >> i;
#endif
    if (!m) return;
    for (int k = 0; k < 6; k++) get(ex[k], ey[k]);
    for (int k = 0; k < 6; k++) {
        Cell *c = find(ex[k], ey[k]);
        for (int i = 0; i < 3; i++)
            if (m & (4 >> i)) c->spin ^= 1 << (3 * eb[k] + 2 - i);
    }
    for (int k = 0; k < 6; k++) {
        refresh_edge(ex[k], ey[k], eb[k]);
        int px[2], py[2];
        edge_hexes(ex[k], ey[k], eb[k], px, py);
        refresh_plaq(px[0], py[0]);
        refresh_plaq(px[1], py[1]);
    }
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

// ---- milestones: connected components of anyons + flux
// Two vertices are joined if a flux edge connects them; a component's type is the
// OR of the anyon colours on its vertices, and flux-only components are ignored.
// All anyon vertices and flux edges are endpoints/members of the active edge list.
static uint64_t *vk; static int *vpar; static uint8_t *vq, *vused; static long vcap;
static long vfind(long i) { while (vpar[i] != i) { vpar[i] = vpar[vpar[i]]; i = vpar[i]; } return i; }
static long vget(int x, int y, int s) {
    uint64_t k = ((uint64_t)(uint32_t)x << 32 | (uint32_t)y) * 2 + s;
    uint64_t h = k * 0x9e3779b97f4a7c15ULL;
    for (long i = (h ^ (h >> 31)) & (vcap - 1);; i = (i + 1) & (vcap - 1)) {
        if (!vused[i]) { vused[i] = 1; vk[i] = k; vpar[i] = i; vq[i] = anyq(x, y, s); return i; }
        if (vk[i] == k) return i;
    }
}
// returns the number of anyon-bearing components; masks[] gets their types (up to 8)
static int components(int *masks) {
    long need = 1; while (need < 8 * nE + 16) need <<= 1;
    if (need > vcap) {
        vcap = need;
        vk = realloc(vk, vcap * sizeof(uint64_t)); vpar = realloc(vpar, vcap * sizeof(int));
        vq = realloc(vq, vcap); vused = realloc(vused, vcap);
    }
    memset(vused, 0, vcap);
    for (long j = 0; j < nE; j++) {
        Item e = E[j];
        long a = vget(e.x, e.y, 0), b = vget(e.x + OFF[e.b][0], e.y + OFF[e.b][1], 1);
        if (FLUX[spin3(e.x, e.y, e.b)]) { a = vfind(a); b = vfind(b); if (a != b) vpar[a] = b; }
    }
    // OR charges into roots, using vq of the root as the accumulator after a copy
    static uint8_t *acc; static long acap;
    if (acap < vcap) { acap = vcap; acc = realloc(acc, acap); }
    memset(acc, 0, vcap);
    for (long i = 0; i < vcap; i++) if (vused[i] && vq[i]) acc[vfind(i)] |= vq[i];
    int n = 0;
    for (long i = 0; i < vcap; i++) if (vused[i] && acc[i]) { if (n < 8) masks[n] = acc[i]; n++; }
    return n;
}
static int popc(int m) { return (m & 1) + (m >> 1 & 1) + (m >> 2 & 1); }

// extent of the current activity, in cells along the two cell axes; also (pe1, pperp)
// the extent of the active edges' vertices along e1 and perpendicular to it, in bond lengths
static double span_e1, span_perp;
static void activity_span(int *w, int *h) {
    int x0 = 1 << 30, x1 = -(1 << 30), y0 = 1 << 30, y1 = -(1 << 30);
    double t0 = 1e300, t1 = -1e300, z0 = 1e300, z1 = -1e300;
    for (long j = 0; j < nE; j++) {
        Item e = E[j];
        int xs[2] = {e.x, e.x + OFF[e.b][0]}, ys[2] = {e.y, e.y + OFF[e.b][1]};
        for (int k = 0; k < 2; k++) {
            if (xs[k] < x0) x0 = xs[k]; if (xs[k] > x1) x1 = xs[k];
            if (ys[k] < y0) y0 = ys[k]; if (ys[k] > y1) y1 = ys[k];
            double hz, ht; vpos(xs[k], ys[k], k, &hz, &ht);
            if (ht < t0) t0 = ht; if (ht > t1) t1 = ht;
            if (hz < z0) z0 = hz; if (hz > z1) z1 = hz;
        }
    }
    span_e1 = t1 >= t0 ? t1 - t0 : 0; span_perp = z1 >= z0 ? z1 - z0 : 0;
    for (long j = 0; j < nP; j++) {
        Item p = P[j];
        if (p.x < x0) x0 = p.x; if (p.x + 1 > x1) x1 = p.x + 1;
        if (p.y < y0) y0 = p.y; if (p.y + 1 > y1) y1 = p.y + 1;
    }
    *w = x1 >= x0 ? x1 - x0 + 1 : 0;
    *h = y1 >= y0 ? y1 - y0 + 1 : 0;
}

// rebuild the hash table without dead cells; only called between moves, never while
// a caller holds coordinates of a freshly created, still-empty cell
static int live(Cell *c) {
    if (c->charge || c->pidx >= 0 || c->eidx[0] >= 0 || c->eidx[1] >= 0 || c->eidx[2] >= 0) return 1;
    for (int b = 0; b < 3; b++) if (FLUX[(c->spin >> (3 * b)) & 7]) return 1;
    return 0;
}
static void compact(void) {
    Cell *old = tab; uint64_t oc = cap, keep = 0;
    for (uint64_t i = 0; i < oc; i++) keep += old[i].used && live(&old[i]);
    uint64_t c = 1 << 12;
    while (c < 4 * keep) c <<= 1;
    tab_init(c);
    for (uint64_t i = 0; i < oc; i++)
        if (old[i].used && live(&old[i])) {
            uint64_t j = hxy(old[i].x, old[i].y) & (cap - 1);
            while (tab[j].used) j = (j + 1) & (cap - 1);
            tab[j] = old[i]; ncell++;
        }
    free(old);
}

// ---- the seeded string.  Rotated: armchair, unit j runs from A(x0 - j/2, y0 + j) up bond 0
// to B, then to A(x0 - (j+1)/2, y0 + j + 1) over bond 2 (j even) or bond 1 (j odd).
// Unrotated: zigzag along row y0, bonds 1 and 2.
static int SX0, SY0, SSEP;
static double SHT;                 // mean height (along e1) of the seeded string's vertices
static void seed_string(int sep, int m) {
#ifdef UNROTATED
    SX0 = -(sep / 2); SY0 = 0; SSEP = sep; SHT = 0;
    for (int k = 0; k < sep; k++) { flip_edge(SX0 + k, SY0, 1, m); flip_edge(SX0 + k + 1, SY0, 2, m); }
#else
    SY0 = -(sep / 2); SX0 = (sep / 2 + 1) / 2; SSEP = sep;   // centred near the origin
    double hz, ht; SHT = 0;
    for (int j = 0; j < sep; j++) {
        int xj = SX0 - j / 2, yj = SY0 + j;
        flip_edge(xj, yj, 0, m);
        if (j % 2 == 0) flip_edge(xj, yj + 1, 2, m); else flip_edge(xj - 1, yj + 1, 1, m);
        vpos(xj, yj, 0, &hz, &ht); SHT += ht;
        vpos(xj, yj, 1, &hz, &ht); SHT += ht;
    }
    SHT /= 2 * sep;
#endif
}
// init 6: type-1 string along the e2 trail, A(x,y) -bond 2-> B(x,y-1) -bond 0-> A(x,y-1) ...
static void seed_trail(int n, int m) {        // A(0,0) -> B(1,-1) -> A(1,0) -> ... -> A(n,0)
    for (int k = 0; k < n; k++) { flip_edge(k, 0, 1, m); flip_edge(k + 1, 0, 2, m); }
    get(n, 0)->charge ^= 1; nany--;            // drop the top-end anyon: a free string end
    refresh_vertex(n, 0, 0);
}
static void seed_tilted(int sep, int m) {
    int n = (int)lround(sep * sqrt(3.0) / 2), x0 = 0, y0 = n / 2;
    for (int k = 0; k < n; k++) { flip_edge(x0, y0 - k, 2, m); flip_edge(x0, y0 - k - 1, 0, m); }
}
static int on_seed(int x, int y, int b) {
#ifdef UNROTATED
    return y == SY0 && b != 0;
#else
    int j = b == 0 ? y - SY0 : y - SY0 - 1;
    if (j < 0 || j >= SSEP) return 0;
    if (b == 0) return x == SX0 - j / 2;
    if (b == 2) return j % 2 == 0 && x == SX0 - j / 2;
    return j % 2 == 1 && x == SX0 - j / 2 - 1;
#endif
}
static void edge_mid(int x, int y, int b, double *hz, double *ht) {
    double h1, t1, h2, t2;
    vpos(x, y, 0, &h1, &t1); vpos(x + OFF[b][0], y + OFF[b][1], 1, &h2, &t2);
    *hz = (h1 + h2) / 2; *ht = (t1 + t2) / 2;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s v sep ntrials tmax seed [wmax]\n", argv[0]); return 1; }
    double v = atof(argv[1]);
    int sep = atoi(argv[2]), ntr = atoi(argv[3]);
    double tmax = atof(argv[4]);
    seed_rng(strtoull(argv[5], 0, 10));
    int wmax = argc > 6 ? atoi(argv[6]) : 256;
    double dtc = argc > 7 ? atof(argv[7]) : 0;
    int init = argc > 8 ? atoi(argv[8]) : 0;
    double vf = argc > 9 ? atof(argv[9]) : 0;    // flux-slide rate per plaquette
    if ((init == 1 || (init >= 3 && init <= 5) || init == 7) && dtc <= 0) { fprintf(stderr, "init 1 needs dtcheck > 0\n"); return 1; }
    capE = capP = 1024;
    E = malloc(capE * sizeof(Item)); P = malloc(capP * sizeof(Item));
    for (int tr = 0; tr < ntr; tr++) {
        tab_init(1 << 12);
        nE = nP = 0; nany = 0;
        if (init == 1 || init == 5) {            // lone composite / lone e1 on A vertex of cell (0,0)
            get(0, 0)->charge |= init == 1 ? 7 : 1;
            nany = init == 1 ? 3 : 1;
            refresh_vertex(0, 0, 0);
        } else if (init == 7) {
#ifdef UNROTATED
            fprintf(stderr, "init 7 is rotated only\n"); return 1;
#else
            seed_trail(sep, 4);
#endif
        } else if (init == 6) {
#ifdef UNROTATED
            fprintf(stderr, "init 6 is rotated only\n"); return 1;
#else
            seed_tilted(sep, 4);
#endif
        } else {
            seed_string(sep, init >= 2 ? 4 : 7); // colour 0 only, or all three
        }
        double t = 0, tnext = dtc, ms[4] = {-1, -1, -1, -1};
        int stage = 0, masks[8], wcur = 0, hcur = 0, wbig = 0, hbig = 0, escaped = 0;
        double tspan = 0, h5 = 0, se1 = 0, sperp = 0;
        long peak = nE + nP;
        while (nany && t < tmax && !escaped) {
#ifdef EDGE_SLIDE
            double R = (1 + v) * nE + (1 + 3 * vf) * nP;
            t += -log(unif()) / R;
            double u = unif() * R;
            if (u < nE) { Item e = E[randn(nE)]; edge_cool(e.x, e.y, e.b); }
            else if (u < (1 + v) * nE) { Item e = E[randn(nE)]; slide(e.x, e.y, e.b); }
            else if (u < (1 + v) * nE + nP) { Item p = P[randn(nP)]; plaq_cool(p.x, p.y); }
            else { Item p = P[randn(nP)]; push_flux(p.x, p.y, randn(3)); }
#else
            // each anyon vertex has exactly 3 active edges, so picking an active edge and
            // one of its 2 ends at total rate (2/3) v_a nE hits each anyon vertex at rate v_a
            // FLUX_RULE 2: rate v_f per colour per hexagon (3 v_f in all), colour chosen at random
            double vft = FLUX_RULE == 2 ? 3 * vf : vf;
            double Ra = 2.0 / 3.0 * v * nE, R = nE + Ra + (1 + vft) * nP;
            t += -log(unif()) / R;
            double u = unif() * R;
            if (u < nE) { Item e = E[randn(nE)]; edge_cool(e.x, e.y, e.b); }
            else if (u < nE + Ra) { Item e = E[randn(nE)]; vertex_slide(e.x, e.y, e.b, randn(2)); }
            else if (u < nE + Ra + nP) { Item p = P[randn(nP)]; plaq_cool(p.x, p.y); }
            else { Item p = P[randn(nP)]; flux_slide(p.x, p.y, FLUX_RULE == 2 ? randn(3) : -1); }
#endif
            if (nE + nP > peak) peak = nE + nP;
            if (t >= tspan) {                    // once per time unit: size, and memory
                tspan = t + 1.0;
                activity_span(&wcur, &hcur);
                if (wcur > wbig) wbig = wcur;
                if (hcur > hbig) hbig = hcur;
                if (span_e1 > se1) se1 = span_e1;
                if (span_perp > sperp) sperp = span_perp;
                escaped = wcur > wmax || hcur > wmax;
                if (ncell > 8 * (uint64_t)(nE + nP) + 4096) compact();
            }
            if (init == 4) {
                if (t >= tnext) {
                    tnext += dtc;
                    double hs = 0; long nf = 0, nfall = 0;
                    double ha, ta, hb, tb;     // horizontal extent of the seeded string
                    vpos(SX0, SY0, 0, &ha, &ta);
#ifdef UNROTATED
                    vpos(SX0 + sep, SY0, 0, &hb, &tb);
#else
                    vpos(SX0 - sep / 2, SY0 + sep, 0, &hb, &tb);
#endif
                    double c0 = (ha + hb) / 2, q = fabs(hb - ha) / 4;
                    for (long j = 0; j < nE; j++) {
                        Item e = E[j];
                        if (!FLUX[spin3(e.x, e.y, e.b)]) continue;
                        nfall++;
                        double hz, ht;
                        edge_mid(e.x, e.y, e.b, &hz, &ht);
                        if (fabs(hz - c0) < q) { hs += ht - SHT; nf++; }
                    }
                    printf("%d %.2f %ld %ld %.4f\n", tr, t, nfall, nf, nf ? hs / nf : 0.0);
                }
                continue;
            }
            if (init == 3) {
                if (t >= tnext) {
                    tnext += dtc;
                    long nf = 0, na = 0;
                    double hsum = 0;
                    int seen[16][3], ns = 0;
                    for (long j = 0; j < nE; j++) {
                        Item e = E[j];
                        if (FLUX[spin3(e.x, e.y, e.b)] && !on_seed(e.x, e.y, e.b)) nf++;
                        int vx[2] = {e.x, e.x + OFF[e.b][0]}, vy[2] = {e.y, e.y + OFF[e.b][1]};
                        for (int k = 0; k < 2; k++) {
                            if (!chg(vx[k], vy[k], k, 0)) continue;
                            int dup = 0;
                            for (int q = 0; q < ns; q++)
                                dup |= seen[q][0] == vx[k] && seen[q][1] == vy[k] && seen[q][2] == k;
                            if (dup || ns == 16) continue;
                            seen[ns][0] = vx[k]; seen[ns][1] = vy[k]; seen[ns][2] = k; ns++;
                            double hz, ht; vpos(vx[k], vy[k], k, &hz, &ht);
                            hsum += ht - SHT;
                            na++;
                        }
                    }
                    printf("%d %.2f %ld %ld %.3f\n", tr, t, nf, na, na ? hsum / na : 0.0);
                }
                continue;
            }
            if (init == 5 || init == 7) {
                if (t >= tnext) {
                    tnext += dtc;
                    long nf = 0;
                    for (long j = 0; j < nE; j++) {
                        Item e = E[j];
                        nf += FLUX[spin3(e.x, e.y, e.b)];
                        double hz;
                        if (chg(e.x, e.y, 0, 0)) vpos(e.x, e.y, 0, &hz, &h5);
                        if (chg(e.x + OFF[e.b][0], e.y + OFF[e.b][1], 1, 0))
                            vpos(e.x + OFF[e.b][0], e.y + OFF[e.b][1], 1, &hz, &h5);
                    }
                    printf("%d %.2f %ld %ld %.2f\n", tr, t, nf, nany, h5);
                }
                continue;
            }
            if (init == 1) {
                if (t >= tnext) {
                    tnext += dtc;
                    long nf = 0;
                    for (long j = 0; j < nE; j++) nf += FLUX[spin3(E[j].x, E[j].y, E[j].b)];
                    printf("%d %.2f %ld %ld %d %d\n", tr, t, nf, nany, wcur, hcur);
                }
                continue;
            }
            if (dtc > 0 && t >= tnext && nany && stage < 3) {
                tnext = t + dtc;
                int n = components(masks), multi = 0;
                for (int k = 0; k < n && k < 8; k++) multi |= popc(masks[k]) > 1;
                if (stage == 0 && n == 1) { ms[0] = t; stage = 1; }
                if (stage == 1 && n == 2 && (masks[0] | masks[1]) == 7 && !(masks[0] & masks[1])
                    && popc(masks[0]) + popc(masks[1]) == 3) { ms[1] = t; stage = 2; }
                if (stage >= 1 && !multi) { ms[2] = t; stage = 3; }
            }
        }
        if (!nany) ms[3] = t;
        if (init == 1 || (init >= 3 && init <= 5) || init == 7) { fflush(stdout); free(tab); continue; }
        printf("%d %.4f %d %d %ld", !nany ? 0 : escaped ? 3 : 2, t, wbig, hbig, peak);
        if (dtc > 0) printf(" %.2f %.2f %.2f %.2f", ms[0], ms[1], ms[2], ms[3]);
        printf(" %.1f %.1f\n", se1, sperp);
        fflush(stdout);
        free(tab);
    }
    return 0;
}
