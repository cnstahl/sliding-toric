/* 1D chain Monte Carlo for a type-1 flux string perpendicular to e1 on the rotated lattice
   (report e62359a: horizontal edges, e1 up), under the flux slide with RULE = 3 (all three
   low edges) or RULE = 2 (any two low edges), plus zero-temperature plaquette cooling.

   State: column heights h_c (hexagon units) on a ring of N columns; neighbouring columns are
   offset by half a hexagon, so d_c = 2 (h_{c+1} - h_c) is odd.  The string's flux edges are
   one top edge per column plus |d_c| diagonal edges between columns c and c+1:
       E = sum_c (1 + |d_c|).
   The three low edges (the -e1 side) of a hexagon are its bottom and its two lower diagonals.
     push up   (empty hexagon on top of column c; its bottom edge is always on the string):
               lower-left on the string iff d_{c-1} <= -1, lower-right iff d_c >= 1.
               RULE 3 needs both, RULE 2 either.
     push down (top filled hexagon of column c; its bottom edge is never on the string):
               needs both lower diagonals: d_{c-1} >= 3 and d_c <= -3.  RULE 2 only.
   Each of the two plaquettes per column (above / at the top) is cooled at rate 1 -- accept
   at rate 1 if dE < 0, 1/2 if dE = 0, never if dE > 0 -- and flux-slid at rate vf.
   Overhangs: with WELL = 1 (RULE 2), the flux slide also fires on the empty hexagons higher
   up a one-column well whose two lower diagonals are both on the string (bottom edge not):
   there are max(0, (min(-d_{c-1}, d_c) - 1) / 2) of them.  On the lattice such a push leaves
   a floating hexagon over a fully enclosed hole that cooling fills at once (dE = -6), so it
   fills the whole slot up to it: a push on the hexagon k above the column top gives
   h_c += k + 1.  Likewise filled hexagons below the top of a one-column peak with both lower
   diagonals on the string: max(0, (min(d_{c-1}, -d_c) - 3) / 2) more; removing the one k
   below the top cuts off the k hexagons above it, which cooling then removes: h_c -= k + 1.
   Cooling likewise: the interior hexagons of a one-column well (peak) with all four side
   neighbours filled (empty) lower the energy by 2 when filled (emptied); there are
   max(0, (m - 3) / 2) of them, m = min(-d_{c-1}, d_c) (min(d_{c-1}, -d_c)); each is cooled
   at rate 1, with the same jump h_c += k + 1 (h_c -= k + 1).
   Multiplicities are sampled by rejection with up to K = 16 per column.
   WELL = 0 keeps only the hexagons at the top of the column (no overhangs at all).

   usage: chain2_mc N vf rule tburn tmeas seed [well]
   prints: N vf rule  v(bond lengths/sweep)  v/vf  flux_edges_per_column               */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
static uint64_t s[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t nxt(void) {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
}
static double U(void) { return (nxt() >> 11) * 0x1.0p-53; }

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: chain2_mc N vf rule tburn tmeas seed\n"); return 1; }
    int N = atoi(argv[1]), rule = atoi(argv[3]);
    double vf = atof(argv[2]), tb = atof(argv[4]), tm = atof(argv[5]);
    uint64_t seed = strtoull(argv[6], 0, 10);
    int well = argc > 7 ? atoi(argv[7]) : 0, K = (well && rule == 2) ? 16 : 1;
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL; uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[i] = z ^ (z >> 31);
    }
    int *d = malloc(N * sizeof(int));
    /* random directed string with zero net tilt: the exact stationary state for RULE 3 (ASEP) and
       close to it for RULE 2 at small vf.  A flat (alternating) start relaxes only as t^-1/2. */
    for (int c = 0; c < N; c++) d[c] = (c & 1) ? 1 : -1;
    for (int c = N - 1; c > 0; c--) { int r = nxt() % (c + 1), t = d[c]; d[c] = d[r]; d[r] = t; }
    double R = 2 * K * (1 + vf);                           /* total rate per column */
    long long nb = (long long)(tb * N * R), nm = (long long)(tm * N * R), net = 0;
    double esum = 0; long long nsamp = 0;
    for (long long it = 0; it < nb + nm; it++) {
        int c = nxt() % N, l = (c + N - 1) % N;
        double u = U() * R;
        int up = u < R / 2;                    /* which plaquette: above the top or the top */
        u = up ? u : u - R / 2;                /* u in [0, K (1 + vf)) */
        int dl = up ? 2 : -2;                  /* change of d_{c-1} per hexagon; d_c changes by -dl */
        int move = 0, jump = 1;                /* hexagons added (removed) */
        if (u < 1) {                           /* cooling of the hexagon at the column top */
            int dE = abs(d[l] + dl) - abs(d[l]) + abs(d[c] - dl) - abs(d[c]);
            move = dE < 0 || (dE == 0 && u < 0.5);
        } else if (u < K) {                    /* cooling of interior well / peak hexagons */
            int k = (int)u, m = up ? (-d[l] < d[c] ? -d[l] : d[c]) : (d[l] < -d[c] ? d[l] : -d[c]);
            move = m > 3 && k <= (m - 3) / 2; jump = k + 1;
        } else {                               /* flux slide: slot k of K */
            int k = (int)((u - K) / vf), n;
            if (up) {
                n = rule == 3 ? (d[l] <= -1 && d[c] >= 1) : (d[l] <= -1 || d[c] >= 1);
                if (K > 1) { int m = -d[l] < d[c] ? -d[l] : d[c]; if (m > 1) n += (m - 1) / 2; }
            } else {
                int m = d[l] < -d[c] ? d[l] : -d[c];
                n = rule == 2 && m >= 3;
                if (K > 1 && m > 3) n += (m - 3) / 2;
            }
            move = k < n; jump = k + 1;
        }
        if (move) { d[l] += dl * jump; d[c] -= dl * jump; if (it >= nb) net += up ? jump : -jump; }
        if (it >= nb && (it - nb) % ((long long)N * 8) == 0) {
            long long e = 0; for (int k = 0; k < N; k++) e += 1 + abs(d[k]);
            esum += (double)e / N; nsamp++;
        }
    }
    double v = sqrt(3.0) * net / N / tm;       /* hexagon height = sqrt3 bond lengths */
    printf("%d %g %d %.6f %.5f %.4f\n", N, vf, rule, v, v / vf, esum / nsamp);
    return 0;
}
